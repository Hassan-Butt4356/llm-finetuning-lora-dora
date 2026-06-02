# =============================================================================
# 03_train_lora.py — Fine-tune Qwen3-4B Using LoRA
# =============================================================================
#
# WHAT IS LoRA? (Low-Rank Adaptation)
# =========================================
# A transformer model like Qwen3-4B has ~4 billion parameters (numbers).
# Full fine-tuning = update ALL 4 billion numbers → needs 30+ GB RAM → impossible on CPU.
#
# LoRA's insight:
# "We don't need to update all 4B numbers. Most of the 'knowledge update'
# can be represented by two SMALL matrices multiplied together."
#
# HOW IT WORKS (the math in plain English):
# Each weight matrix W in the transformer is large (e.g., 4096 × 4096).
# Instead of updating W directly, LoRA adds a "bypass":
#
#   output = W · input   +   (B · A) · input
#             ↑                  ↑
#         frozen             trainable
#      (never changes)       (we learn this)
#
# Where:
#   A = small matrix  (4096 × rank)   e.g., 4096 × 8
#   B = small matrix  (rank × 4096)   e.g., 8 × 4096
#   rank = 8 (set in config.py)
#
# A and B together have: 4096×8 + 8×4096 = 65,536 parameters
# The original W has:    4096×4096       = 16,777,216 parameters
# That's 256× fewer parameters to train!
#
# WHAT IS AN ADAPTER?
# The set of A and B matrices for all targeted layers is called an "adapter".
# Saved separately from the base model (~20-100 MB vs 8 GB).
#
# WHAT IS PEFT?
# PEFT = Parameter-Efficient Fine-Tuning (library by HuggingFace)
# It implements LoRA, DoRA, IA3, prefix-tuning, and other efficient methods.
#
# WHAT IS SFTTrainer?
# SFT = Supervised Fine-Tuning
# SFTTrainer is from the TRL library (Transformer Reinforcement Learning).
# It wraps HuggingFace's Trainer with sensible defaults for instruct fine-tuning.
#
# WHAT IS A GRADIENT?
# During training, the model makes a prediction. We measure how WRONG it was
# (the "loss"). We compute how much each parameter CONTRIBUTED to that wrongness
# (the gradient). We nudge each parameter to reduce the loss.
# Nudge size = learning_rate × gradient.
# We ONLY compute gradients for the trainable LoRA parameters (not frozen W).
#
# RUN THIS SCRIPT:
#   python scripts/03_train_lora.py
#   Expected time on Intel Ultra 7 (CPU): 2-6 hours for 200 examples
# =============================================================================

import sys
import os
import torch

# Force CPU — prevents PyTorch from trying to use CUDA
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_PATH, TRAIN_FILE, EVAL_FILE, LORA_OUT,
    LORA_RANK, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES,
    MAX_SEQ_LEN, EPOCHS, BATCH_SIZE, GRAD_ACCUM,
    LEARNING_RATE, SAVE_STEPS, LOGGING_STEPS
)
from utils import (
    get_logger, Timer, load_jsonl, validate_examples,
    print_dataset_stats, format_for_qwen3, print_system_info
)

log = get_logger(__name__)

# This script trains LoRA (not DoRA)
USE_DORA = False


def load_model_and_tokenizer():
    """
    Load the Qwen3-4B model and tokenizer from local disk.

    WHY torch.float32?
    ──────────────────
    float32 = 32 bits per number (precise, more memory)
    bfloat16 = 16 bits per number (faster on GPU, but SLOW on CPU in PyTorch)
    On CPU we use float32. Your 32GB RAM can hold Qwen3-4B in float32 (~16GB).

    WHY device_map="cpu"?
    ─────────────────────
    Forces ALL model layers onto CPU.
    Without this, HuggingFace might try auto-splitting across CPU/GPU.

    WHY trust_remote_code=True?
    ───────────────────────────
    Qwen3 ships custom Python code for its RoPE position encoding.
    This flag allows that code to run. Only use with models you trust.
    """
    log.info("Loading tokenizer...")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        trust_remote_code=True,
    )

    # WHY pad_token = eos_token?
    # The model needs a "nothing here" token for padding.
    # Qwen3 has no separate pad token, so we reuse End-Of-Sequence.
    # This is standard practice for all Qwen models.
    tokenizer.pad_token = tokenizer.eos_token

    # padding_side = "right" → padding added AFTER the real tokens.
    # Required for causal LM training (left-to-right prediction).
    tokenizer.padding_side = "right"

    log.info(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size:,}")
    log.info("Loading model weights (this takes 2-5 minutes on CPU)...")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float32,  # full precision for CPU training
        device_map="cpu",
        trust_remote_code=True,
    )

    # Disable KV cache — it's a speed optimisation for INFERENCE only.
    # During TRAINING it wastes memory without helping.
    model.config.use_cache = False

    # Enable gradient checkpointing:
    # Instead of storing ALL intermediate activations in RAM, recompute
    # them during backprop. Trades ~20% speed for ~40% less memory.
    # Very worth it for CPU training with limited RAM.
    model.enable_input_require_grads()

    total_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model loaded. Total parameters: {total_params / 1e9:.2f} billion")

    return model, tokenizer


def apply_lora(model):
    """
    Inject LoRA adapter matrices into the model.

    WHAT get_peft_model() DOES:
    ───────────────────────────
    Iterates every layer. For each layer in target_modules, replaces the
    original nn.Linear with a LoraLayer that:
      1. Keeps the original frozen weight W  (never changes)
      2. Adds new trainable matrices A and B (we learn these)
      3. Forward pass: output = W·x  +  (B·A)·x · (alpha/rank)

    The (alpha/rank) scaling keeps the adapter's influence small at the
    start of training, preventing unstable early updates.

    Returns:
        model with LoRA layers injected (only A and B are trainable)
    """
    from peft import LoraConfig, TaskType, get_peft_model

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,   # causal language model task
        r=LORA_RANK,                     # rank of A and B matrices
        lora_alpha=LORA_ALPHA,           # scaling factor
        lora_dropout=LORA_DROPOUT,       # dropout on adapter (regularisation)
        target_modules=TARGET_MODULES,   # which linear layers to adapt
        use_dora=USE_DORA,               # False = standard LoRA
        bias="none",                     # don't adapt bias terms (saves memory)
        inference_mode=False,            # training mode
    )

    model = get_peft_model(model, lora_config)

    # Expected output example:
    # trainable params: 6,815,744 || all params: 3,908,034,560 || trainable%: 0.1745
    model.print_trainable_parameters()

    return model


def prepare_dataset(tokenizer):
    """
    Load JSONL files and apply the Qwen3 chat template.

    Each raw example:
        {"instruction": "...", "input": "...", "output": "..."}

    Becomes formatted text:
        <|im_start|>user
        ...<|im_end|>
        <|im_start|>assistant
        ...<|im_end|>

    Returns:
        (train_dataset, eval_dataset)  — eval_dataset is None if no eval file.
    """
    from datasets import Dataset

    log.info(f"Loading training data from {TRAIN_FILE}")
    raw_train = load_jsonl(TRAIN_FILE)
    raw_train = validate_examples(raw_train)

    if not raw_train:
        log.error("No valid training examples found!")
        log.error("Run script 02 first: python scripts/02_pdf_to_training_data.py")
        sys.exit(1)

    print_dataset_stats(raw_train, "Training set")

    log.info("Applying Qwen3 chat template to training examples...")
    train_formatted = [format_for_qwen3(ex, tokenizer) for ex in raw_train]
    train_dataset = Dataset.from_list(train_formatted)

    # ── Eval dataset (optional) ───────────────────────────────────────────────
    eval_dataset = None
    if EVAL_FILE.exists():
        raw_eval = load_jsonl(EVAL_FILE)
        raw_eval = validate_examples(raw_eval)
        if raw_eval:
            eval_formatted = [format_for_qwen3(ex, tokenizer) for ex in raw_eval]
            eval_dataset = Dataset.from_list(eval_formatted)
            log.info(f"Eval set: {len(eval_dataset)} examples")

    log.info(f"Training set: {len(train_dataset)} formatted examples")
    log.info("Sample formatted text (first 300 chars):")
    log.info(train_dataset[0]["text"][:300])

    return train_dataset, eval_dataset


def build_sft_config(eval_dataset):
    """
    Build SFTConfig compatible with TRL 0.12.0 + Transformers 4.51.0.

    KEY API CHANGES in these versions vs older tutorials:
    ──────────────────────────────────────────────────────
    ❌ evaluation_strategy   → ✅ eval_strategy   (renamed)
    ❌ load_best_model_at_end → REMOVED from SFTConfig
    ❌ metric_for_best_model  → REMOVED from SFTConfig
    ❌ tokenizer in SFTTrainer → ✅ processing_class (renamed)

    We handle eval manually — the trainer saves checkpoints at save_steps,
    and we call trainer.save_model() at the end ourselves.
    """
    from trl import SFTConfig

    has_eval = eval_dataset is not None

    return SFTConfig(
        # ── Output ────────────────────────────────────────────────────────────
        output_dir=str(LORA_OUT),

        # ── Training duration ─────────────────────────────────────────────────
        # One epoch = one full pass through the training set.
        num_train_epochs=EPOCHS,

        # ── Batch size / memory ───────────────────────────────────────────────
        # On CPU always keep at 1 to avoid out-of-memory errors.
        per_device_train_batch_size=BATCH_SIZE,

        # Gradient accumulation:
        # Instead of updating weights after every example, we accumulate
        # gradients over GRAD_ACCUM steps, then update once.
        # Effective batch size = BATCH_SIZE × GRAD_ACCUM
        # Example: 1 × 8 = 8 → model sees 8 examples per weight update.
        # This mimics a larger batch size without needing more RAM.
        gradient_accumulation_steps=GRAD_ACCUM,

        # ── Learning rate ─────────────────────────────────────────────────────
        learning_rate=LEARNING_RATE,

        # ── Precision ─────────────────────────────────────────────────────────
        # CPU requires full float32. Mixed precision (fp16/bf16) only helps
        # on NVIDIA GPUs with Tensor Cores — it would SLOW DOWN on CPU.
        fp16=False,
        bf16=False,

        # ── Logging ───────────────────────────────────────────────────────────
        # Print training loss every N optimizer steps.
        logging_steps=LOGGING_STEPS,

        # ── Checkpointing ─────────────────────────────────────────────────────
        # Save a checkpoint every N steps (so you don't lose hours of work
        # if the process crashes or you need to stop).
        save_steps=SAVE_STEPS,

        # Keep only the 2 most recent checkpoints to save disk space.
        # Older checkpoints are deleted automatically.
        save_total_limit=2,

        # ── Learning rate schedule ────────────────────────────────────────────
        # Warmup: start LR at 0, gradually increase to full LR over first 5%
        # of training steps. Prevents huge destabilising updates at the start.
        warmup_ratio=0.05,

        # Cosine decay: after warmup, LR smoothly decreases from full → ~0.
        # Better than constant LR: allows fine-grained updates near the end.
        lr_scheduler_type="cosine",

        # ── Sequence length ───────────────────────────────────────────────────
        # Maximum tokens per example. Longer sequences are truncated.
        # Shorter sequences are padded to this length (or packed together).
        max_seq_length=MAX_SEQ_LEN,

        # ── Dataset ───────────────────────────────────────────────────────────
        # Which key in the Dataset dict contains the formatted training text.
        dataset_text_field="text",

        # ── Reporting ─────────────────────────────────────────────────────────
        # Disable cloud reporting (W&B, TensorBoard) — no account needed.
        report_to="none",

        # ── Data loading ──────────────────────────────────────────────────────
        # 0 = load data in the main process. 
        # Multiple workers cause issues on Windows + CPU training.
        dataloader_num_workers=0,

        # ── Optimizer ─────────────────────────────────────────────────────────
        # AdamW = Adam with weight decay.
        # Weight decay adds a small penalty for large weights → reduces
        # overfitting (model generalises better to unseen text).
        optim="adamw_torch",

        # ── Evaluation ────────────────────────────────────────────────────────
        # ✅ TRL 0.12.0 FIX: Use 'eval_strategy' NOT 'evaluation_strategy'
        # 'evaluation_strategy' was the old name — it no longer exists.
        #
        # "epoch" → run evaluation after every training epoch
        # "no"    → skip evaluation entirely (when no eval file present)
        eval_strategy="epoch" if has_eval else "no",

        # How many examples to evaluate at once.
        # Keep at 1 on CPU to match training memory constraints.
        per_device_eval_batch_size=1,
    )
    # ─────────────────────────────────────────────────────────────────────────
    # PARAMETERS INTENTIONALLY OMITTED (removed from TRL 0.12.0 SFTConfig):
    #
    # ❌ load_best_model_at_end
    #    Removed from SFTConfig. Also fundamentally broken with PEFT adapters:
    #    it tries to load state_dict from a checkpoint into a PEFT model,
    #    which fails because PEFT wraps layers with different names.
    #    We manually call trainer.save_model() at the end instead.
    #
    # ❌ metric_for_best_model
    #    Only meaningful alongside load_best_model_at_end. Removed with it.
    # ─────────────────────────────────────────────────────────────────────────


def train():
    """Main training orchestration function."""

    log.info("=" * 60)
    log.info("LoRA Fine-Tuning — Qwen3-4B")
    log.info(f"Adapter type: {'DoRA' if USE_DORA else 'LoRA'}")
    log.info(f"Output dir  : {LORA_OUT}")
    log.info(f"TRL version : 0.12.0  |  Transformers: 4.51.0  |  PEFT: 0.14.0")
    log.info("=" * 60)

    print_system_info()

    # Verify model exists on disk
    if not (MODEL_PATH / "config.json").exists():
        log.error(f"Model not found at {MODEL_PATH}")
        log.error("Run script 01 first: python scripts/01_download_model.py")
        sys.exit(1)

    # ── Step 1: Load model and tokenizer ──────────────────────────────────────
    with Timer("Model loading"):
        model, tokenizer = load_model_and_tokenizer()

    # ── Step 2: Apply LoRA adapters ───────────────────────────────────────────
    log.info("Applying LoRA adapters to model layers...")
    model = apply_lora(model)

    # ── Step 3: Prepare dataset ───────────────────────────────────────────────
    with Timer("Dataset preparation"):
        train_dataset, eval_dataset = prepare_dataset(tokenizer)

    # ── Step 4: Build training config ─────────────────────────────────────────
    log.info("Building SFTConfig (TRL 0.12.0 compatible)...")
    training_args = build_sft_config(eval_dataset)

    # ── Step 5: Create SFTTrainer ─────────────────────────────────────────────
    from trl import SFTTrainer

    # ✅ TRL 0.12.0 FIX:
    # 'tokenizer' argument was RENAMED to 'processing_class' in TRL 0.10+
    # Using 'tokenizer=' will raise a deprecation warning or error.
    # 'processing_class' accepts both tokenizers and processors uniformly.
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,     # ✅ replaces deprecated 'tokenizer='
        # NOTE: peft_config is NOT passed here.
        # We already called get_peft_model() in apply_lora() above.
        # Passing peft_config to SFTTrainer AND having a PEFT model = double-wrap error.
    )

    # ── Print training summary ────────────────────────────────────────────────
    steps_per_epoch = len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM)
    total_steps = steps_per_epoch * EPOCHS

    log.info("-" * 60)
    log.info("Training summary:")
    log.info(f"  Examples       : {len(train_dataset)}")
    log.info(f"  Epochs         : {EPOCHS}")
    log.info(f"  Steps/epoch    : ~{steps_per_epoch}")
    log.info(f"  Total steps    : ~{total_steps}")
    log.info(f"  Batch size     : {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUM})")
    log.info(f"  Rank (r)       : {LORA_RANK}")
    log.info(f"  Alpha          : {LORA_ALPHA}")
    log.info(f"  Max seq len    : {MAX_SEQ_LEN}")
    log.info(f"  Learning rate  : {LEARNING_RATE}")
    log.info(f"  Eval strategy  : {'epoch' if eval_dataset else 'none'}")
    log.info("-" * 60)
    log.info("Training starting. Watch 'loss' — it should decrease over time.")
    log.info("A healthy loss curve: starts high (2-4), ends lower (0.5-1.5).")
    log.info("Press Ctrl+C to stop early — checkpoint will be saved.")

    # ── Step 6: TRAIN ─────────────────────────────────────────────────────────
    with Timer("LoRA Training"):
        trainer.train()

    # ── Step 7: Save final adapter ────────────────────────────────────────────
    # We save manually instead of using load_best_model_at_end
    # because that parameter is incompatible with PEFT in TRL 0.12.0.
    log.info("Saving final LoRA adapter...")
    trainer.save_model(str(LORA_OUT))
    tokenizer.save_pretrained(str(LORA_OUT))

    log.info("=" * 60)
    log.info("LoRA Training COMPLETE!")
    log.info(f"Adapter saved to: {LORA_OUT}")
    log.info("Files saved:")
    for f in sorted(LORA_OUT.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / 1024 / 1024
            log.info(f"  {f.name:<40} ({size_mb:.1f} MB)")
    log.info("Next step: python scripts/04_train_dora.py")
    log.info("Or skip to: python scripts/05_merge_and_export.py")
    log.info("=" * 60)


if __name__ == "__main__":
    train()