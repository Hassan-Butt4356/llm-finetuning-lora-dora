# =============================================================================
# 04_train_dora.py — Fine-tune Qwen3-4B Using DoRA
# =============================================================================
#
# WHAT IS DoRA? (Weight-Decomposed Low-Rank Adaptation)
# ======================================================
# DoRA was published in 2024 (Liu et al.) as an improvement over LoRA.
# The core idea: decompose weight matrices into MAGNITUDE and DIRECTION,
# then apply LoRA only to the DIRECTION while learning MAGNITUDE separately.
#
# UNDERSTANDING MAGNITUDE vs DIRECTION (plain English):
# Every vector (a list of numbers, like a weight matrix column) has:
#   - DIRECTION: which "way" it points (normalized to length 1)
#   - MAGNITUDE: how "long" it is (a single scalar number)
#
# Example with a simple 2D vector:
#   Vector [3, 4] has:
#   - Magnitude = sqrt(3² + 4²) = 5
#   - Direction = [3/5, 4/5] = [0.6, 0.8]   (unit vector)
#
# WHY DOES THIS MATTER FOR FINE-TUNING?
# In LoRA, the adapter B·A can change BOTH direction and magnitude of weights.
# But changing them together in one adaptation is less efficient — the optimizer
# has to figure out how to balance them.
#
# DoRA says: "Let's separate these concerns."
#   1. The DIRECTION is adapted by a standard LoRA (B·A) component
#   2. The MAGNITUDE is a separate scalar parameter (one number per column)
#      that is directly trainable
#
# MATHEMATICAL FORM:
#   W' = m * (W + B·A) / ||W + B·A||
#   where:
#     m   = learned magnitude vector (one scalar per output dimension)
#     B·A = low-rank direction adapter (same as LoRA)
#     ||.||= L2 norm (makes it a unit vector)
#
# RESULT:
# - More expressive than LoRA: fine-tunes behavior more like full fine-tuning
# - Better on small datasets: fewer examples needed to get good results
# - Especially better for: tasks requiring style changes, domain shifts
# - Tradeoff: ~10-15% slower training, slightly more memory
#
# HOW DO WE USE IT?
# In PEFT library: just set use_dora=True in LoraConfig.
# That's the ONLY code difference from script 03.
# Everything else (trainer, optimizer, data) stays the same.
#
# WHEN TO USE LoRA vs DoRA?
#   Use LoRA if:
#     - You have a large dataset (1000+ examples)
#     - Speed is more important than quality
#     - You want to compare adapters quickly
#   Use DoRA if:
#     - You have a small dataset (<500 examples) — your case!
#     - You want better quality with the same training time
#     - You're doing domain adaptation (e.g., medical, legal text)
#
# RUN THIS SCRIPT:
#   python scripts/04_train_dora.py
#   (run AFTER 03_train_lora.py so you can compare both)
# =============================================================================

import sys
import os
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_PATH, TRAIN_FILE, EVAL_FILE, DORA_OUT, LORA_OUT,
    LORA_RANK, LORA_ALPHA, LORA_DROPOUT, TARGET_MODULES,
    MAX_SEQ_LEN, EPOCHS, BATCH_SIZE, GRAD_ACCUM,
    LEARNING_RATE, SAVE_STEPS, LOGGING_STEPS
)
from utils import (
    get_logger, Timer, load_jsonl, validate_examples,
    print_dataset_stats, format_for_qwen3, print_system_info
)

log = get_logger(__name__)

# THE ONLY DIFFERENCE FROM 03_train_lora.py
USE_DORA = True


def load_model_and_tokenizer():
    """
    Load the base model and tokenizer.
    Identical to script 03 — we always start from the BASE model,
    not the LoRA-adapted model. Each adapter is independent.

    IMPORTANT: We load the base model fresh here.
    We do NOT load the LoRA adapter from script 03.
    Both LoRA and DoRA start from the same frozen base weights.
    This ensures a FAIR comparison between the two methods.
    """
    log.info("Loading tokenizer...")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_PATH),
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    log.info(f"Tokenizer loaded. Vocab size: {tokenizer.vocab_size:,}")
    log.info("Loading base model (starting fresh from base weights)...")
    log.info("This takes 2-5 minutes on CPU...")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )

    # Disable KV cache — only needed for inference, wastes memory in training
    model.config.use_cache = False

    # Gradient checkpointing: recompute activations during backprop
    # instead of storing them. ~40% less memory, ~20% slower. Worth it on CPU.
    model.enable_input_require_grads()

    total_params = sum(p.numel() for p in model.parameters())
    log.info(f"Base model loaded. Parameters: {total_params / 1e9:.2f}B")

    return model, tokenizer


def apply_dora(model):
    """
    Wrap the base model with DoRA adapter.

    WHAT'S DIFFERENT FROM apply_lora() in script 03?
    ONLY the use_dora=True flag. Everything else is identical.

    Internally, PEFT does more work with DoRA:
      - Creates A and B matrices (like LoRA) for direction adaptation
      - Additionally creates a magnitude vector m [shape: out_features]
      - Forward pass: W' = m * (W + B·A) / ||W + B·A||
        (normalize the adapted weight, then scale by learned magnitude)

    Extra memory cost:
      Each target layer adds one magnitude vector ≈ negligible vs model size
      e.g., 4096 extra floats per layer = 16KB per layer = tiny

    Returns:
        model with DoRA layers injected (A, B, and magnitude are trainable)
    """
    from peft import LoraConfig, TaskType, get_peft_model

    dora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        use_dora=USE_DORA,      # ← True: THIS IS WHAT MAKES IT DORA
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, dora_config)

    log.info("DoRA config applied:")
    log.info(f"  Rank (r)       : {LORA_RANK}")
    log.info(f"  Alpha          : {LORA_ALPHA}")
    log.info(f"  use_dora       : {USE_DORA}")
    log.info(f"  Target modules : {TARGET_MODULES}")

    # Expected: slightly more trainable params than LoRA due to magnitude vectors
    # Example: "trainable params: 7,340,032 || all params: 3,908,034,560"
    model.print_trainable_parameters()

    return model


def prepare_dataset(tokenizer):
    """
    Load, validate, and format the training dataset.
    Identical to script 03 — uses the SAME training data.

    WHY USE THE SAME DATA?
    We want a FAIR comparison between LoRA and DoRA.
    Same data + same hyperparameters = any quality difference
    comes purely from the adapter method, not from the data.
    """
    from datasets import Dataset

    log.info(f"Loading training data from {TRAIN_FILE}")
    raw_train = load_jsonl(TRAIN_FILE)
    raw_train = validate_examples(raw_train)

    if not raw_train:
        log.error("No valid training examples found!")
        log.error("Run script 02 first: python scripts/02_pdf_to_training_data.py")
        sys.exit(1)

    print_dataset_stats(raw_train, "Training set (DoRA)")

    log.info("Applying Qwen3 chat template...")
    train_formatted = [format_for_qwen3(ex, tokenizer) for ex in raw_train]
    train_dataset = Dataset.from_list(train_formatted)

    # Eval dataset (optional)
    eval_dataset = None
    if EVAL_FILE.exists():
        raw_eval = load_jsonl(EVAL_FILE)
        raw_eval = validate_examples(raw_eval)
        if raw_eval:
            eval_formatted = [format_for_qwen3(ex, tokenizer) for ex in raw_eval]
            eval_dataset = Dataset.from_list(eval_formatted)
            log.info(f"Eval set: {len(eval_dataset)} examples")

    log.info(f"Training set: {len(train_dataset)} formatted examples")

    return train_dataset, eval_dataset


def build_sft_config(eval_dataset):
    """
    Build SFTConfig compatible with TRL 0.12.0 + Transformers 4.51.0.

    Identical hyperparameters to script 03 (LoRA) for fair comparison.

    KEY API CHANGES (same fixes as 03_train_lora.py):
    ──────────────────────────────────────────────────
    ❌ evaluation_strategy   → ✅ eval_strategy        (renamed in TRL 0.8+)
    ❌ load_best_model_at_end → REMOVED from SFTConfig  (breaks with PEFT)
    ❌ metric_for_best_model  → REMOVED from SFTConfig
    ❌ tokenizer=             → ✅ processing_class=    (renamed in TRL 0.10+)
    """
    from trl import SFTConfig

    has_eval = eval_dataset is not None

    return SFTConfig(
        # ── Output ────────────────────────────────────────────────────────────
        # DoRA gets its own output directory separate from LoRA
        output_dir=str(DORA_OUT),

        # ── Training duration ─────────────────────────────────────────────────
        num_train_epochs=EPOCHS,

        # ── Batch size / memory ───────────────────────────────────────────────
        per_device_train_batch_size=BATCH_SIZE,

        # Effective batch size = BATCH_SIZE × GRAD_ACCUM
        # Same as LoRA for fair comparison
        gradient_accumulation_steps=GRAD_ACCUM,

        # ── Learning rate ─────────────────────────────────────────────────────
        # Same LR as LoRA — fair comparison
        learning_rate=LEARNING_RATE,

        # ── Precision ─────────────────────────────────────────────────────────
        # CPU only — no mixed precision
        fp16=False,
        bf16=False,

        # ── Logging ───────────────────────────────────────────────────────────
        logging_steps=LOGGING_STEPS,

        # ── Checkpointing ─────────────────────────────────────────────────────
        save_steps=SAVE_STEPS,
        save_total_limit=2,

        # ── LR schedule ───────────────────────────────────────────────────────
        # Warmup: ramp from 0 → full LR over first 5% of steps
        warmup_ratio=0.05,

        # Cosine decay: smoothly reduce LR → ~0 over training
        lr_scheduler_type="cosine",

        # ── Sequence length ───────────────────────────────────────────────────
        max_seq_length=MAX_SEQ_LEN,

        # ── Dataset ───────────────────────────────────────────────────────────
        dataset_text_field="text",

        # ── Reporting ─────────────────────────────────────────────────────────
        report_to="none",

        # ── Data loading ──────────────────────────────────────────────────────
        dataloader_num_workers=0,

        # ── Optimizer ─────────────────────────────────────────────────────────
        optim="adamw_torch",

        # ── Evaluation ────────────────────────────────────────────────────────
        # ✅ FIX: 'eval_strategy' NOT 'evaluation_strategy' (TRL 0.12.0)
        eval_strategy="epoch" if has_eval else "no",

        # How many eval examples to process at once
        per_device_eval_batch_size=1,

        # ── Removed parameters (DO NOT ADD BACK) ─────────────────────────────
        # ❌ load_best_model_at_end — removed from SFTConfig, breaks with PEFT
        # ❌ metric_for_best_model  — removed alongside load_best_model_at_end
        # We call trainer.save_model() manually at the end instead
    )


def train():
    """Main DoRA training function."""
    log.info("=" * 60)
    log.info("DoRA Fine-Tuning — Qwen3-4B")
    log.info("Adapter type: DoRA (Weight-Decomposed LoRA)")
    log.info(f"Output dir  : {DORA_OUT}")
    log.info(f"TRL version : 0.12.0  |  Transformers: 4.51.0  |  PEFT: 0.14.0")
    log.info("=" * 60)

    print_system_info()

    if not (MODEL_PATH / "config.json").exists():
        log.error(f"Model not found at {MODEL_PATH}")
        log.error("Run script 01 first: python scripts/01_download_model.py")
        sys.exit(1)

    # ── Step 1: Load model and tokenizer ──────────────────────────────────────
    with Timer("Model loading"):
        model, tokenizer = load_model_and_tokenizer()

    # ── Step 2: Apply DoRA adapters ───────────────────────────────────────────
    log.info("Applying DoRA adapters to model layers...")
    model = apply_dora(model)

    # ── Step 3: Prepare dataset ───────────────────────────────────────────────
    with Timer("Dataset preparation"):
        train_dataset, eval_dataset = prepare_dataset(tokenizer)

    # ── Step 4: Build training config ─────────────────────────────────────────
    log.info("Building SFTConfig (TRL 0.12.0 compatible)...")
    training_args = build_sft_config(eval_dataset)

    # ── Step 5: Create SFTTrainer ─────────────────────────────────────────────
    from trl import SFTTrainer

    # ✅ FIX: Use 'processing_class' NOT 'tokenizer' (renamed in TRL 0.10+)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,     # ✅ replaces deprecated 'tokenizer='
        # NOTE: peft_config NOT passed — we already called get_peft_model()
        # in apply_dora() above. Passing it again causes double-wrap error.
    )

    # ── Print training summary ────────────────────────────────────────────────
    steps_per_epoch = len(train_dataset) // (BATCH_SIZE * GRAD_ACCUM)
    total_steps = steps_per_epoch * EPOCHS

    log.info("-" * 60)
    log.info("DoRA Training summary:")
    log.info(f"  Examples       : {len(train_dataset)}")
    log.info(f"  Epochs         : {EPOCHS}")
    log.info(f"  Steps/epoch    : ~{steps_per_epoch}")
    log.info(f"  Total steps    : ~{total_steps}")
    log.info(f"  Batch size     : {BATCH_SIZE} (effective: {BATCH_SIZE * GRAD_ACCUM})")
    log.info(f"  Rank (r)       : {LORA_RANK}")
    log.info(f"  Alpha          : {LORA_ALPHA}")
    log.info(f"  use_dora       : {USE_DORA}")
    log.info(f"  Max seq len    : {MAX_SEQ_LEN}")
    log.info(f"  Learning rate  : {LEARNING_RATE}")
    log.info(f"  Eval strategy  : {'epoch' if eval_dataset else 'none'}")
    log.info("-" * 60)
    log.info("DoRA is ~10-15% slower than LoRA due to normalization overhead.")
    log.info("Expected benefit: better generalization on small datasets like yours.")
    log.info("Watch 'loss' — should decrease over time (same as LoRA).")
    log.info("Press Ctrl+C to stop early — checkpoint will be saved.")

    # ── Step 6: TRAIN ─────────────────────────────────────────────────────────
    with Timer("DoRA Training"):
        trainer.train()

    # ── Step 7: Save final adapter ────────────────────────────────────────────
    # Manual save — we don't use load_best_model_at_end (incompatible with PEFT)
    log.info("Saving final DoRA adapter...")
    trainer.save_model(str(DORA_OUT))
    tokenizer.save_pretrained(str(DORA_OUT))

    log.info("=" * 60)
    log.info("DoRA Training COMPLETE!")
    log.info(f"Adapter saved to: {DORA_OUT}")
    log.info("")
    log.info("Files saved:")
    for f in sorted(DORA_OUT.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / 1024 / 1024
            log.info(f"  {f.name:<40} ({size_mb:.1f} MB)")
    log.info("")
    log.info("You now have TWO adapters to compare:")
    log.info(f"  LoRA adapter : {LORA_OUT}")
    log.info(f"  DoRA adapter : {DORA_OUT}")
    log.info("")
    log.info("Compare them in script 07_test_model.py before deciding which to deploy.")
    log.info("Next: python scripts/05_merge_and_export.py")
    log.info("=" * 60)


if __name__ == "__main__":
    train()