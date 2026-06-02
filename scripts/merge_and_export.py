# =============================================================================
# 05_merge_and_export.py — Merge LoRA/DoRA Adapter into the Base Model
# =============================================================================
#
# WHAT DOES THIS SCRIPT DO?
# After training, you have:
#   - Base model weights (frozen, unchanged)  ~8 GB
#   - LoRA adapter (the A and B matrices)     ~20-80 MB
#
# These are stored SEPARATELY. When running inference with PEFT, it loads
# both and combines them on the fly (W + B·A for each layer).
# That's fine for normal use, but Ollama doesn't understand PEFT adapters.
# Ollama only reads a single GGUF file.
#
# So we need to MERGE them into one model:
#   W_merged = W + B·A   (for LoRA)
#   W_merged = m * normalize(W + B·A)   (for DoRA)
#
# This is done by merge_and_unload():
#   - merge() = adds B·A back into W permanently
#   - unload() = removes the LoRA wrapper, returns a plain HuggingFace model
#
# RESULT: A standard HuggingFace model in ./output/qwen3-lora-merged/
# It behaves identically to using base + adapter, but is a single file.
#
# THEN WHAT?
# The merged model is still in HuggingFace safetensors format.
# Ollama needs GGUF format.
# Script 06 handles the GGUF conversion using llama.cpp.
#
# MEMORY NOTE:
# Merging requires loading the base model AGAIN in float32.
# This needs ~16 GB of RAM. Your 32 GB is enough.
# We merge on CPU (device_map="cpu") to avoid any GPU memory issues.
#
# RUN THIS SCRIPT:
#   python scripts/05_merge_and_export.py
#   Choose LoRA or DoRA when prompted
# =============================================================================

import sys
import os
import torch

os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_PATH, LORA_OUT, DORA_OUT, MERGED_OUT
from utils import get_logger, Timer

log = get_logger(__name__)


def check_adapter_exists(adapter_path) -> bool:
    """
    Check if a trained adapter exists at the given path.
    An adapter folder must contain adapter_config.json and
    at least one safetensors or bin file.
    """
    adapter_config = adapter_path / "adapter_config.json"
    has_weights = (
        list(adapter_path.glob("adapter_model*.safetensors")) or
        list(adapter_path.glob("adapter_model*.bin"))
    )
    return adapter_config.exists() and bool(has_weights)


def choose_adapter():
    """
    Ask the user which adapter to merge: LoRA or DoRA.
    
    Returns:
        Tuple of (adapter_path, output_path, adapter_name)
    """
    lora_exists = check_adapter_exists(LORA_OUT)
    dora_exists = check_adapter_exists(DORA_OUT)
    
    log.info("Available trained adapters:")
    log.info(f"  [1] LoRA  → {LORA_OUT}  {'✓ exists' if lora_exists else '✗ not found'}")
    log.info(f"  [2] DoRA  → {DORA_OUT}  {'✓ exists' if dora_exists else '✗ not found'}")
    
    if not lora_exists and not dora_exists:
        log.error("No trained adapters found!")
        log.error("Run script 03 (LoRA) and/or script 04 (DoRA) first.")
        sys.exit(1)
    
    choice = input("\nWhich adapter to merge? Enter 1 (LoRA) or 2 (DoRA): ").strip()
    
    if choice == "1":
        if not lora_exists:
            log.error("LoRA adapter not found. Run script 03 first.")
            sys.exit(1)
        return LORA_OUT, MERGED_OUT, "LoRA"
    elif choice == "2":
        if not dora_exists:
            log.error("DoRA adapter not found. Run script 04 first.")
            sys.exit(1)
        # For DoRA, save to a different merged path to avoid overwriting LoRA merge
        dora_merged = MERGED_OUT.parent / "qwen3-dora-merged"
        return DORA_OUT, dora_merged, "DoRA"
    else:
        log.error("Invalid choice. Enter 1 or 2.")
        sys.exit(1)


def merge_adapter(adapter_path, output_path, adapter_name: str):
    """
    Load the base model, load the adapter, merge them together,
    and save the resulting model to output_path.
    
    HOW merge_and_unload() WORKS INTERNALLY:
    For each layer that has a LoRA adapter:
      1. Get the original weight matrix W (frozen)
      2. Compute the delta: delta = (B @ A) * (lora_alpha / lora_rank)
         For DoRA: delta = m * normalize(W + B @ A) - W
      3. Add delta to W: W = W + delta
      4. Remove the A and B matrices from the model
      5. The layer is now a regular Linear layer with updated W
    
    After this, the model has NO LoRA layers — it's a plain transformer.
    Memory footprint goes back to just the base model size.
    
    Args:
        adapter_path:  Path to the trained adapter folder
        output_path:   Where to save the merged model
        adapter_name:  "LoRA" or "DoRA" (for logging)
    """
    log.info(f"Merging {adapter_name} adapter into base model...")
    log.info(f"  Base model   : {MODEL_PATH}")
    log.info(f"  Adapter      : {adapter_path}")
    log.info(f"  Output       : {output_path}")
    log.info(f"  Memory needed: ~16-18 GB RAM (base model in float32)")
    
    # Load base model
    log.info("Step 1/4: Loading base model weights...")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    base_model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )
    log.info("Base model loaded.")
    
    # Load adapter on top of base model
    log.info(f"Step 2/4: Loading {adapter_name} adapter...")
    from peft import PeftModel
    
    # PeftModel.from_pretrained() reads adapter_config.json to know:
    #   - what type of adapter it is (LoRA or DoRA)
    #   - what rank and alpha were used
    #   - which modules were targeted
    # Then it attaches the adapter to the correct layers of base_model.
    peft_model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False    # we're just merging, not training
    )
    log.info("Adapter loaded and attached to base model.")
    
    # Merge and remove adapter structure
    log.info("Step 3/4: Merging adapter weights (B·A → W)...")
    log.info("This may take 2-5 minutes...")
    
    with Timer(f"{adapter_name} merge"):
        merged_model = peft_model.merge_and_unload()
    
    # merged_model is now a plain AutoModelForCausalLM with no PEFT wrappers
    # The weights have been permanently updated
    
    # Verify the merge worked: check no LoRA layers remain
    lora_layers = [name for name, _ in merged_model.named_modules()
                   if "lora" in name.lower()]
    if lora_layers:
        log.warning(f"Warning: {len(lora_layers)} LoRA layers still present after merge")
    else:
        log.info("Merge verified: no LoRA layers remaining in model")
    
    # Save merged model
    log.info(f"Step 4/4: Saving merged model to {output_path}...")
    output_path.mkdir(parents=True, exist_ok=True)
    
    with Timer("Saving merged model"):
        merged_model.save_pretrained(
            str(output_path),
            safe_serialization=True,    # save as safetensors (not pickle)
            max_shard_size="4GB",       # split into shards if needed
        )
        
        # Also save the tokenizer (needed for GGUF conversion and testing)
        tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), trust_remote_code=True)
        tokenizer.save_pretrained(str(output_path))
    
    # Print saved files
    log.info("Merged model files:")
    for f in sorted(output_path.iterdir()):
        if f.is_file():
            size_mb = f.stat().st_size / (1024 * 1024)
            log.info(f"  {f.name:<50} {size_mb:>8.1f} MB")
    
    total_size_gb = sum(f.stat().st_size for f in output_path.iterdir() 
                       if f.is_file()) / (1024**3)
    log.info(f"Total size: {total_size_gb:.1f} GB")
    
    return output_path


def print_next_steps(merged_path, adapter_name):
    """Print instructions for the GGUF conversion step."""
    log.info("=" * 60)
    log.info(f"{adapter_name} Merge COMPLETE!")
    log.info("=" * 60)
    log.info("")
    log.info("NEXT STEP: Convert to GGUF format for Ollama")
    log.info("")
    log.info("Option A: Run the shell script (recommended)")
    log.info(f"  bash scripts/06_convert_to_gguf.sh {merged_path}")
    log.info("")
    log.info("Option B: Manual conversion")
    log.info("  # 1. Clone llama.cpp (one-time setup)")
    log.info("  git clone https://github.com/ggerganov/llama.cpp")
    log.info("  cd llama.cpp")
    log.info("  pip install -r requirements.txt")
    log.info("")
    log.info("  # 2. Convert to GGUF")
    log.info(f"  python convert_hf_to_gguf.py {merged_path} \\")
    log.info(f"      --outfile output/qwen3-finetuned.gguf \\")
    log.info(f"      --outtype q8_0")
    log.info("")
    log.info("  # 3. Load into Ollama")
    log.info("  echo 'FROM output/qwen3-finetuned.gguf' > Modelfile")
    log.info("  ollama create qwen3-finetuned -f Modelfile")
    log.info("  ollama run qwen3-finetuned")
    log.info("=" * 60)


def main():
    log.info("=" * 60)
    log.info("Merge & Export — Adapter → Standalone Model")
    log.info("=" * 60)
    
    # Check base model exists
    if not (MODEL_PATH / "config.json").exists():
        log.error("Base model not found. Run 01_download_model.py first.")
        sys.exit(1)
    
    # Let user choose which adapter to merge
    adapter_path, output_path, adapter_name = choose_adapter()
    
    # Check if already merged
    if (output_path / "config.json").exists():
        log.info(f"Merged model already exists at {output_path}")
        overwrite = input("Re-merge? This will overwrite the existing files. (y/n): ").strip().lower()
        if overwrite != 'y':
            log.info("Skipping merge.")
            print_next_steps(output_path, adapter_name)
            return
    
    # Merge
    with Timer(f"Total merge time"):
        merged_path = merge_adapter(adapter_path, output_path, adapter_name)
    
    print_next_steps(merged_path, adapter_name)


if __name__ == "__main__":
    main()
