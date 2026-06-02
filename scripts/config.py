# =============================================================================
# config.py — The Brain / Settings File of the Entire Project
# =============================================================================
#
# WHAT IS THIS FILE?
# Think of this as the "settings panel" of the whole project.
# Every other script imports from this file instead of hardcoding paths.
#
# WHY DO WE DO THIS?
# Imagine you have scripts and each one has:
#   model_path = "./models/qwen3-4b-instruct"
# If you rename that folder, you have to change it in all 7 files.
# With this config file, you change it ONCE here and all scripts update.
#
# HOW TO USE:
#   from config import MODEL_PATH, TRAIN_FILE, LORA_RANK
#   # now you can use MODEL_PATH anywhere in that script
# =============================================================================

from pathlib import Path

# =============================================================================
# SECTION 1: FOLDER PATHS
# =============================================================================
#
# Path(__file__) = the full path to THIS file (config.py)
# .parent        = the folder containing config.py (which is /scripts/)
# .parent again  = the folder containing /scripts/ (the ROOT of our project)
#
# So ROOT always points to qwen3-lora-project/ no matter where you run
# the script from. This makes paths "relative to project root" not
# "relative to where you opened your terminal".
#
ROOT = Path(__file__).parent.parent   # qwen3-lora-project/

# Where we download the HuggingFace model weights
MODEL_PATH = ROOT / "models" / "qwen3-4b-instruct"

# Where you put your PDF files
PDF_FOLDER = ROOT / "my_pdfs"

# Where processed training data (JSONL files) will be saved
DATA_DIR = ROOT / "data"

# Parent folder for all training outputs
OUTPUT_DIR = ROOT / "output"


# =============================================================================
# SECTION 2: DATA FILE PATHS
# =============================================================================

# The main training file — instruction/response pairs in JSONL format
# JSONL = JSON Lines = each line is one valid JSON object
# Example line: {"instruction": "Summarize", "input": "...", "output": "..."}
TRAIN_FILE = DATA_DIR / "training_data.jsonl"

# Optional: a smaller set of examples used to measure performance
# during training WITHOUT the model learning from them
EVAL_FILE  = DATA_DIR / "eval_data.jsonl"

# Intermediate file: raw text chunks extracted from PDFs before labeling
RAW_CHUNKS_FILE = DATA_DIR / "raw_text_chunks.jsonl"


# =============================================================================
# SECTION 3: OUTPUT / RESULTS PATHS
# =============================================================================

# Where LoRA adapter weights get saved after training
LORA_OUT = OUTPUT_DIR / "qwen3-lora"

# Where DoRA adapter weights get saved after training
DORA_OUT = OUTPUT_DIR / "qwen3-dora"

# Where the MERGED model (base + adapter combined) gets saved
MERGED_OUT = OUTPUT_DIR / "qwen3-lora-merged"

# Final GGUF file path (the format Ollama understands)
GGUF_LORA_OUT = OUTPUT_DIR / "qwen3-lora-finetuned.gguf"
GGUF_DORA_OUT = OUTPUT_DIR / "qwen3-dora-finetuned.gguf"


# =============================================================================
# SECTION 4: MODEL SETTINGS
# =============================================================================

# The HuggingFace repo ID — this is the "address" of the model on HuggingFace
# Format: "OrganizationName/ModelName"
HF_MODEL_REPO = "Qwen/Qwen3-4B-Instruct-2507"


# =============================================================================
# SECTION 5: LoRA / DoRA HYPERPARAMETERS
# =============================================================================
#
# WHAT IS A HYPERPARAMETER?
# Regular parameters = things the model LEARNS during training (the weights)
# Hyperparameters = settings YOU control BEFORE training starts
# They control HOW the training happens, not WHAT is being learned.
#
# LORA_RANK (r):
#   The "size" of the LoRA adapter matrices.
#   Think of it like the "resolution" of what the adapter can learn.
#   - r=4  → tiny adapter, very fast, learns simple patterns
#   - r=8  → good balance for CPU training (we use this)
#   - r=16 → more capacity, 2x slower, better for complex tasks
#   - r=64 → large adapter, used on GPU with big datasets
#   Rule of thumb: start with r=8, increase if results are poor.
#
LORA_RANK = 8

#
# LORA_ALPHA:
#   A scaling factor. Controls how STRONGLY the adapter influences the model.
#   Think of it like a "volume knob" for the adapter's effect.
#   Standard practice: set alpha = 2 × rank
#   So rank=8 → alpha=16
#   Why? At this ratio the effective learning rate is stable.
#
LORA_ALPHA = 16

#
# LORA_DROPOUT:
#   During training, randomly "turn off" some adapter neurons with this probability.
#   This prevents the model from memorizing training data (overfitting).
#   0.05 = 5% chance each neuron is ignored on any given step.
#   For small datasets, keep this. For large datasets, can set to 0.
#
LORA_DROPOUT = 0.05

#
# TARGET_MODULES:
#   WHICH layers inside the transformer to attach LoRA adapters to.
#   A transformer has many types of layers. We attach to the "attention"
#   layers (q, k, v, o) and the "feed-forward" layers (gate, up, down).
#   These are the layers that do the most "thinking" in the model.
#
#   q_proj = Query projection (what am I looking for?)
#   k_proj = Key projection (what do I have?)
#   v_proj = Value projection (what information do I carry?)
#   o_proj = Output projection (combine attention results)
#   gate_proj, up_proj, down_proj = Feed-forward network layers
#
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]


# =============================================================================
# SECTION 6: TRAINING HYPERPARAMETERS
# =============================================================================

#
# MAX_SEQ_LEN (max sequence length):
#   Maximum number of tokens in one training example.
#   A "token" is roughly 3/4 of a word (so 512 tokens ≈ 380 words).
#   Longer = model sees more context, but uses exponentially more memory.
#   On CPU with 32GB RAM: keep at 512.
#   If you had a GPU: could use 2048 or 4096.
#
MAX_SEQ_LEN = 512

#
# EPOCHS:
#   One epoch = the model sees every training example ONCE.
#   2 epochs = it sees each example twice.
#   On CPU, even 1 epoch takes hours. Start with 1.
#   If results are bad, try 2. More than 3 often causes overfitting.
#
EPOCHS = 1

#
# BATCH_SIZE (per_device_train_batch_size):
#   How many examples the model processes SIMULTANEOUSLY before updating weights.
#   On CPU: always 1. We don't have the memory for more.
#   On GPU (16GB): could do 4-8.
#
BATCH_SIZE = 1

#
# GRAD_ACCUM (gradient_accumulation_steps):
#   Since batch_size=1 is too small for stable training, we "fake" a larger
#   batch by accumulating gradients over multiple steps before updating.
#   Effective batch size = BATCH_SIZE × GRAD_ACCUM = 1 × 8 = 8
#   This means the model collects gradients from 8 examples before
#   taking one weight update step. Same result as batch_size=8, less memory.
#
GRAD_ACCUM = 8

#
# LEARNING_RATE:
#   How big of a step the model takes when updating its weights.
#   Too high = unstable training, model "jumps around" and learns nothing
#   Too low  = training takes forever, barely moves
#   2e-4 = 0.0002 — standard for LoRA fine-tuning
#
LEARNING_RATE = 2e-4

#
# SAVE_STEPS:
#   Save a checkpoint every N steps.
#   A checkpoint = a snapshot of the adapter weights at that point.
#   If training crashes at step 200, you can resume from step 100.
#
SAVE_STEPS = 50

#
# LOGGING_STEPS:
#   Print training loss every N steps to terminal.
#   Loss = a number measuring how wrong the model currently is.
#   It should go DOWN over time. If it goes up, something is wrong.
#
LOGGING_STEPS = 5

#
# PDF PROCESSING SETTINGS
#
# How many characters per chunk when splitting PDF text
PDF_CHUNK_SIZE = 800

# Max chunks to extract per PDF (keeps dataset balanced, prevents one
# huge PDF from dominating the training data)
MAX_CHUNKS_PER_PDF = 30

# Minimum characters for a chunk to be considered valid training data
MIN_CHUNK_LEN = 150


# =============================================================================
# UTILITY: Auto-create folders if they don't exist yet
# =============================================================================
# When you import config.py, this runs automatically and creates
# any missing folders. Prevents "FileNotFoundError" on first run.

def ensure_dirs():
    """Create all necessary project directories."""
    for d in [DATA_DIR, OUTPUT_DIR, LORA_OUT, DORA_OUT, MERGED_OUT, PDF_FOLDER]:
        d.mkdir(parents=True, exist_ok=True)

# Run automatically on import
ensure_dirs()
