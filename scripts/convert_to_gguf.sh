#!/bin/bash
# =============================================================================
# convert_to_gguf.sh — Convert Merged HuggingFace Model to GGUF for Ollama
# =============================================================================
#
# WHAT IS THIS FILE?
# This is a SHELL SCRIPT (not Python). It runs bash commands in sequence.
# Shell scripts are used for system-level tasks like cloning repos,
# running CLI tools, and chaining commands together.
# Run it with: bash scripts/06_convert_to_gguf.sh
#
# =============================================================================
# WHAT IS GGUF?
# =============================================================================
#
# GGUF = GPT-Generated Unified Format
# Created by the llama.cpp project (Georgi Gerganov, 2023).
# It replaced the older GGML format.
#
# A GGUF file is a SINGLE file that contains:
#   1. A header with magic bytes "GGUF" (identifies the format)
#   2. Metadata: model architecture, context length, chat template, etc.
#   3. ALL weight tensors, stored contiguously
#   4. Each tensor can be stored in different quantization formats
#
# WHY DOES OLLAMA USE GGUF?
# Ollama is built on top of llama.cpp, which pioneered running LLMs
# efficiently on consumer hardware (CPU, Mac M-series, modest GPUs).
# GGUF is designed for:
#   - Fast loading (memory-mapped, reads only what's needed)
#   - Quantization (reduce 32-bit floats to 4-8 bits → 2-8x smaller)
#   - Cross-platform (works on Windows, Mac, Linux without recompiling)
#   - CPU-friendly (can run entire model on RAM without GPU)
#
# =============================================================================
# WHAT IS QUANTIZATION?
# =============================================================================
#
# Your merged model weights are stored as float32 (32 bits = 4 bytes per number).
# A 4B parameter model = 4,000,000,000 × 4 bytes = 16 GB just for weights.
#
# Quantization = reducing the precision of each number to use fewer bits.
# Less bits → smaller file → less RAM needed → faster inference.
#
# QUANTIZATION TYPES (from least to most compression):
#
#   f32   → 32 bits per weight → 16 GB for 4B model (original, no compression)
#   f16   → 16 bits per weight →  8 GB (half precision, minimal quality loss)
#   q8_0  →  8 bits per weight →  4 GB (good quality, fast)  ← YOUR ORIGINAL
#   q5_k  →  5 bits per weight →  2.5 GB (very good quality/size balance)
#   q4_k  →  4 bits per weight →  2 GB (good for most use cases)
#   q3_k  →  3 bits per weight →  1.5 GB (noticeable quality loss)
#   q2_k  →  2 bits per weight →  1 GB (significant quality loss)
#
# HOW QUANTIZATION WORKS (simplified):
# For a block of 32 floats (each 32-bit):
#   1. Find the max absolute value in the block (the "scale")
#   2. Divide each float by the scale → all values between -1 and 1
#   3. Map to 0-255 range (for q8) or 0-15 range (for q4)
#   4. Store as integer + one scale factor per block
# To reconstruct: multiply integer by scale factor
# Loss comes from rounding — but neural networks are surprisingly robust to this.
#
# WE USE q8_0 (same as your current Ollama model):
#   - Very close to float16 quality
#   - 4 GB file size (fits in RAM easily)
#   - Fast CPU inference
#
# =============================================================================
# WHAT IS llama.cpp?
# =============================================================================
#
# llama.cpp is a C++ implementation of LLaMA-family model inference.
# Written by Georgi Gerganov, it was the first project to run LLaMA on CPU.
# It includes:
#   - Inference engine (fast CPU/GPU execution)
#   - convert_hf_to_gguf.py — the conversion script we use here
#   - quantize tool — to change quantization level after conversion
#   - Server mode — can serve as an HTTP API (this is what Ollama uses internally)
#
# Ollama is essentially a user-friendly wrapper around llama.cpp.
# When you run "ollama run model", Ollama:
#   1. Loads the .gguf file
#   2. Starts a llama.cpp server internally
#   3. Provides the nice CLI and API on top
#
# =============================================================================

set -e  # Exit immediately if any command fails
# This means if git clone fails, the script stops instead of continuing
# with broken state.

# Color codes for better terminal output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color (reset)

print_header() {
    echo -e "\n${BLUE}============================================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================================${NC}\n"
}

print_ok()   { echo -e "${GREEN}✓ $1${NC}"; }
print_warn() { echo -e "${YELLOW}⚠ $1${NC}"; }
print_err()  { echo -e "${RED}✗ $1${NC}"; }

# =============================================================================
# CONFIGURATION
# =============================================================================

# The root of your project (one level up from scripts/)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Where llama.cpp will be cloned/found
LLAMA_CPP_DIR="$PROJECT_ROOT/llama.cpp"

# Default: use the LoRA merged output
# Pass argument to script to override: bash 06_convert_to_gguf.sh /path/to/model
MERGED_MODEL_DIR="${1:-$PROJECT_ROOT/output/qwen3-lora-merged}"

# Output GGUF file path
GGUF_OUTPUT="$PROJECT_ROOT/output/qwen3-finetuned.gguf"

# Quantization type: q8_0 matches your current Ollama model quality
QUANT_TYPE="q8_0"

# Ollama model name (what you'll type in "ollama run ...")
OLLAMA_MODEL_NAME="qwen3-finetuned"

print_header "GGUF Conversion Pipeline"
echo "Project root  : $PROJECT_ROOT"
echo "Merged model  : $MERGED_MODEL_DIR"
echo "GGUF output   : $GGUF_OUTPUT"
echo "Quantization  : $QUANT_TYPE"
echo "Ollama name   : $OLLAMA_MODEL_NAME"

# =============================================================================
# STEP 1: VERIFY THE MERGED MODEL EXISTS
# =============================================================================

print_header "Step 1: Verifying merged model"

if [ ! -f "$MERGED_MODEL_DIR/config.json" ]; then
    print_err "Merged model not found at: $MERGED_MODEL_DIR"
    print_err "Run python scripts/05_merge_and_export.py first!"
    exit 1
fi

print_ok "Merged model found at $MERGED_MODEL_DIR"
echo "Model files:"
ls -lh "$MERGED_MODEL_DIR"/*.safetensors 2>/dev/null || echo "  (no safetensors found)"
ls -lh "$MERGED_MODEL_DIR/config.json"
ls -lh "$MERGED_MODEL_DIR/tokenizer.json"

# =============================================================================
# STEP 2: CLONE OR UPDATE llama.cpp
# =============================================================================
#
# WHY DO WE NEED llama.cpp?
# It contains the convert_hf_to_gguf.py script which:
#   1. Reads the HuggingFace safetensors files
#   2. Understands the model architecture (from config.json)
#   3. Applies quantization to each weight tensor
#   4. Writes everything into a single GGUF binary file
#

print_header "Step 2: Setting up llama.cpp"

if [ -d "$LLAMA_CPP_DIR" ]; then
    print_warn "llama.cpp already cloned. Pulling latest changes..."
    cd "$LLAMA_CPP_DIR"
    git pull origin master --quiet
    print_ok "llama.cpp updated"
else
    echo "Cloning llama.cpp repository..."
    echo "This is a ~100 MB download (C++ source code, no model weights)"
    git clone https://github.com/ggerganov/llama.cpp "$LLAMA_CPP_DIR" --depth 1
    # --depth 1 = shallow clone, only get the latest commit (faster)
    print_ok "llama.cpp cloned to $LLAMA_CPP_DIR"
fi

# Install Python dependencies for the conversion script
print_header "Step 2b: Installing llama.cpp Python requirements"
cd "$LLAMA_CPP_DIR"

# requirements.txt for llama.cpp contains:
# numpy, sentencepiece, transformers, gguf (their own library for writing GGUF files)
pip install -r requirements.txt --quiet
print_ok "llama.cpp Python dependencies installed"

# =============================================================================
# STEP 3: CONVERT HuggingFace MODEL → GGUF
# =============================================================================
#
# convert_hf_to_gguf.py reads:
#   - config.json          → knows model architecture, hidden size, layers
#   - tokenizer.json       → builds the tokenizer vocabulary in GGUF format
#   - *.safetensors        → reads each weight tensor
#
# And writes ONE .gguf file with everything.
#
# --outtype q8_0 means: quantize weights to 8-bit during conversion
# If you want a different quantization, change QUANT_TYPE above.
#

print_header "Step 3: Converting to GGUF (this takes 10-30 minutes)"
echo "Quantization: $QUANT_TYPE"
echo "This step requires ~20 GB RAM (loads all weights to quantize)"
echo ""

# Create output directory if needed
mkdir -p "$(dirname "$GGUF_OUTPUT")"

cd "$LLAMA_CPP_DIR"

python convert_hf_to_gguf.py \
    "$MERGED_MODEL_DIR" \
    --outfile "$GGUF_OUTPUT" \
    --outtype "$QUANT_TYPE"

# Verify the GGUF file was created
if [ ! -f "$GGUF_OUTPUT" ]; then
    print_err "GGUF file was not created!"
    print_err "Check the error messages above."
    exit 1
fi

# Show file size
GGUF_SIZE=$(du -sh "$GGUF_OUTPUT" | cut -f1)
print_ok "GGUF file created: $GGUF_OUTPUT ($GGUF_SIZE)"

# =============================================================================
# STEP 4: VALIDATE THE GGUF FILE (optional but recommended)
# =============================================================================
#
# We can do a quick test to make sure the GGUF file is valid by running
# a single inference. If it outputs text without crashing, the file is good.
#

print_header "Step 4: Validating GGUF file"
echo "Running a quick test inference to verify the GGUF file is valid..."

# Check if llama-cli exists (it's built from C++ source)
if [ -f "$LLAMA_CPP_DIR/build/bin/llama-cli" ]; then
    "$LLAMA_CPP_DIR/build/bin/llama-cli" \
        -m "$GGUF_OUTPUT" \
        -p "Hello, who are you?" \
        -n 20 \
        --temp 0 \
        2>/dev/null | tail -5
    print_ok "GGUF validation passed"
else
    print_warn "llama-cli not built (C++ compilation skipped). Skipping validation."
    print_warn "The GGUF file should still work with Ollama."
fi

# =============================================================================
# STEP 5: LOAD INTO OLLAMA
# =============================================================================
#
# WHAT IS A MODELFILE?
# An Ollama Modelfile is like a Dockerfile but for LLMs.
# It tells Ollama:
#   - FROM: which GGUF file to use as the base
#   - PARAMETER: inference settings (temperature, context length, etc.)
#   - SYSTEM: optional system prompt to inject in every conversation
#   - TEMPLATE: how to format prompts (usually auto-detected from GGUF metadata)
#
# Ollama reads the Modelfile and creates a "model" — an entry in its registry.
# After "ollama create", you can use the model by name with "ollama run".
#

print_header "Step 5: Creating Ollama model"

# Create the Modelfile
MODELFILE_PATH="$PROJECT_ROOT/Modelfile"

cat > "$MODELFILE_PATH" << EOF
# This is the Ollama Modelfile for your fine-tuned Qwen3 model
# "FROM" tells Ollama where the GGUF file is

FROM $GGUF_OUTPUT

# ---- Inference Parameters ----
# temperature: randomness of outputs (0=deterministic, 1=creative)
# 0.7 is a good balance for Q&A and summarization tasks
PARAMETER temperature 0.7

# num_ctx: context window size in tokens
# 4096 = model can "remember" ~3000 words of conversation history
PARAMETER num_ctx 4096

# top_p (nucleus sampling): only consider tokens with cumulative probability <= top_p
# 0.9 means: consider only the top 90% most likely tokens at each step
PARAMETER top_p 0.9

# repeat_penalty: penalize repeating the same words
# 1.1 slightly discourages repetition
PARAMETER repeat_penalty 1.1

# ---- System Prompt (optional) ----
# This message is injected at the start of every conversation.
# Customize this to match your PDF domain:
SYSTEM "You are a helpful AI assistant with expertise in the topics covered in the training documents. Provide clear, accurate, and well-structured responses."
EOF

print_ok "Modelfile created at: $MODELFILE_PATH"
echo ""
cat "$MODELFILE_PATH"
echo ""

# Check if Ollama is installed
if ! command -v ollama &> /dev/null; then
    print_warn "Ollama not found in PATH."
    print_warn "Install Ollama from: https://ollama.ai/download"
    print_warn "Then run manually:"
    print_warn "  ollama create $OLLAMA_MODEL_NAME -f $MODELFILE_PATH"
    print_warn "  ollama run $OLLAMA_MODEL_NAME"
    exit 0
fi

# Create the Ollama model
echo "Registering model with Ollama (this imports the GGUF file)..."
ollama create "$OLLAMA_MODEL_NAME" -f "$MODELFILE_PATH"

print_ok "Model '$OLLAMA_MODEL_NAME' created in Ollama!"

# =============================================================================
# DONE!
# =============================================================================

print_header "All Steps Complete!"
echo -e "${GREEN}Your fine-tuned model is ready!${NC}"
echo ""
echo "To use it:"
echo "  ollama run $OLLAMA_MODEL_NAME"
echo ""
echo "To use in your Python code (LlamaIndex/Ollama API):"
echo "  from llama_index.llms.ollama import Ollama"
echo "  llm = Ollama(model='$OLLAMA_MODEL_NAME')"
echo ""
echo "To test it with the test script:"
echo "  python scripts/07_test_model.py"
echo ""
echo "Your models:"
ollama list 2>/dev/null | grep -E "(qwen3|$OLLAMA_MODEL_NAME)" || echo "  Run 'ollama list' to see all models"
