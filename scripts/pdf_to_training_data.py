# =============================================================================
# 02_pdf_to_training_data.py — Extract PDFs and Build Training Dataset
# =============================================================================
#
# WHAT DOES THIS SCRIPT DO?
# Reads every PDF in your my_pdfs/ folder, extracts the text, splits it into
# chunks, then uses your LOCAL Ollama Qwen3 model to generate question-answer
# pairs from each chunk. The result is a JSONL training file.
#
# WHY DO WE NEED TRAINING DATA IN THIS FORMAT?
# LoRA fine-tuning teaches the model to respond in a specific way by showing it
# many examples of (instruction, input, expected output) triples.
# The model looks at the instruction+input and learns to produce the output.
# The more examples, the more the model learns your domain/style.
#
# THE PIPELINE (step by step):
#
#   PDF file
#     ↓  (PyMuPDF reads each page and extracts raw text)
#   Raw text string
#     ↓  (we split it into chunks of ~800 characters)
#   Text chunks (each chunk = one standalone piece of information)
#     ↓  (we send each chunk to Ollama and ask it to summarize/explain)
#   Instruction-output pair
#     ↓  (we save all pairs to a .jsonl file)
#   training_data.jsonl  ← this is what trains the LoRA adapter
#
# WHY USE OLLAMA TO GENERATE OUTPUTS?
# Labeling training data manually is extremely slow.
# Your Ollama Qwen3 model is ALREADY good at summarizing/explaining.
# So we use it to auto-generate "what a good answer looks like" for each chunk.
# We're essentially teaching the fine-tuned model to match Qwen3's quality
# but on YOUR specific domain knowledge from your PDFs.
# This technique is called "Self-Instruct" or "Knowledge Distillation".
#
# WHAT IS PyMuPDF (fitz)?
# PyMuPDF is a Python library for reading PDF files.
# "fitz" is its import name (historical — the original C library was called MuPDF,
# and fitz was the Python binding author's name).
# It reads PDF pages and extracts their text content as plain strings.
# It handles multi-column layouts, tables, and different fonts reasonably well.
#
# RUN THIS SCRIPT:
#   python scripts/02_pdf_to_training_data.py
#   (make sure Ollama is running: ollama serve in another terminal)
# =============================================================================

import sys
import os
import json
import subprocess
import re
from pathlib import Path
from typing import List, Dict, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    PDF_FOLDER, DATA_DIR, TRAIN_FILE, EVAL_FILE, RAW_CHUNKS_FILE,
    PDF_CHUNK_SIZE, MAX_CHUNKS_PER_PDF, MIN_CHUNK_LEN
)
from utils import get_logger, Timer, save_jsonl, load_jsonl, print_dataset_stats

log = get_logger(__name__)


# =============================================================================
# STEP 1: EXTRACT TEXT FROM PDF
# =============================================================================

def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Open a PDF file and extract all its text as a single string.
    
    HOW IT WORKS:
    PyMuPDF opens the PDF binary, parses each page's content stream,
    and returns the text objects. Text is extracted in reading order
    (top to bottom, left to right).
    
    Args:
        pdf_path: Path to the .pdf file.
    
    Returns:
        Full text content of the PDF as one big string.
        Returns empty string if the PDF has no extractable text
        (e.g. scanned image PDFs without OCR).
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        log.error("PyMuPDF not installed! Run: pip install pymupdf")
        raise
    
    doc = fitz.open(str(pdf_path))
    pages_text = []
    
    for page_num, page in enumerate(doc):
        # get_text() extracts text from the page
        # "text" mode = plain text (other modes: "html", "json", "blocks")
        text = page.get_text("text").strip()
        if text:
            pages_text.append(text)
    
    doc.close()
    
    # Join all pages with a newline separator
    full_text = "\n".join(pages_text)
    return full_text


# =============================================================================
# STEP 2: SPLIT TEXT INTO CHUNKS
# =============================================================================

def split_into_chunks(text: str, chunk_size: int = PDF_CHUNK_SIZE) -> List[str]:
    """
    Split a long text string into smaller chunks of approximately chunk_size chars.
    
    WHY DO WE CHUNK?
    A PDF might have 50,000 words. We can't use the entire PDF as one training
    example because:
      1. The model has a MAX_SEQ_LEN limit (512 tokens on CPU)
      2. One huge example = one training signal. 1000 small chunks = 1000 signals.
      3. Smaller chunks are more focused — one topic per chunk is better.
    
    HOW WE SPLIT:
    We don't cut mid-word. We split on word boundaries and try to end chunks
    near sentence boundaries (periods) so each chunk is a coherent thought.
    
    Args:
        text:       The full extracted text string.
        chunk_size: Target character count per chunk (from config.py).
    
    Returns:
        List of text chunks, each roughly chunk_size characters.
    """
    # Clean up excessive whitespace and weird characters from PDF extraction
    text = re.sub(r'\n{3,}', '\n\n', text)  # max 2 consecutive newlines
    text = re.sub(r' {2,}', ' ', text)        # max 1 consecutive space
    text = text.strip()
    
    if not text:
        return []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        if end >= len(text):
            # Last chunk — take whatever's left
            chunk = text[start:].strip()
            if len(chunk) >= MIN_CHUNK_LEN:
                chunks.append(chunk)
            break
        
        # Try to end the chunk at a sentence boundary (period + space)
        # Look for the last period within a 200-char window before the hard cutoff
        # This keeps chunks semantically complete
        search_zone = text[end - 200:end]
        last_period = search_zone.rfind(". ")
        
        if last_period != -1:
            # Found a sentence boundary — cut there
            end = (end - 200) + last_period + 1
        
        chunk = text[start:end].strip()
        
        if len(chunk) >= MIN_CHUNK_LEN:
            chunks.append(chunk)
        
        start = end
    
    return chunks


# =============================================================================
# STEP 3: GENERATE TRAINING OUTPUT USING OLLAMA
# =============================================================================

def generate_with_ollama(
    instruction: str,
    input_text: str,
    model: str = "qwen3:4b-instruct-2507-q8_0",
    timeout: int = 120
) -> str:
    """
    Send a prompt to your local Ollama model and get a response.
    
    HOW OLLAMA CLI WORKS:
    "ollama run model_name prompt" starts the model, processes the prompt,
    prints the response to stdout, then exits.
    
    We use subprocess.run() to:
      1. Start the ollama process
      2. Wait for it to finish (up to timeout seconds)
      3. Capture its stdout (the response)
      4. Return the response as a string
    
    WHY SUBPROCESS INSTEAD OF HTTP API?
    The Ollama HTTP API (localhost:11434) is more reliable for production,
    but requires the server to be running. subprocess.run() works even
    without the server — it starts the model directly.
    For better reliability, you could use the HTTP API instead.
    
    Args:
        instruction: The task description ("Summarize the following...")
        input_text:  The content from the PDF chunk
        model:       Which Ollama model to use for generation
        timeout:     Max seconds to wait for a response
    
    Returns:
        The model's response as a string.
        Returns empty string if the call fails or times out.
    """
    prompt = f"{instruction}\n\n{input_text}"
    
    try:
        result = subprocess.run(
            ["ollama", "run", model, prompt],
            capture_output=True,   # capture stdout and stderr
            text=True,             # decode bytes to string
            timeout=timeout,       # don't wait forever
            encoding="utf-8",
        )
        
        if result.returncode != 0:
            log.warning(f"Ollama returned error code {result.returncode}: {result.stderr[:100]}")
            return ""
        
        response = result.stdout.strip()
        
        # Remove any "thinking" blocks if model outputs them
        # Some Qwen3 versions output <think>...</think> before the answer
        response = re.sub(r'<think>.*?</think>', '', response, flags=re.DOTALL).strip()
        
        return response
        
    except subprocess.TimeoutExpired:
        log.warning(f"Ollama timed out after {timeout}s for this chunk")
        return ""
    except FileNotFoundError:
        log.error("Ollama not found! Make sure 'ollama' is in your PATH")
        log.error("Run 'ollama serve' in another terminal first")
        return ""


# =============================================================================
# STEP 4: BUILD THE FULL DATASET
# =============================================================================

# These are the instruction TYPES we generate for each chunk.
# We create MULTIPLE examples per chunk with different instructions.
# This makes the model versatile — it learns to do different tasks
# with the same domain knowledge.
INSTRUCTION_TEMPLATES = [
    "Summarize the following passage in 2-3 clear sentences.",
    "Extract the key facts and main points from this text as a concise explanation.",
    "Explain the main idea of this passage in simple, easy-to-understand language.",
]


def process_single_pdf(pdf_path: Path) -> List[Dict]:
    """
    Process one PDF file end-to-end and return training examples.
    
    Pipeline:
        PDF → full text → chunks → (instruction, output) pairs
    
    Args:
        pdf_path: Path to a .pdf file
    
    Returns:
        List of training example dicts ready for JSONL saving
    """
    log.info(f"Processing: {pdf_path.name}")
    
    # Extract text
    full_text = extract_text_from_pdf(pdf_path)
    
    if not full_text.strip():
        log.warning(f"  No extractable text in {pdf_path.name} (may be a scanned image PDF)")
        return []
    
    log.info(f"  Extracted {len(full_text):,} characters of text")
    
    # Split into chunks
    chunks = split_into_chunks(full_text)
    log.info(f"  Split into {len(chunks)} chunks")
    
    # Limit chunks per PDF so no single PDF dominates the dataset
    if len(chunks) > MAX_CHUNKS_PER_PDF:
        log.info(f"  Limiting to {MAX_CHUNKS_PER_PDF} chunks (config: MAX_CHUNKS_PER_PDF)")
        # Take evenly spaced chunks rather than just the first N
        # This gives coverage across the whole document
        step = len(chunks) // MAX_CHUNKS_PER_PDF
        chunks = chunks[::step][:MAX_CHUNKS_PER_PDF]
    
    examples = []
    
    for chunk_idx, chunk in enumerate(chunks):
        log.info(f"  Chunk {chunk_idx + 1}/{len(chunks)} — generating outputs via Ollama...")
        
        # Generate one example per instruction template
        for instruction in INSTRUCTION_TEMPLATES:
            output = generate_with_ollama(instruction, chunk)
            
            if output:  # only save if Ollama returned something
                examples.append({
                    "instruction": instruction,
                    "input":       chunk,
                    "output":      output,
                    "source_pdf":  pdf_path.name,   # track which PDF it came from
                    "chunk_idx":   chunk_idx,
                })
    
    log.info(f"  Generated {len(examples)} training examples from {pdf_path.name}")
    return examples


def build_dataset():
    """
    Main function: process all PDFs and build train/eval split.
    
    TRAIN / EVAL SPLIT:
    We split the final dataset into:
      - Training set (90%): the model LEARNS from these
      - Eval set (10%):     we MEASURE performance on these (model never trains on them)
    
    WHY HAVE AN EVAL SET?
    During training, the model's loss on training data always goes down
    (it's literally optimizing for that). But we need to know if it's
    actually getting BETTER at the task, or just memorizing the training data.
    The eval set is "unseen" data — good eval loss = model generalizes well.
    """
    log.info("=" * 60)
    log.info("PDF → Training Data Pipeline")
    log.info("=" * 60)
    
    # Find all PDFs
    pdf_files = list(PDF_FOLDER.glob("*.pdf"))
    
    if not pdf_files:
        log.error(f"No PDF files found in {PDF_FOLDER}")
        log.error("Put your PDF files in the my_pdfs/ folder and re-run")
        return
    
    log.info(f"Found {len(pdf_files)} PDF files: {[f.name for f in pdf_files]}")
    log.info("Ollama must be running for auto-generation.")
    log.info("If Ollama is not running, start it with: ollama serve")
    log.info("-" * 60)
    
    all_examples = []
    
    with Timer("Total PDF processing"):
        for pdf_path in pdf_files:
            examples = process_single_pdf(pdf_path)
            all_examples.extend(examples)
            log.info(f"Running total: {len(all_examples)} examples so far")
    
    if not all_examples:
        log.error("No training examples were generated!")
        log.error("Check: 1) PDFs have extractable text, 2) Ollama is running")
        return
    
    log.info(f"\nTotal examples generated: {len(all_examples)}")
    
    # Save raw chunks for inspection/debugging
    save_jsonl(all_examples, RAW_CHUNKS_FILE)
    
    # Shuffle before splitting (so each PDF is represented in both sets)
    import random
    random.seed(42)     # seed=42 means the shuffle is REPRODUCIBLE
                        # running this script twice gives the same split
    random.shuffle(all_examples)
    
    # 90/10 train/eval split
    split_idx = int(len(all_examples) * 0.9)
    train_data = all_examples[:split_idx]
    eval_data  = all_examples[split_idx:]
    
    # Save both files
    save_jsonl(train_data, TRAIN_FILE)
    save_jsonl(eval_data,  EVAL_FILE)
    
    # Print statistics
    print_dataset_stats(train_data, "Training set")
    print_dataset_stats(eval_data,  "Eval set")
    
    log.info("=" * 60)
    log.info("Dataset creation COMPLETE!")
    log.info(f"  Training:  {len(train_data)} examples → {TRAIN_FILE}")
    log.info(f"  Eval:      {len(eval_data)} examples → {EVAL_FILE}")
    log.info("Next step: python scripts/03_train_lora.py")
    log.info("=" * 60)


if __name__ == "__main__":
    build_dataset()
