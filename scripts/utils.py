# =============================================================================
# utils.py — Shared Helper Functions Used by ALL Other Scripts
# =============================================================================
#
# WHAT IS THIS FILE?
# This is a "toolbox" file. It contains small reusable functions that
# multiple scripts need. Instead of copy-pasting the same function into
# every script, we write it once here and import it anywhere.
#
# ANALOGY:
# Think of utils.py like a kitchen knife set. Every chef (script) in the
# kitchen (project) uses knives, but you don't buy a new set for each chef.
# You keep one set in a drawer (utils.py) and everyone reaches for it.
#
# WHAT'S IN HERE:
#   1. Logging setup          — consistent colored terminal output
#   2. Timer                  — measure how long training takes
#   3. JSON helpers           — read/write JSONL files safely
#   4. Dataset stats          — count and preview training data
#   5. Format checker         — verify examples are valid before training
#   6. Token counter          — estimate how long sequences are
# =============================================================================

import json
import time
import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional


# =============================================================================
# 1. LOGGING SETUP
# =============================================================================
#
# WHAT IS LOGGING?
# Instead of using print() everywhere, we use a "logger".
# A logger lets you:
#   - Add timestamps to every message
#   - Set severity levels (INFO, WARNING, ERROR)
#   - Easily turn off debug messages in production
#
# Levels (from least to most severe):
#   DEBUG   → very detailed, every small step (usually hidden)
#   INFO    → normal progress messages ("Loading model...")
#   WARNING → something unexpected but not fatal ("No eval file found")
#   ERROR   → something broke ("File not found")
#

def get_logger(name: str) -> logging.Logger:
    """
    Create and return a logger with a consistent format.
    
    Usage in any script:
        from utils import get_logger
        log = get_logger(__name__)
        log.info("Starting training...")
        log.warning("Dataset is small, consider adding more data")
        log.error("Model file not found!")
    
    Args:
        name: Usually pass __name__ which gives the current file's name.
              This way log messages show which file they came from.
    
    Returns:
        A configured Logger object.
    """
    logger = logging.getLogger(name)
    
    # Only configure if not already set up (prevents duplicate messages)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Create a handler that writes to terminal (stdout)
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        
        # Format: [2025-01-15 14:30:22] [INFO] [train_lora] Starting training...
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


# =============================================================================
# 2. TIMER — MEASURE HOW LONG THINGS TAKE
# =============================================================================
#
# Training on CPU takes hours. A timer helps you know:
#   - How long the download took
#   - How long PDF processing took
#   - How long each epoch takes (so you can estimate total time)
#

class Timer:
    """
    Simple stopwatch to measure elapsed time.
    
    Usage:
        timer = Timer("Model loading")
        timer.start()
        # ... load model ...
        timer.stop()   # prints: "Model loading took 2m 34s"
    
    Or as a context manager (cleaner):
        with Timer("Model loading"):
            # ... load model ...
        # automatically prints time when block exits
    """
    
    def __init__(self, label: str = "Operation"):
        self.label = label
        self._start = None
        self.log = get_logger("Timer")
    
    def start(self):
        self._start = time.time()
        self.log.info(f"{self.label} — started")
        return self
    
    def stop(self) -> float:
        if self._start is None:
            self.log.warning("Timer was stopped before being started!")
            return 0.0
        elapsed = time.time() - self._start
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        self.log.info(f"{self.label} — finished in {mins}m {secs}s")
        return elapsed
    
    # These two methods make it work as a "with" block
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, *args):
        self.stop()


# =============================================================================
# 3. JSONL FILE HELPERS
# =============================================================================
#
# WHAT IS JSONL?
# JSON Lines format = a text file where EACH LINE is a valid JSON object.
#
# Regular JSON file looks like:
#   [
#     {"instruction": "...", "input": "...", "output": "..."},
#     {"instruction": "...", "input": "...", "output": "..."}
#   ]
#
# JSONL file looks like:
#   {"instruction": "...", "input": "...", "output": "..."}
#   {"instruction": "...", "input": "...", "output": "..."}
#
# WHY JSONL INSTEAD OF JSON?
#   - You can READ it line by line without loading the entire file into memory
#   - You can APPEND new lines without rewriting the whole file
#   - If the file gets corrupted, you only lose one line, not everything
#   - Perfect for large training datasets (millions of examples)
#

def save_jsonl(data: List[Dict], filepath: Path, mode: str = "w") -> int:
    """
    Save a list of dictionaries to a JSONL file.
    
    Args:
        data:     List of dicts to save. Each dict becomes one line.
        filepath: Where to save the file (Path object or string).
        mode:     "w" = overwrite, "a" = append to existing file
    
    Returns:
        Number of lines written.
    
    Example:
        examples = [
            {"instruction": "Summarize this", "input": "...", "output": "..."},
            {"instruction": "Explain this",   "input": "...", "output": "..."},
        ]
        save_jsonl(examples, DATA_DIR / "training_data.jsonl")
    """
    log = get_logger("save_jsonl")
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    count = 0
    with open(filepath, mode, encoding="utf-8") as f:
        for item in data:
            # ensure_ascii=False keeps Arabic, Chinese, Urdu characters intact
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    
    log.info(f"Saved {count} examples to {filepath}")
    return count


def load_jsonl(filepath: Path, skip_invalid: bool = True) -> List[Dict]:
    """
    Load a JSONL file into a list of dictionaries.
    
    Args:
        filepath:     Path to the .jsonl file.
        skip_invalid: If True, skip lines that can't be parsed as JSON.
                      If False, raise an error on bad lines.
    
    Returns:
        List of dicts, one per line in the file.
    
    Example:
        examples = load_jsonl(TRAIN_FILE)
        print(f"Loaded {len(examples)} examples")
        print(examples[0])  # {'instruction': ..., 'input': ..., 'output': ...}
    """
    log = get_logger("load_jsonl")
    filepath = Path(filepath)
    
    if not filepath.exists():
        log.warning(f"File not found: {filepath}")
        return []
    
    data = []
    skipped = 0
    
    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:          # skip blank lines
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                if skip_invalid:
                    log.warning(f"Skipping invalid JSON on line {line_num}")
                    skipped += 1
                else:
                    raise
    
    log.info(f"Loaded {len(data)} examples from {filepath} (skipped {skipped})")
    return data


# =============================================================================
# 4. TRAINING DATA VALIDATION
# =============================================================================
#
# Before we hand data to the trainer, we verify every example has:
#   - "instruction" field (non-empty string)
#   - "output" field (non-empty string, and not the placeholder)
#   - "input" field (optional, but if present should be a string)
#
# WHY VALIDATE?
# Bad data causes silent failures. The trainer might run for 3 hours
# and produce a useless model because half the examples had empty outputs.
# Better to catch this BEFORE training starts.
#

def validate_examples(data: List[Dict]) -> List[Dict]:
    """
    Filter out invalid training examples and report what was removed.
    
    A valid example must have:
        - "instruction": non-empty string
        - "output":      non-empty string, not the placeholder "FILL_THIS_IN"
    
    Args:
        data: Raw list of examples (from load_jsonl).
    
    Returns:
        Cleaned list with only valid examples.
    """
    log = get_logger("validate")
    
    valid = []
    reasons = {"missing_instruction": 0, "missing_output": 0,
               "placeholder_output": 0, "too_short": 0}
    
    for item in data:
        # Check instruction exists and is not empty
        if not item.get("instruction", "").strip():
            reasons["missing_instruction"] += 1
            continue
        
        # Check output exists and is not empty
        output = item.get("output", "").strip()
        if not output:
            reasons["missing_output"] += 1
            continue
        
        # Check output is not the placeholder we set when auto-generating
        if output == "FILL_THIS_IN":
            reasons["placeholder_output"] += 1
            continue
        
        # Check output is at least 10 characters (not just "OK" or "Yes")
        if len(output) < 10:
            reasons["too_short"] += 1
            continue
        
        valid.append(item)
    
    removed = len(data) - len(valid)
    if removed > 0:
        log.warning(f"Removed {removed} invalid examples: {reasons}")
    
    log.info(f"Valid examples: {len(valid)} / {len(data)}")
    return valid


# =============================================================================
# 5. DATASET STATISTICS
# =============================================================================

def print_dataset_stats(data: List[Dict], label: str = "Dataset"):
    """
    Print a summary of the training dataset to the terminal.
    Shows count, average instruction length, output length, and 2 samples.
    
    Args:
        data:  List of training examples.
        label: A label for the printout (e.g. "Training set", "Eval set").
    """
    log = get_logger("stats")
    
    if not data:
        log.warning(f"{label}: EMPTY — no examples found!")
        return
    
    instruction_lens = [len(d.get("instruction", "") + d.get("input", ""))
                        for d in data]
    output_lens      = [len(d.get("output", "")) for d in data]
    
    log.info(f"{'='*50}")
    log.info(f"{label} Summary")
    log.info(f"{'='*50}")
    log.info(f"  Total examples:          {len(data)}")
    log.info(f"  Avg instruction+input:   {sum(instruction_lens)//len(instruction_lens)} chars")
    log.info(f"  Avg output length:       {sum(output_lens)//len(output_lens)} chars")
    log.info(f"  Max instruction+input:   {max(instruction_lens)} chars")
    log.info(f"  Max output length:       {max(output_lens)} chars")
    log.info(f"{'='*50}")
    log.info("Sample example #1:")
    log.info(f"  Instruction: {data[0].get('instruction','')[:80]}...")
    log.info(f"  Output:      {data[0].get('output','')[:80]}...")
    if len(data) > 1:
        log.info("Sample example #2:")
        log.info(f"  Instruction: {data[1].get('instruction','')[:80]}...")
        log.info(f"  Output:      {data[1].get('output','')[:80]}...")
    log.info(f"{'='*50}")


# =============================================================================
# 6. FORMAT EXAMPLE FOR QWEN3 CHAT TEMPLATE
# =============================================================================
#
# WHAT IS A CHAT TEMPLATE?
# Qwen3 (like most modern instruct models) was trained to expect input
# in a specific format with special tokens marking who is speaking.
# If we give it raw text without this format, it won't understand the
# boundary between "user question" and "assistant answer".
#
# The Qwen3 chat format looks like:
#   <|im_start|>user
#   [your instruction + input here]
#   <|im_end|>
#   <|im_start|>assistant
#   [the answer here]
#   <|im_end|>
#
# The tokenizer's apply_chat_template() method handles this automatically.
# We just pass a list of {"role": ..., "content": ...} dicts.
#

def format_for_qwen3(example: Dict, tokenizer) -> Dict:
    """
    Convert a raw training example into Qwen3's chat template format.
    
    Input example format:
        {
            "instruction": "Summarize the following passage.",
            "input":       "Text from PDF...",    ← optional
            "output":      "The passage discusses..."
        }
    
    Output format:
        {
            "text": "<|im_start|>user\nSummarize...\n<|im_end|>\n<|im_start|>assistant\n..."
        }
    
    Args:
        example:   One training example dict.
        tokenizer: The loaded HuggingFace tokenizer (knows the special tokens).
    
    Returns:
        Dict with single "text" key containing the fully formatted string.
    """
    # Build the user message: combine instruction + input (if input exists)
    instruction = example.get("instruction", "").strip()
    input_text  = example.get("input", "").strip()
    
    if input_text:
        user_content = f"{instruction}\n\n{input_text}"
    else:
        user_content = instruction
    
    # Build the conversation as a list of turns
    messages = [
        {"role": "user",      "content": user_content},
        {"role": "assistant", "content": example.get("output", "").strip()},
    ]
    
    # Let the tokenizer apply the official chat template
    # tokenize=False means we get back a STRING, not token IDs
    # add_generation_prompt=False means we include the assistant's answer
    #   (we want the model to learn the answer, not just predict it)
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )
    
    return {"text": formatted}


# =============================================================================
# 7. SYSTEM INFO PRINTER
# =============================================================================

def print_system_info():
    """Print Python, PyTorch, and hardware info. Useful for debugging."""
    log = get_logger("sysinfo")
    
    import platform
    log.info(f"Python:   {platform.python_version()}")
    log.info(f"Platform: {platform.system()} {platform.machine()}")
    
    try:
        import torch
        log.info(f"PyTorch:  {torch.__version__}")
        log.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            log.info(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            log.info("Running on CPU (Intel Arc or no GPU detected)")
    except ImportError:
        log.warning("PyTorch not installed yet")
    
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024**3)
        log.info(f"RAM: {ram_gb:.1f} GB total")
    except ImportError:
        pass  # psutil not required
