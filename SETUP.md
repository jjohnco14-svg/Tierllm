# TierLLM Setup Guide

## Requirements
- Python 3.9 or higher
- 8GB+ RAM recommended (works with less, just slower)
- A GGUF model file (see step 3)

---

## Step 1 — Install Python dependencies

### CPU-only machines (no NVIDIA GPU) — HP ProBook, most laptops
```bash
pip install psutil
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### NVIDIA GPU machines
```bash
pip install psutil pynvml
CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python
```

### Mac (Apple Silicon — M1/M2/M3)
```bash
pip install psutil
CMAKE_ARGS="-DLLAMA_METAL=on" pip install llama-cpp-python
```

> **Note for Windows users:** If the llama-cpp-python install fails,
> try the pre-built wheel:
> `pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`

---

## Step 2 — Get a GGUF model

Create a `models/` folder and download a model into it.

**Recommended for first run (fast download, works on 8GB RAM):**
```bash
mkdir models
# Option A: use huggingface-hub
pip install huggingface-hub
huggingface-cli download bartowski/Llama-3.2-3B-Instruct-GGUF \
    Llama-3.2-3B-Instruct-Q4_K_M.gguf \
    --local-dir models/
```

**Option B: manual download**
Go to https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF
Download `Llama-3.2-3B-Instruct-Q4_K_M.gguf` into the `models/` folder.

**For 16GB RAM (your ProBook can handle these):**
| Model | Size | RAM needed | Download |
|-------|------|-----------|---------|
| Llama 3.2 3B Q4 | 2.0GB | ~3.5GB | bartowski/Llama-3.2-3B-Instruct-GGUF |
| Mistral 7B Q4 | 4.1GB | ~6.0GB | TheBloke/Mistral-7B-Instruct-v0.2-GGUF |
| Llama 3.1 8B Q4 | 4.7GB | ~7.0GB | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF |
| Mistral 7B Q8 | 7.7GB | ~9.5GB | TheBloke/Mistral-7B-Instruct-v0.2-GGUF |

---

## Step 3 — Configure

Edit `config.py` and set your model path:
```python
MODEL_PATH = "./models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
```

Optionally adjust:
```python
CONTEXT_LENGTH = 4096   # reduce to 2048 to save ~500MB RAM
RAM_SAFETY_MARGIN = 0.75  # how much of available RAM to use
```

---

## Step 4 — Run

**Chat mode:**
```bash
python cli.py
```

**Benchmark mode** (for Phase 2 validation and HARDWARE_TESTED.md PRs):
```bash
python cli.py --benchmark
```

**Override model at runtime:**
```bash
python cli.py --model models/some-other-model.gguf
```

---

## Troubleshooting

**`llama_cpp` import error:**
Run the CPU-only install command from Step 1 again. The standard
`pip install llama-cpp-python` tries to build from source and will
fail on most machines without build tools.

**`use_mlock=True` error on Linux:**
Your user may not have permission to lock memory pages.
Either run with `sudo`, or set `use_mlock=False` in engine.py line ~108.
Or increase the mlock limit: `ulimit -l unlimited`

**Model loads but generation is extremely slow (<0.5 tok/s):**
Your model is too large for your RAM and is swapping heavily.
Try a smaller model (3B Q4 instead of 7B Q8).

**`psutil` not found:**
```bash
pip install psutil
```

---

## Contributing benchmarks

After running `python cli.py --benchmark`, a `benchmark_result.json`
file is created. Open a PR adding your results to `HARDWARE_TESTED.md`.

Format:
```
| Your CPU | RAM | GPU | Model | tok/s | Mode |
```
