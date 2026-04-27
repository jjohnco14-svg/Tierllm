# TierLLM

**Adaptive Parallel Tiered Inference Engine**

Run large language models on any hardware by intelligently distributing
model weights across GPU VRAM → CPU RAM → SSD — with async prefetching
so disk reads never block compute.

```
GPU VRAM   [████████░░░░░░░░]  hot layers     → fastest
CPU RAM    [████████████░░░░]  active layers  → fast
SSD        [░░░░░░░░████████]  cold layers    → prefetched ahead
```

## Why TierLLM

Normal llama.cpp on a 16GB RAM machine with a 12B model:
- Model partially fits → OS swaps randomly to pagefile
- Every layer boundary stalls waiting for disk reads
- You get thrashing, system lag, Chrome crashes

TierLLM:
- Profiles your exact hardware at startup
- Calculates the optimal RAM/SSD split
- Starts an async prefetch thread: while layer N is computing,
  layer N+2 is already being loaded from SSD into RAM
- Parses the GGUF file directly to know exact layer byte offsets
- Uses OS-native prefetch (madvise on Linux, PrefetchVirtualMemory on Windows)

## Benchmarks (HP ProBook i5-6200U, 16GB RAM, No GPU, M.2 SATA SSD)

| Model | Size | Mode | tok/s |
|-------|------|------|-------|
| Llama 3.2 3B Q4_K_M | 2.0GB | ram_only | 7.92 |
| Mistral 7B Q4_K_M | 4.1GB | ram_only | 3.99 |
| Mistral NeMo 12B Q4_K_M | 7.1GB | split | 2.15 |

> These are CPU-only numbers on a 2016 laptop with no GPU.
> The 12B model would fail to run stably on this hardware without TierLLM's managed split.

## Quick Start

See [SETUP.md](SETUP.md) for full install instructions.

```bash
# 1. Install (CPU-only)
pip install psutil
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

# 2. Download a model
pip install huggingface-hub
hf download bartowski/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-Q4_K_M.gguf --local-dir models/

# 3. Set model path in config.py
MODEL_PATH = "./models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"

# 4. Run
python cli.py

# 5. Benchmark
python cli.py --benchmark
```

## Architecture

```
cli.py
  └── engine.py
        ├── profiler.py     → detects RAM, VRAM, SSD speed
        ├── allocator.py    → calculates GPU/RAM/SSD split
        ├── os_prefetch.py  → GGUF layer parser + OS prefetch hints
        ├── prefetcher.py   → async prefetch thread (N+2 lookahead)
        ├── scheduler.py    → advances prefetch per layer
        └── context.py      → KV cache overflow to SSD
```

## Allocation Modes

| Mode | When | Description |
|------|------|-------------|
| `vram_only` | Model fits in GPU VRAM | All layers on GPU |
| `ram_only` | Model fits in RAM | All layers in RAM |
| `split` | Model partially fits | RAM + SSD split |
| `tiered` | Model much larger than RAM | VRAM + RAM + SSD |

## Contribute Benchmarks

Run `python cli.py --benchmark` → get `benchmark_result.json` → open a PR to [HARDWARE_TESTED.md](HARDWARE_TESTED.md).

Every hardware config helps validate the allocator across real machines.

## Status

| Component | Status |
|-----------|--------|
| Hardware profiler | ✅ Working |
| Memory allocator | ✅ Working |
| GGUF layer parser | ✅ Working |
| OS prefetch (Windows) | ✅ Working |
| OS prefetch (Linux madvise) | ✅ Working |
| Async prefetch thread | ✅ Working |
| CLI + benchmark mode | ✅ Working |
| Kaggle benchmark notebook | ✅ Included |
| KV cache SSD overflow | 🔧 Planned |
| Real madvise speedup proof | 🔧 Needs Kaggle/Linux benchmark |

## License

Apache 2.0
