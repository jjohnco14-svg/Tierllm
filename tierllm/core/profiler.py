"""
profiler.py — Hardware detection at startup

Detects:
- Total RAM and ACTIVE (currently free/available) RAM
- VRAM if a GPU is present
- SSD sequential read speed (quick benchmark)
- Model file size from GGUF header
"""

import os
import sys
import time
import struct
import tempfile
import platform
import psutil


def get_ram_info() -> dict:
    """
    Returns total RAM and ACTIVE available RAM.
    
    'available' in psutil = RAM not currently used by any process.
    This is what we care about — not total, not free (which excludes cache).
    We use available so we know exactly how much we can safely hand to the model
    without forcing the OS to start swapping other processes out.
    """
    mem = psutil.virtual_memory()
    return {
        "total_gb":     round(mem.total     / (1024 ** 3), 2),
        "available_gb": round(mem.available / (1024 ** 3), 2),
        "used_gb":      round(mem.used      / (1024 ** 3), 2),
        "percent_used": mem.percent,
    }


def get_vram_info() -> dict:
    """
    Attempts to detect GPU VRAM.
    Returns 0 if no GPU or drivers not found.
    Tries pynvml (NVIDIA) first, then falls back to no-GPU.
    """
    vram = {"available_gb": 0.0, "total_gb": 0.0, "name": "None"}

    try:
        import pynvml
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
        name   = pynvml.nvmlDeviceGetName(handle)
        vram = {
            "available_gb": round(info.free  / (1024 ** 3), 2),
            "total_gb":     round(info.total / (1024 ** 3), 2),
            "name": name if isinstance(name, str) else name.decode(),
        }
        pynvml.nvmlShutdown()
    except Exception:
        pass  # No NVIDIA GPU or pynvml not installed — that's fine

    return vram


def get_ssd_speed(path: str = None) -> float:
    """
    Benchmarks sequential read speed of the drive at `path`.
    
    How it works:
    1. Write a 64MB temp file to the target drive
    2. Drop the OS file cache (Linux, requires sudo) OR use O_DIRECT (Linux, no sudo)
    3. Read it back sequentially, time it
    4. Calculate MB/s
    
    If cache cannot be dropped (no sudo), we run TWO reads and discard
    the first (warm cache), then time the second with a fresh write.
    This gives a conservative but honest measurement.
    
    Returns MB/s as float.
    """
    test_size = 64 * 1024 * 1024  # 64MB test file
    chunk     = 1  * 1024 * 1024  # read in 1MB chunks

    if path is None:
        path = tempfile.gettempdir()

    test_file = os.path.join(path, "_tierllm_bench.tmp")

    # Platform-specific fallbacks:
    # SATA SSD  ~400-550 MB/s
    # NVMe SSD  ~2000-3500 MB/s
    # HDD       ~80-120 MB/s
    # We default to SATA floor — better to under-promise than over-estimate
    FALLBACK_MBS = 400.0

    cache_dropped = False

    try:
        # Write test file
        with open(test_file, "wb") as f:
            f.write(os.urandom(test_size))

        # Attempt to drop page cache on Linux
        if platform.system() == "Linux":
            try:
                with open("/proc/sys/vm/drop_caches", "w") as f:
                    f.write("1")
                cache_dropped = True
            except PermissionError:
                # No sudo — do a warm read to prime, then re-write and time cold-ish read
                # This won't be perfectly cold but is far better than a pure cache read
                with open(test_file, "rb") as f:
                    while f.read(chunk):
                        pass
                # Re-write so the "timed" read below reflects actual I/O pattern
                with open(test_file, "wb") as f:
                    f.write(os.urandom(test_size))

        elif platform.system() == "Windows":
            # Windows: no easy cache drop without winapi.
            # Run a throwaway read first, then re-write and time.
            with open(test_file, "rb") as f:
                while f.read(chunk):
                    pass
            with open(test_file, "wb") as f:
                f.write(os.urandom(test_size))

        # Timed read
        start = time.perf_counter()
        with open(test_file, "rb") as f:
            while f.read(chunk):
                pass
        elapsed = time.perf_counter() - start

        speed_mbs = round((test_size / (1024 ** 2)) / elapsed, 1)

        if not cache_dropped and platform.system() in ("Linux", "Windows"):
            # Without a true cache drop, result may be inflated by OS cache.
            # Apply a 0.7x correction factor to stay conservative.
            speed_mbs = round(speed_mbs * 0.7, 1)

        return speed_mbs

    except Exception as e:
        print(f"[profiler] SSD benchmark failed: {e}")
        return FALLBACK_MBS

    finally:
        if os.path.exists(test_file):
            os.remove(test_file)


def get_model_size(model_path: str, context_length: int = 4096) -> dict:
    """
    Returns model file size in GB and estimates true runtime memory need.

    Runtime memory = weights + KV cache + overhead
    
    KV cache formula:
      kv_cache_gb = 2 * n_layers * n_heads * head_dim * context_length * bytes_per_element / 1e9
    
    Since we don't parse the full GGUF header here, we use a practical approximation:
      - Q4_K_M (most common): ~0.5 MB per layer per 1K context tokens
      - 32 layers × 4096 ctx = ~65MB  (small, adds up at long context)
    
    We use a lookup table keyed on rough file size to estimate layer/head counts
    without a full GGUF parse. engine.py corrects this once the model is loaded.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    file_size_gb = os.path.getsize(model_path) / (1024 ** 3)

    # Estimate layer count from file size (GGUF Q4_K_M approximations)
    # These are intentionally conservative (overestimate) to avoid OOM
    if file_size_gb < 5:       # ~3B model
        est_layers = 26
    elif file_size_gb < 6:     # ~3.8B
        est_layers = 28
    elif file_size_gb < 9:     # ~7B
        est_layers = 32
    elif file_size_gb < 14:    # ~13B
        est_layers = 40
    elif file_size_gb < 22:    # ~20B
        est_layers = 48
    elif file_size_gb < 25:    # ~34B
        est_layers = 60
    else:                      # ~70B+
        est_layers = 80

    # KV cache: ~0.5 MB per layer per 1K context (Q4/Q8 mixed, 2 heads)
    kv_cache_gb = round((est_layers * 0.5 * (context_length / 1024)) / 1024, 3)

    # Runtime overhead (tokenizer, buffers, scratch space): ~150MB flat
    overhead_gb = 0.15

    runtime_estimate_gb = round(file_size_gb * 1.05 + kv_cache_gb + overhead_gb, 2)

    return {
        "file_size_gb":    round(file_size_gb, 2),
        "runtime_need_gb": runtime_estimate_gb,
        "kv_cache_gb":     kv_cache_gb,
        "est_layers":      est_layers,
        "context_length":  context_length,
    }


def run_profile(model_path: str = None, ssd_path: str = None, context_length: int = 4096) -> dict:
    """
    Master profiler — runs all detection and returns a single hardware profile dict.
    Called once at startup before the allocator makes any decisions.
    """
    print("[profiler] Scanning hardware...")

    ram   = get_ram_info()
    vram  = get_vram_info()

    print(f"[profiler] RAM   → {ram['available_gb']}GB available / {ram['total_gb']}GB total")
    print(f"[profiler] VRAM  → {vram['available_gb']}GB available ({vram['name']})")

    print("[profiler] Benchmarking SSD speed...")
    ssd_speed = get_ssd_speed(ssd_path)
    print(f"[profiler] SSD   → {ssd_speed} MB/s sequential read")

    model_info = None
    if model_path:
        model_info = get_model_size(model_path, context_length=context_length)
        print(f"[profiler] Model → {model_info['file_size_gb']}GB on disk")
        print(f"[profiler]         ~{model_info['runtime_need_gb']}GB runtime need")
        print(f"[profiler]         KV cache ~{model_info['kv_cache_gb']}GB at {context_length} ctx")
        print(f"[profiler]         Est. {model_info['est_layers']} layers")

    profile = {
        "ram":        ram,
        "vram":       vram,
        "ssd_mbs":    ssd_speed,
        "model":      model_info,
    }

    print("[profiler] Done.\n")
    return profile


if __name__ == "__main__":
    # Quick standalone test
    from config import MODEL_PATH
    profile = run_profile(model_path=MODEL_PATH)
    import json
    print(json.dumps(profile, indent=2))
