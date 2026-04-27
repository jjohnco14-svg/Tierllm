"""
prefetcher.py — Async SSD→RAM prefetch thread

=============================================================
  WHAT IS THE PREFETCH THREAD? (Plain English)
=============================================================

Normally, inference works like this:

  1. GPU/CPU needs layer 5 weights
  2. Layer 5 is sitting on SSD (pagefile)
  3. OS has to go fetch it from SSD → RAM  ← YOU WAIT HERE
  4. Now compute can start
  5. Compute finishes
  6. GPU/CPU needs layer 6 weights
  7. Layer 6 is sitting on SSD
  8. OS fetches it → RAM                   ← YOU WAIT AGAIN
  9. Compute starts...

Every single layer causes a STALL while the SSD loads.
At 550 MB/s, loading 500MB of weights = ~1 second of dead time.
Per layer. Across 32 layers. That's where all your speed goes.

---

The prefetch thread fixes this by running IN PARALLEL:

  Thread A (compute):  computing layer N right now
  Thread B (prefetch): already loading layer N+2 into RAM

By the time Thread A finishes layer N and moves to N+1,
Thread B has already loaded N+2. So when you get to N+2,
it's already sitting in RAM. Zero wait.

It's like a factory conveyor belt:
- Station 1 is assembling part N
- Station 2 is already prepping part N+1
- The warehouse is already shipping part N+2

Nothing sits idle. The SSD is always being read at full speed.

---

WHY N+2 AND NOT N+1?

We prefetch 2 layers ahead (N+2) not 1 (N+1) because:

- Prefetching N+1 is cutting it too close.
  If compute finishes faster than expected, you still stall.

- N+2 gives a buffer. Even if compute is fast,
  N+1 is already loaded AND N+2 is being loaded.

- More than 2 ahead wastes RAM holding layers you won't need yet.

The sweet spot is 2. (Configurable in config.py as PREFETCH_AHEAD)

---

HOW IT WORKS IN CODE:

1. A queue holds "layer IDs to prefetch"
2. The scheduler feeds layer IDs into the queue as compute progresses
3. The prefetch thread pulls from the queue, loads weights into a dict
4. When the compute thread needs a layer, it checks the prefetch cache first
5. Cache hit = instant. Cache miss = fall back to normal load (rare).

=============================================================
"""

import os
import time
import threading
import queue
from typing import Dict, Optional, Callable

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)

from config import PREFETCH_AHEAD, PREFETCH_WORKERS


class PrefetchCache:
    """
    Thread-safe in-memory cache of prefetched layer weights.
    
    The prefetch thread writes here.
    The compute thread reads from here.
    Uses a lock so both threads never corrupt the data.
    """

    def __init__(self):
        self._cache: Dict[int, bytes] = {}
        self._lock  = threading.Lock()
        self._hits  = 0
        self._misses = 0

    def put(self, layer_id: int, data: bytes):
        """Store prefetched layer weights."""
        with self._lock:
            self._cache[layer_id] = data

    def get(self, layer_id: int) -> Optional[bytes]:
        """
        Retrieve layer weights if prefetched.
        Returns None if not yet prefetched (cache miss).
        """
        with self._lock:
            data = self._cache.pop(layer_id, None)  # pop = remove after use, frees RAM
            if data is not None:
                self._hits += 1
            else:
                self._misses += 1
            return data

    def evict(self, layer_id: int):
        """Manually remove a layer from cache to free RAM."""
        with self._lock:
            self._cache.pop(layer_id, None)

    def stats(self) -> dict:
        return {
            "hits":       self._hits,
            "misses":     self._misses,
            "hit_rate":   round(self._hits / max(1, self._hits + self._misses) * 100, 1),
            "cached_now": len(self._cache),
        }


class Prefetcher:
    """
    The prefetch thread manager.
    
    Usage:
        prefetcher = Prefetcher(load_fn=my_layer_loader)
        prefetcher.start()
        
        # Tell it to prefetch layer 7 (while you're computing layer 5)
        prefetcher.request(7)
        
        # When you need layer 7:
        data = prefetcher.get(7)   # instant if prefetch completed
    """

    def __init__(self, load_fn: Callable[[int], bytes]):
        """
        load_fn: a function that takes a layer_id (int)
                 and returns the layer weights as bytes.
                 This is what actually reads from the SSD/mmap.
        """
        self.load_fn     = load_fn
        self.cache       = PrefetchCache()
        self._queue      = queue.Queue()
        self._threads    = []
        self._running    = False
        self._bytes_read = 0
        self._start_time = None

    def start(self):
        """Spin up prefetch worker threads."""
        self._running    = True
        self._start_time = time.perf_counter()

        for i in range(PREFETCH_WORKERS):
            t = threading.Thread(
                target=self._worker,
                name=f"prefetch-{i}",
                daemon=True   # daemon = dies when main program exits, no cleanup needed
            )
            t.start()
            self._threads.append(t)

    def stop(self):
        """Gracefully shut down prefetch threads."""
        self._running = False
        # Send poison pills to unblock waiting threads
        for _ in self._threads:
            self._queue.put(None)
        for t in self._threads:
            t.join(timeout=2.0)

    def request(self, layer_id: int):
        """
        Queue a layer for prefetching.
        Called by the scheduler with layer_id = current_layer + PREFETCH_AHEAD.
        Non-blocking — returns immediately.
        """
        self._queue.put(layer_id)

    def get(self, layer_id: int, timeout: float = 5.0) -> Optional[bytes]:
        """
        Get a layer's weights.
        
        1. Check prefetch cache first (instant if already loaded)
        2. If not yet loaded, wait up to `timeout` seconds for it
        3. If still not loaded, fall back to loading directly (blocking)
        
        In practice, cache hits should be near 100% if the compute thread
        doesn't outrun the prefetch thread.
        """
        # Fast path — already in cache
        data = self.cache.get(layer_id)
        if data is not None:
            return data

        # Slow path — not yet prefetched, poll briefly
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            time.sleep(0.005)  # 5ms polling interval
            data = self.cache.get(layer_id)
            if data is not None:
                return data

        # Fallback — load directly (should be rare)
        print(f"[prefetcher] Cache miss on layer {layer_id}, loading directly")
        return self.load_fn(layer_id)

    def _worker(self):
        """
        The actual prefetch thread loop.
        
        Runs forever until stop() is called.
        Pulls layer IDs from the queue and loads them into cache.
        
        This is what runs in the background while your GPU/CPU is computing.
        """
        while self._running:
            try:
                layer_id = self._queue.get(timeout=1.0)

                if layer_id is None:
                    break  # poison pill — time to stop

                # Load the layer weights from SSD/mmap
                t0   = time.perf_counter()
                data = self.load_fn(layer_id)
                dt   = time.perf_counter() - t0

                if data:
                    self.cache.put(layer_id, data)
                    self._bytes_read += len(data)

            except queue.Empty:
                continue  # no work right now, loop back and wait
            except Exception as e:
                print(f"[prefetcher] Error loading layer {layer_id}: {e}")

    def throughput_mbs(self) -> float:
        """Returns SSD read throughput since start, in MB/s."""
        elapsed = time.perf_counter() - (self._start_time or time.perf_counter())
        if elapsed < 0.001:
            return 0.0
        return round((self._bytes_read / (1024 ** 2)) / elapsed, 1)

    def stats(self) -> dict:
        s = self.cache.stats()
        s["throughput_mbs"] = self.throughput_mbs()
        return s


def make_mmap_loader(model_path: str, layer_offsets: list) -> Callable:
    """
    Returns a load_fn that reads layer weights from a memory-mapped GGUF file.
    
    mmap = memory-mapped file. The OS maps the file into virtual address space.
    Reads look like RAM reads but data comes from SSD on demand.
    This is how llama.cpp reads models — we hook into the same mechanism
    but with our prefetch layer on top.
    
    layer_offsets: list of (byte_offset, byte_length) tuples for each layer.
    These come from parsing the GGUF header in engine.py.
    """
    import mmap

    f  = open(model_path, "rb")
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def load_layer(layer_id: int) -> bytes:
        if layer_id >= len(layer_offsets):
            return b""
        offset, length = layer_offsets[layer_id]
        mm.seek(offset)
        return mm.read(length)

    return load_layer


if __name__ == "__main__":
    # Demo: simulate prefetch with fake layer data
    print("=== Prefetcher Demo ===\n")

    FAKE_LAYERS = {i: os.urandom(50 * 1024 * 1024) for i in range(10)}  # 10 x 50MB fake layers

    def fake_loader(layer_id: int) -> bytes:
        time.sleep(0.1)  # simulate 100ms SSD read
        return FAKE_LAYERS.get(layer_id, b"")

    prefetcher = Prefetcher(load_fn=fake_loader)
    prefetcher.start()

    print("Simulating inference with prefetch...\n")
    for current_layer in range(8):
        # Request N+2 ahead
        prefetcher.request(current_layer + PREFETCH_AHEAD)

        # Simulate compute time
        compute_start = time.perf_counter()
        time.sleep(0.08)  # 80ms compute

        # Fetch current layer (should be in cache)
        fetch_start = time.perf_counter()
        data = prefetcher.get(current_layer)
        fetch_time = (time.perf_counter() - fetch_start) * 1000

        print(f"  Layer {current_layer:2d} | compute=80ms | fetch={fetch_time:.1f}ms | data={len(data)//1024//1024}MB")

    prefetcher.stop()
    print(f"\nStats: {prefetcher.stats()}")
