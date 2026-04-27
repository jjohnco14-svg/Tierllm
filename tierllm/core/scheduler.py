"""
scheduler.py — Coordinates GPU / CPU / SSD in parallel

The scheduler is the traffic controller.
It knows:
- Which layers are assigned to VRAM
- Which layers are assigned to RAM  
- Which layers are on SSD (need prefetching)
- What layer the compute thread is on right now

Every time compute advances by one layer,
the scheduler tells the prefetcher: "load layer N+2 now."

This keeps all three tiers busy simultaneously:
  GPU   → computing layer N
  CPU   → ready with layer N+1 (already in RAM)
  SSD   → being read for layer N+2 (prefetch thread)
"""

import threading
from typing import List, Optional
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)

from config import PREFETCH_AHEAD


class LayerSchedule:
    """
    Holds the assignment of every layer to a memory tier.
    Built once by the allocator, read by the scheduler at runtime.
    """

    def __init__(self, total_layers: int, plan: dict):
        """
        total_layers: actual layer count from the model (parsed from GGUF)
        plan: allocation plan from allocator.calculate_tiers()
        """
        self.total_layers = total_layers
        self.assignments  = {}   # layer_id → "vram" | "ram" | "ssd"
        self._build(plan)

    def _build(self, plan: dict):
        """
        Assigns each layer to a tier.
        
        Strategy:
        - VRAM gets the FIRST layers (they are always hot — attention, early FFN)
        - RAM  gets the NEXT layers
        - SSD  gets the REMAINING layers (cold, prefetched ahead of time)
        
        Why first layers in VRAM?
        In transformer inference, layers are executed sequentially.
        The first layers run most frequently in multi-turn conversations
        because every new token reruns the full forward pass.
        Keeping them in the fastest memory reduces latency.
        """
        vram_layers = int(self.total_layers * (plan["vram_gb"] / max(plan["vram_gb"] + plan["ram_gb"] + plan["ssd_gb"], 0.001)))
        ram_layers  = int(self.total_layers * (plan["ram_pct"] / 100))
        # Rest go to SSD
        ssd_layers  = self.total_layers - vram_layers - ram_layers

        cursor = 0
        for i in range(vram_layers):
            self.assignments[cursor] = "vram"
            cursor += 1
        for i in range(ram_layers):
            self.assignments[cursor] = "ram"
            cursor += 1
        for i in range(ssd_layers):
            self.assignments[cursor] = "ssd"
            cursor += 1

    def tier_for(self, layer_id: int) -> str:
        return self.assignments.get(layer_id, "ssd")

    def ssd_layers(self) -> List[int]:
        return [lid for lid, tier in self.assignments.items() if tier == "ssd"]

    def summary(self) -> str:
        vram = sum(1 for t in self.assignments.values() if t == "vram")
        ram  = sum(1 for t in self.assignments.values() if t == "ram")
        ssd  = sum(1 for t in self.assignments.values() if t == "ssd")
        return f"VRAM={vram} layers | RAM={ram} layers | SSD={ssd} layers"


class Scheduler:
    """
    Drives the prefetch thread forward as compute progresses.

    Every time the inference engine finishes a layer, it calls
    scheduler.advance(layer_id). The scheduler responds by:
    1. Telling the prefetcher to load layer_id + PREFETCH_AHEAD
    2. Optionally evicting layers behind us to free RAM
    """

    def __init__(self, schedule: LayerSchedule, prefetcher):
        self.schedule   = schedule
        self.prefetcher = prefetcher
        self._current   = 0
        self._lock      = threading.Lock()

        # Stats
        self._advances  = 0
        self._prefetch_requests = 0

    def prime(self):
        """
        Called once before inference starts.
        Pre-queues the first N layers so the SSD is already reading
        before compute even begins. No cold start stall.
        """
        for i in range(min(PREFETCH_AHEAD + 1, self.schedule.total_layers)):
            if self.schedule.tier_for(i) == "ssd":
                self.prefetcher.request(i)
                self._prefetch_requests += 1

    def advance(self, layer_id: int):
        """
        Called by the inference engine after each layer completes.
        
        Schedules prefetch for layer_id + PREFETCH_AHEAD.
        Evicts layer_id - 1 from prefetch cache (no longer needed).
        """
        with self._lock:
            self._current  = layer_id
            self._advances += 1

            # Queue the layer that's PREFETCH_AHEAD steps away
            target = layer_id + PREFETCH_AHEAD
            if target < self.schedule.total_layers:
                if self.schedule.tier_for(target) == "ssd":
                    self.prefetcher.request(target)
                    self._prefetch_requests += 1

            # Evict the layer 2 steps behind — we're done with it
            evict_id = layer_id - 2
            if evict_id >= 0:
                self.prefetcher.cache.evict(evict_id)

    def get_layer(self, layer_id: int) -> Optional[bytes]:
        """
        Unified layer fetch.
        Checks tier assignment and routes accordingly:
        - VRAM/RAM: already loaded by llama.cpp, return None (no action needed)
        - SSD: pull from prefetch cache (fast) or load directly (fallback)
        """
        tier = self.schedule.tier_for(layer_id)

        if tier in ("vram", "ram"):
            return None  # llama.cpp handles these natively via mmap/GPU offload

        # SSD tier — use prefetch cache
        return self.prefetcher.get(layer_id)

    def stats(self) -> dict:
        return {
            "current_layer":      self._current,
            "total_layers":       self.schedule.total_layers,
            "advances":           self._advances,
            "prefetch_requests":  self._prefetch_requests,
            "prefetch_stats":     self.prefetcher.stats(),
            "layer_schedule":     self.schedule.summary(),
        }


if __name__ == "__main__":
    # Demo scheduler with mock plan
    from prefetcher import Prefetcher
    import time, os

    mock_plan = {
        "vram_gb": 0.0, "ram_gb": 4.0, "ssd_gb": 4.0,
        "ram_pct": 50.0, "ssd_pct": 50.0,
    }

    def fake_loader(layer_id):
        time.sleep(0.05)
        return os.urandom(1024 * 1024)  # 1MB fake layer

    prefetcher = Prefetcher(load_fn=fake_loader)
    prefetcher.start()

    schedule  = LayerSchedule(total_layers=16, plan=mock_plan)
    scheduler = Scheduler(schedule=schedule, prefetcher=prefetcher)

    print(f"Layer schedule: {schedule.summary()}\n")
    scheduler.prime()

    for layer in range(16):
        time.sleep(0.06)  # simulate compute
        data = scheduler.get_layer(layer)
        scheduler.advance(layer)
        tier = schedule.tier_for(layer)
        size = f"{len(data)//1024}KB" if data else "native"
        print(f"  Layer {layer:2d} [{tier:4s}] → {size}")

    prefetcher.stop()
    print(f"\nScheduler stats: {scheduler.stats()}")
