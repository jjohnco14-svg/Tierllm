"""
allocator.py — Decides what % of the model goes where

Logic:
1. Look at ACTIVE available RAM (from profiler)
2. Look at how much RAM the model actually needs to run
3. Apply safety margin so real RAM never gets fully used (avoids thrashing)
4. Calculate split: what % goes in real RAM, what % goes in pagefile/SSD
5. If GPU present, hottest layers go to VRAM first

The goal: always leave breathing room in real RAM.
The model's cold layers sit in pagefile. The prefetcher pulls them forward.
"""

import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)

from config import RAM_SAFETY_MARGIN


def calculate_tiers(profile: dict) -> dict:
    """
    Takes the hardware profile from profiler.py and returns a tier allocation plan.

    Returns:
    {
        "mode":         str,   # "vram_only" | "ram_only" | "split" | "tiered"
        "vram_gb":      float, # how much VRAM to use
        "ram_gb":       float, # how much real RAM to use for model weights
        "ssd_gb":       float, # how much spills to pagefile/SSD
        "ram_pct":      float, # % of model in real RAM
        "ssd_pct":      float, # % of model in SSD
        "ram_layers":   int,   # estimated layers in RAM
        "ssd_layers":   int,   # estimated layers in SSD
        "breathing_room_gb": float,  # RAM we deliberately leave free
        "ssd_mbs":      float, # SSD speed for scheduler reference
    }
    """

    ram_available  = profile["ram"]["available_gb"]
    vram_available = profile["vram"]["available_gb"]
    ssd_mbs        = profile["ssd_mbs"]
    model_need_gb  = profile["model"]["runtime_need_gb"]

    # --- Step 1: Apply safety margin to real RAM ---
    # Never fill RAM past RAM_SAFETY_MARGIN (default 75%)
    # This breathing room prevents the OS from thrashing other processes
    # and keeps the prefetch buffer itself from fighting for RAM
    usable_ram_gb    = round(ram_available * RAM_SAFETY_MARGIN, 2)
    breathing_room   = round(ram_available - usable_ram_gb, 2)

    # --- Step 2: VRAM gets hottest layers first ---
    # VRAM is fastest, so we max it out before touching RAM
    vram_use_gb = min(vram_available * 0.90, model_need_gb)  # leave 10% VRAM headroom
    remaining_after_vram = max(0.0, model_need_gb - vram_use_gb)

    # --- Step 3: Decide mode based on what's left after VRAM ---
    if remaining_after_vram == 0:
        # Entire model fits in VRAM
        mode    = "vram_only"
        ram_use = 0.0
        ssd_use = 0.0

    elif remaining_after_vram <= usable_ram_gb:
        # After VRAM, rest fits in real RAM with room to spare
        mode    = "ram_only"
        ram_use = remaining_after_vram
        ssd_use = 0.0

    elif remaining_after_vram <= usable_ram_gb * 2:
        # Partial fit — roughly half in RAM, half in SSD
        # Use all of usable RAM, overflow goes to SSD
        mode    = "split"
        ram_use = usable_ram_gb
        ssd_use = round(remaining_after_vram - usable_ram_gb, 2)

    else:
        # Large model — dynamic % based on size ratio
        # Real RAM gets its max safe amount, everything else goes to SSD
        mode    = "tiered"
        ram_use = usable_ram_gb
        ssd_use = round(remaining_after_vram - usable_ram_gb, 2)

    # --- Step 4: Calculate percentages for layer assignment ---
    total_non_vram = remaining_after_vram if remaining_after_vram > 0 else 1.0
    ram_pct = round((ram_use / model_need_gb) * 100, 1) if model_need_gb > 0 else 100.0
    ssd_pct = round((ssd_use / model_need_gb) * 100, 1) if model_need_gb > 0 else 0.0

    # --- Step 5: Estimate layer counts from profiler data ---
    # Use the layer estimate from profiler (based on file size lookup table).
    # engine.py will correct this to the real count once the model is loaded.
    estimated_total_layers = profile["model"].get("est_layers", 32)
    ram_layers = round((ram_pct / 100) * estimated_total_layers)
    ssd_layers = estimated_total_layers - ram_layers

    plan = {
        "mode":              mode,
        "vram_gb":           round(vram_use_gb, 2),
        "ram_gb":            round(ram_use, 2),
        "ssd_gb":            round(ssd_use, 2),
        "ram_pct":           ram_pct,
        "ssd_pct":           ssd_pct,
        "ram_layers":        ram_layers,
        "ssd_layers":        ssd_layers,
        "breathing_room_gb": breathing_room,
        "ssd_mbs":           ssd_mbs,
    }

    return plan


def print_plan(plan: dict, model_need_gb: float):
    """Pretty-prints the allocation plan for the user."""

    mode_labels = {
        "vram_only": "GPU only (entire model fits in VRAM)",
        "ram_only":  "CPU RAM only (model fits in RAM)",
        "split":     "RAM + SSD split (~50/50)",
        "tiered":    "Full tiered (VRAM + RAM + SSD)",
    }

    print("=" * 52)
    print("  TierLLM — Memory Allocation Plan")
    print("=" * 52)
    print(f"  Mode          : {mode_labels.get(plan['mode'], plan['mode'])}")
    print(f"  Model need    : {model_need_gb} GB")
    print(f"  VRAM used     : {plan['vram_gb']} GB")
    print(f"  Real RAM used : {plan['ram_gb']} GB  ({plan['ram_pct']}%)")
    print(f"  SSD/pagefile  : {plan['ssd_gb']} GB  ({plan['ssd_pct']}%)")
    print(f"  Breathing room: {plan['breathing_room_gb']} GB (reserved, never touched)")
    print(f"  Est. layers   : {plan['ram_layers']} in RAM, {plan['ssd_layers']} on SSD")
    print(f"  SSD speed     : {plan['ssd_mbs']} MB/s")
    print("=" * 52)
    print()


if __name__ == "__main__":
    # Quick test with mock profile
    mock_profile = {
        "ram":   {"available_gb": 10.0, "total_gb": 16.0},
        "vram":  {"available_gb": 0.0,  "total_gb": 0.0},
        "ssd_mbs": 550.0,
        "model": {"file_size_gb": 7.2, "runtime_need_gb": 8.3},
    }
    plan = calculate_tiers(mock_profile)
    print_plan(plan, mock_profile["model"]["runtime_need_gb"])
