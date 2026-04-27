"""
cli.py — TierLLM terminal interface

Usage:
  python cli.py                        # chat mode
  python cli.py --benchmark            # benchmark mode (outputs JSON)
  python cli.py --model path/to/model  # override model path
"""

import os
import sys
import time
import json
import signal
import platform
import argparse

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tierllm.inference.engine import get_engine
from config import BENCHMARK_PROMPT, BENCHMARK_TOKENS

BANNER = r"""
  _____ _           _     _     _     __  __ 
 |_   _(_) ___ _ __| |   | |   | |   |  \/  |
   | | | |/ _ \ '__| |   | |   | |   | |\/| |
   | | | |  __/ |  | |___| |___| |___| |  | |
   |_| |_|\___|_|  |_____|_____|_____|_|  |_|

  Adaptive Parallel Tiered Inference Engine
  GPU → CPU RAM → SSD  |  Run large models on any hardware
"""

HELP = """
Commands:
  /stats    — show memory tier stats
  /clear    — clear conversation history
  /quit     — exit
  /help     — show this message
"""


def format_stats(stats: dict) -> str:
    lines = ["\n  [ TierLLM Stats ]"]
    if "scheduler" in stats:
        s  = stats["scheduler"]
        ps = s.get("prefetch_stats", {})
        lines.append(f"  Layer schedule   : {s.get('layer_schedule', 'N/A')}")
        lines.append(f"  Prefetch hit rate: {ps.get('hit_rate', 0)}%")
        lines.append(f"  SSD throughput   : {ps.get('throughput_mbs', 0)} MB/s")
    if "context" in stats:
        c = stats["context"]
        lines.append(f"  Context tokens   : {c.get('total_tokens', 0)}")
        lines.append(f"  RAM chunks       : {c.get('ram_chunks', 0)}")
        lines.append(f"  SSD chunks       : {c.get('disk_chunks', 0)}")
    return "\n".join(lines) + "\n"


def run_benchmark(engine):
    """
    Timed benchmark — outputs machine-readable JSON for HARDWARE_TESTED.md PRs.
    """
    try:
        import psutil
    except ImportError:
        print("[benchmark] psutil not installed — hardware info will be partial.")
        psutil = None

    print("\n  [ TierLLM Benchmark Mode ]\n")
    print(f"  Prompt : \"{BENCHMARK_PROMPT[:60]}...\"")
    print(f"  Tokens : {BENCHMARK_TOKENS}\n")

    # Warm-up pass
    print("  Warming up (5 tokens)...")
    for _ in engine.generate("Hello", max_tokens=5, stream=False):
        pass

    # Timed run
    print("  Running timed benchmark...\n")
    t0     = time.perf_counter()
    tokens = 0
    for token in engine.generate(BENCHMARK_PROMPT, max_tokens=BENCHMARK_TOKENS, stream=True):
        print(token, end="", flush=True)
        tokens += 1

    elapsed   = time.perf_counter() - t0
    tok_per_s = round(tokens / max(elapsed, 0.001), 2)
    stats     = engine.stats()

    ram_total = 0
    if psutil:
        ram_total = round(psutil.virtual_memory().total / (1024 ** 3), 1)

    result = {
        "tierllm_version": "0.1.0",
        "timestamp":       time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "os":           platform.system() + " " + platform.release(),
            "cpu":          platform.processor() or platform.machine(),
            "ram_total_gb": ram_total,
            "gpu":          engine.plan.get("_vram_name", "None") if engine.plan else "None",
        },
        "model": {
            "file": os.path.basename(engine.model_path),
            "context_length": 4096,
        },
        "allocation": {
            "mode":    engine.plan["mode"]    if engine.plan else "unknown",
            "vram_gb": engine.plan["vram_gb"] if engine.plan else 0,
            "ram_gb":  engine.plan["ram_gb"]  if engine.plan else 0,
            "ssd_gb":  engine.plan["ssd_gb"]  if engine.plan else 0,
        },
        "results": {
            "tokens_generated":   tokens,
            "elapsed_seconds":    round(elapsed, 2),
            "tok_per_second":     tok_per_s,
            "prefetch_hit_rate":  stats.get("scheduler", {})
                                      .get("prefetch_stats", {})
                                      .get("hit_rate", "N/A"),
            "ssd_throughput_mbs": stats.get("scheduler", {})
                                      .get("prefetch_stats", {})
                                      .get("throughput_mbs", "N/A"),
        },
    }

    print(f"\n\n{'=' * 52}")
    print("  BENCHMARK RESULT")
    print(f"{'=' * 52}")
    print(f"  {tok_per_s} tok/s  |  {tokens} tokens  |  {round(elapsed, 2)}s")
    print(f"  Mode: {result['allocation']['mode']}")
    print(f"{'=' * 52}")
    print("\n  Full JSON (paste into HARDWARE_TESTED.md PR):\n")
    print(json.dumps(result, indent=2))

    out = "benchmark_result.json"
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  Saved → {out}\n")


def main():
    parser = argparse.ArgumentParser(
        description="TierLLM — Adaptive Parallel Tiered Inference Engine"
    )
    parser.add_argument("--benchmark", action="store_true",
                        help="Run benchmark instead of chat")
    parser.add_argument("--model", type=str, default=None,
                        help="Override model path from config.py")
    args = parser.parse_args()

    print(BANNER)

    engine = get_engine()
    if args.model:
        engine.model_path = args.model

    def handle_exit(sig, frame):
        print("\n\n[tierllm] Shutting down...")
        engine.shutdown()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_exit)
    engine.initialize()

    if args.benchmark:
        run_benchmark(engine)
        engine.shutdown()
        sys.exit(0)

    print(HELP)

    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd = user_input.lower()
            if cmd == "/quit":
                break
            elif cmd == "/stats":
                print(format_stats(engine.stats()))
            elif cmd == "/clear":
                history.clear()
                print("[tierllm] Conversation cleared.\n")
            elif cmd == "/help":
                print(HELP)
            else:
                print(f"[tierllm] Unknown command: {user_input}\n")
            continue

        history.append(f"User: {user_input}")
        prompt = "\n".join(history) + "\nAssistant:"

        print("Assistant: ", end="", flush=True)
        t0     = time.perf_counter()
        tokens = 0
        reply  = []

        for token in engine.generate(prompt, stream=True):
            print(token, end="", flush=True)
            reply.append(token)
            tokens += 1

        elapsed   = time.perf_counter() - t0
        tok_per_s = round(tokens / max(elapsed, 0.001), 2)
        print(f"\n\n  [{tok_per_s} tok/s | {tokens} tokens | {elapsed:.1f}s]\n")

        history.append(f"Assistant: {''.join(reply)}")

    engine.shutdown()


if __name__ == "__main__":
    main()
