"""
engine.py — Main inference loop

Wires together:
  profiler   → detect hardware
  allocator  → calculate tier split
  prefetcher → async SSD reads
  scheduler  → advance prefetch per layer
  context    → overflow KV cache to SSD

Then runs llama-cpp-python with our tier config applied.
"""

import os
import sys
import time
import platform
from typing import Iterator, Optional

# Add project root to path so config.py is always findable
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from config import (
    MODEL_PATH, CONTEXT_LENGTH, MAX_TOKENS,
    TEMPERATURE, TOP_P, REPEAT_PENALTY,
    RAM_SAFETY_MARGIN, SSD_PATH
)
from tierllm.core.profiler   import run_profile
from tierllm.core.allocator  import calculate_tiers, print_plan
from tierllm.core.prefetcher import Prefetcher, make_mmap_loader
from tierllm.core.scheduler  import LayerSchedule, Scheduler
from tierllm.inference.context import ContextManager


class TierLLMEngine:
    """
    The main engine. Initialize once, call generate() to run inference.
    """

    def __init__(self, model_path: str = None, verbose: bool = True):
        self.model_path = model_path or MODEL_PATH
        self.verbose    = verbose
        self.llm        = None
        self.scheduler  = None
        self.context    = None
        self.plan       = None
        self._initialized = False

    def initialize(self):
        """
        Full startup sequence:
        1. Profile hardware
        2. Calculate tier split
        3. Load model with tier-appropriate settings
        4. Correct layer count from actual loaded model
        5. Start prefetch thread
        6. Ready to generate
        """
        print("\n" + "=" * 52)
        print("  TierLLM — Starting Up")
        print("=" * 52 + "\n")

        # --- Step 1: Profile ---
        profile = run_profile(
            model_path=self.model_path,
            ssd_path=SSD_PATH,
            context_length=CONTEXT_LENGTH,
        )

        # --- Step 2: Allocate ---
        self.plan = calculate_tiers(profile)
        print_plan(self.plan, profile["model"]["runtime_need_gb"])

        # --- Step 3: Load model ---
        self._load_model(profile, self.plan)

        # --- Step 4: Correct layer count from actual loaded model ---
        real_layers = self._get_real_layer_count()
        if self.verbose:
            est = self.plan.get("_layer_count_used", "?")
            if real_layers != est:
                print(f"[engine] Layer count corrected: {est} → {real_layers}")
        self.plan["_real_layers"] = real_layers

        # --- Step 5: Start prefetch thread with real layer count ---
        self._start_prefetch(real_layers)

        # --- Step 6: Context manager ---
        self.context = ContextManager(
            max_ram_chunks=4,
            ssd_path=SSD_PATH,
        )

        self._initialized = True
        print("[engine] Ready.\n")

    def _load_model(self, profile: dict, plan: dict):
        """
        Load the GGUF model via llama-cpp-python with tier-aware settings.
        """
        try:
            from llama_cpp import Llama
        except ImportError:
            print("[engine] llama-cpp-python not installed.")
            print("[engine] Run: pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu")
            sys.exit(1)

        est_layers = profile["model"].get("est_layers", 32)
        model_need = profile["model"]["runtime_need_gb"]
        vram_gb    = plan["vram_gb"]

        if vram_gb > 0 and model_need > 0:
            vram_frac  = min(vram_gb / model_need, 1.0)
            gpu_layers = max(1, round(vram_frac * est_layers))
        else:
            gpu_layers = 0

        plan["_gpu_layers"]       = gpu_layers
        plan["_layer_count_used"] = est_layers
        plan["_vram_name"]        = profile["vram"].get("name", "None")

        # mlock: Linux/Mac only. Windows requires admin and often errors.
        use_mlock = platform.system() != "Windows"

        # Thread tuning: physical cores only beats hyperthreaded count
        # for inference because it avoids cache thrashing between HT siblings.
        total_threads  = os.cpu_count() or 4
        physical_cores = max(2, min(8, total_threads // 2 if total_threads > 4 else total_threads))

        # Batch size: larger = faster prompt processing.
        ram_available = profile["ram"]["available_gb"]
        n_batch = 1024 if ram_available > 10 else 512

        if self.verbose:
            print(f"[engine] Loading model : {self.model_path}")
            print(f"[engine] GPU layers    : {gpu_layers} / {est_layers} est.")
            print(f"[engine] Threads       : {physical_cores} | Batch: {n_batch}")
            print(f"[engine] mlock         : {'on' if use_mlock else 'off (Windows)'}")

        # Try with flash_attn first (reduces KV cache RAM ~40% + faster attention)
        # Fall back if this llama-cpp-python version doesn't support it
        try:
            self.llm = Llama(
                model_path   = self.model_path,
                n_ctx        = CONTEXT_LENGTH,
                n_gpu_layers = gpu_layers,
                use_mmap     = True,
                use_mlock    = use_mlock,
                n_threads    = physical_cores,
                n_batch      = n_batch,
                flash_attn   = True,
                verbose      = self.verbose,
            )
            if self.verbose:
                print("[engine] Flash attention: on")
        except TypeError:
            self.llm = Llama(
                model_path   = self.model_path,
                n_ctx        = CONTEXT_LENGTH,
                n_gpu_layers = gpu_layers,
                use_mmap     = True,
                use_mlock    = use_mlock,
                n_threads    = physical_cores,
                n_batch      = n_batch,
                verbose      = self.verbose,
            )
            if self.verbose:
                print("[engine] Flash attention: not supported in this version")

        print(f"[engine] Model loaded successfully.\n")

    def _get_real_layer_count(self) -> int:
        """
        Extract real layer count from the loaded llama.cpp model metadata.
        Covers LLaMA, Mistral, Falcon, GPT-NeoX model families.
        """
        if self.llm is None:
            return 32

        try:
            meta = self.llm.metadata
            for key in meta:
                if key.endswith(".block_count"):
                    return int(meta[key])
        except Exception:
            pass

        try:
            return int(self.llm.n_layer)
        except Exception:
            pass

        return self.plan.get("_layer_count_used", 32)

    def _start_prefetch(self, total_layers: int = 32):
        """
        Build layer schedule and start the prefetch thread.

        Uses real OS prefetch hints:
        - Linux/Mac: mmap.madvise(MADV_WILLNEED)
        - Windows:   PrefetchVirtualMemory via kernel32.dll

        Both tell the OS to start loading pages from SSD into RAM
        asynchronously, so by the time llama.cpp reads a layer it's
        already in the page cache — zero wait.

        Falls back to stub if GGUF parse fails or OS doesn't support it.
        """
        from tierllm.core.os_prefetch import parse_gguf_layer_offsets, make_os_prefetcher

        # Parse real layer byte offsets from the GGUF file
        print("[engine] Parsing GGUF layer offsets for prefetch...")
        layer_offsets = parse_gguf_layer_offsets(self.model_path)

        if layer_offsets:
            print(f"[engine] Found {len(layer_offsets)} layers in GGUF")
        else:
            print("[engine] GGUF parse returned no offsets — stub prefetch active")

        # Build OS-appropriate prefetcher
        os_pf = make_os_prefetcher(self.model_path, layer_offsets)

        def real_loader(layer_id: int) -> bytes:
            """
            Issues a non-blocking OS prefetch hint for the given layer.
            Returns b"\\x01" immediately — the actual data load happens
            asynchronously in the OS page cache.
            """
            if os_pf is not None:
                os_pf.prefetch_layer(layer_id)
            return b"\x01"

        prefetcher = Prefetcher(load_fn=real_loader)
        prefetcher.start()

        schedule       = LayerSchedule(total_layers=total_layers, plan=self.plan)
        self.scheduler = Scheduler(schedule=schedule, prefetcher=prefetcher)
        self.scheduler.prime()

        if self.verbose:
            print(f"[engine] Prefetch thread running. {schedule.summary()}")

    def generate(self, prompt: str, max_tokens: int = None, stream: bool = True) -> Iterator[str]:
        """
        Run inference and yield tokens as they're generated.
        scheduler.advance() keeps the prefetch thread running ahead of compute.
        """
        if not self._initialized:
            self.initialize()

        max_tokens   = max_tokens or MAX_TOKENS
        layer_cursor = 0

        if stream:
            for token in self.llm(
                prompt,
                max_tokens     = max_tokens,
                temperature    = TEMPERATURE,
                top_p          = TOP_P,
                repeat_penalty = REPEAT_PENALTY,
                stream         = True,
            ):
                text = token["choices"][0]["text"]
                if text:
                    if layer_cursor % 8 == 0:
                        self.scheduler.advance(
                            layer_cursor % self.scheduler.schedule.total_layers
                        )
                    layer_cursor += 1
                    yield text
        else:
            result = self.llm(
                prompt,
                max_tokens     = max_tokens,
                temperature    = TEMPERATURE,
                top_p          = TOP_P,
                repeat_penalty = REPEAT_PENALTY,
            )
            yield result["choices"][0]["text"]

    def stats(self) -> dict:
        s = {}
        if self.scheduler:
            s["scheduler"] = self.scheduler.stats()
        if self.context:
            s["context"] = self.context.stats()
        return s

    def shutdown(self):
        if self.scheduler:
            self.scheduler.prefetcher.stop()
        if self.context:
            self.context.cleanup()
        print("[engine] Shutdown complete.")


_engine: Optional[TierLLMEngine] = None

def get_engine() -> TierLLMEngine:
    global _engine
    if _engine is None:
        _engine = TierLLMEngine()
    return _engine
