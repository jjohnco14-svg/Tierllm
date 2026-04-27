# TierLLM Configuration
# Edit these values before running

# --- Model ---
MODEL_PATH = "./models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"  # change to your model
CONTEXT_LENGTH = 2048        # 2048 saves ~50% KV cache RAM vs 4096
                             # increase to 4096 only if you have 12GB+ RAM free

# --- Memory ---
RAM_OVERRIDE_GB  = None      # set to override auto-detected RAM
VRAM_OVERRIDE_GB = None      # set to override auto-detected VRAM
SSD_PATH         = None      # path for context overflow files (None = auto)

# --- Safety margin ---
# How much of available RAM TierLLM is allowed to use for the model.
# 0.75 = maximum model in RAM (may cause system lag with browser open)
# 0.60 = stable with Chrome open
RAM_SAFETY_MARGIN = 0.75

# --- Prefetch ---
PREFETCH_AHEAD   = 2         # prefetch N+2 layers while N is computing
PREFETCH_WORKERS = 2         # parallel prefetch threads

# --- Inference ---
MAX_TOKENS     = 512
TEMPERATURE    = 0.7
TOP_P          = 0.9
REPEAT_PENALTY = 1.1

# --- Benchmark ---
BENCHMARK_MODE   = False
BENCHMARK_PROMPT = "Explain the difference between RAM and SSD storage in detail."
BENCHMARK_TOKENS = 200
