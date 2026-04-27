# Hardware Tested

Community benchmark results. Run `python cli.py --benchmark` to generate your entry.

## How to contribute
1. Run `python cli.py --benchmark`
2. Your results are saved to `benchmark_result.json`
3. Add a row to the table below
4. Open a PR

## Results

| CPU | RAM | GPU | OS | Model | Size | Mode | tok/s |
|-----|-----|-----|----|-------|------|------|-------|
| Intel i5-6200U (Skylake) | 16GB | None | Windows 10 | Llama 3.2 3B Q4_K_M | 2.0GB | ram_only | 7.92 |
| Intel i5-6200U (Skylake) | 16GB | None | Windows 10 | Mistral 7B Q4_K_M | 4.1GB | ram_only | 3.99 |
| Intel i5-6200U (Skylake) | 16GB | None | Windows 10 | Mistral NeMo 12B Q4_K_M | 7.1GB | split | 2.15 |

## Raw JSON

<details>
<summary>Intel i5-6200U — 3B baseline</summary>

```json
{
  "tierllm_version": "0.1.0",
  "timestamp": "2026-04-21T06:36:45Z",
  "hardware": {
    "os": "Windows 10",
    "cpu": "Intel64 Family 6 Model 78 Stepping 3, GenuineIntel",
    "ram_total_gb": 15.9,
    "gpu": "None"
  },
  "model": { "file": "Llama-3.2-3B-Instruct-Q4_K_M.gguf", "context_length": 2048 },
  "allocation": { "mode": "ram_only", "vram_gb": 0.0, "ram_gb": 2.18, "ssd_gb": 0.0 },
  "results": { "tokens_generated": 200, "elapsed_seconds": 25.26, "tok_per_second": 7.92 }
}
```
</details>

<details>
<summary>Intel i5-6200U — 12B split mode</summary>

```json
{
  "tierllm_version": "0.1.0",
  "timestamp": "2026-04-21T11:00:42Z",
  "hardware": {
    "os": "Windows 10",
    "cpu": "Intel64 Family 6 Model 78 Stepping 3, GenuineIntel",
    "ram_total_gb": 15.9,
    "gpu": "None"
  },
  "model": { "file": "Mistral-Nemo-Instruct-2407-Q4_K_M.gguf", "context_length": 2048 },
  "allocation": { "mode": "split", "vram_gb": 0.0, "ram_gb": 5.38, "ssd_gb": 2.14 },
  "results": { "tokens_generated": 200, "elapsed_seconds": 93.08, "tok_per_second": 2.15 }
}
```
</details>
