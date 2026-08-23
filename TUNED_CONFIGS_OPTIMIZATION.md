# Tuned Configs Optimization (2026-08-23)

Benchmarked all tuned configs in this repo against two other sources on a
**single RTX 4090 48GB** (vLLM 0.27.1, Qwen3.8-27B-FP8):

- `online`: 18-tier configs already in use on a production server
- `local`: 18-tier configs tuned earlier for Qwen3-30B-A3B MoE
- `remote` (this repo): 4 full configs + 5 single-tier (M=32 only) configs

## Method

For each `(N, K)` shape × 18 batch sizes (M = 1..4096), each source's
effective config (vLLM's nearest-tier rule: `min(key, abs(key-M))`) was
benchmarked head-to-head using the same random FP8 inputs, 5 warmup +
10 CUDA-event timed iterations (same methodology as
[vllm_benchmark_block_fp8](https://github.com/massif-01/vllm_benchmark_block_fp8)).
The per-tier winner (fastest; ties within 2% resolved in favor of the
existing online config to minimize churn) was merged into a single
18-tier file per shape.

## Results

| Shape | Layers (Qwen3.8-27B) | Winner distribution (online/local/remote, out of 18) | Geo speedup vs this repo |
|---|---|---|---|
| 5120×17408 | `mlp.down_proj` | 16 / 0 / 2 | 1.005x |
| 5120×6144 | `linear_attn.out_proj` | 14 / 0 / 4 | 1.044x |
| 14336×5120 | (fused MLP) | 17 / 0 / 1 | 1.008x |
| 16384×5120 | (fused MLP) | 16 / 0 / 2 | 1.016x |
| 34816×5120 | fused `mlp.gate_proj+up_proj` | 15 / 0 / 3 | 1.008x |
| 4096×4096 | — | 0 / 7 / 11 | n/a (no online) |
| 4096×16384 | — | 0 / 13 / 5 | n/a |
| 16384×4096 | — | 0 / 10 / 8 | n/a |

Key takeaways:

1. **All 5 single-tier (M=32 only) files in this repo were replaced with
   full 18-tier configs.** The previous files fell back to the M=32 config
   for every other batch size, losing 1-16% on most tiers.
2. The merged configs are the per-tier fastest across all sources; no
   decision was based on anything but measured wall time.
3. `N=12288,K=4096` was **not** measured (no counterpart config existed in
   the other sources) and is left unchanged.

## Reproduction

The benchmark script used is included as `compare_tuned.py`. Run it with
the GPU idle:

```bash
python compare_tuned.py \
  --online-dir <dir with your production configs> \
  --remote-dir tuned_configs \
  --local-dir <dir with other tuned configs>
```

It writes per-measurement and per-winner CSVs plus the merged configs.
