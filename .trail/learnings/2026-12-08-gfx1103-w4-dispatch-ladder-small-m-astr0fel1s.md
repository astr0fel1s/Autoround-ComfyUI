---
title: "gfx1103 W4 dispatch ladder, small-M Split-K, and LoRA epilogue BLOCK_R"
author: Astr0fel1s
date: 2026-12-08
branch: main
id: l-6ef4ea77
scope: repo
status: active
src: agent
touches:
  - backends/fused_ops.py
  - loader.py
  - tests/test_autoround.py
  - tests/test_fused_ops.py
  - benchmarks/bench_kernels.py
  - backends/w4a16_triton.py
  - backends/w8a8_hip.py
---

Benchmarked on AMD Radeon 780M (gfx1103, RDNA 3 iGPU, 12 CUs, wave32, 2 MB L2, LPDDR5) using `/home/ruben/.local/share/ComfyUI/.comfy/bin/python` with:
`HSA_ENABLE_SDMA=0 HSA_USE_SVM=0 TORCH_BLAS_PREFER_HIPBLASLT=0 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 HIP_FORCE_DEV_KERN_LAZY_COMPILE=1`.

## Decided
- **Lower `W4 -> W8` and `W4A8` thresholds to `M >= 512`** (including the 3-way fused QKV path in `backends/fused_ops.py`), keeping `M <= 256` on exact `W4A16` and the `Deq+BF16` excluded fallback at `M >= 1024`.
  - End-to-end 4-path sweep (including `quantize_row_int8`, `_dequant_w4_to_w8_nk`, and `_w8a8_fused_gemm_kernel`):
    - `M=512`: `W4->W8` wins every shape (`3072×3072` `1.832 -> 1.469 ms` 1.25×, `2048×8192` `3.456 -> 2.756 ms` 1.25×, `8192×2048` `4.043 -> 2.801 ms` 1.44×).
    - `M=768`: `3072×3072` `3.274 -> 1.945 ms` 1.68×, `2048×8192` `4.871 -> 3.500 ms` 1.39×, `8192×2048` `5.142 -> 3.173 ms` 1.62×.
    - `M=1024`: `W4A8 -> W4->W8` `3072×3072` `3.571 -> 2.411 ms` 1.48×, `2048×8192` `6.288 -> 4.327 ms` 1.45×, `8192×2048` `6.665 -> 4.419 ms` 1.51×.
  - `W4A8` remains the outlier fallback when activation outliers exceed the `W4->W8` threshold.
- **Eliminate 8× redundant packed W4 loads + add `EVEN_K`/`EVEN_N` and `waves_per_eu` in [0, 2]**:
  - `benchmarks/bench_kernels.py` speedups on 780M:
    - Small-M W8: `1×3072×3072` `0.278 -> 0.169 ms` (1.64×), `4×3072×3072` `0.315 -> 0.226 ms` (1.39×), `16×3072×3072` `0.277 -> 0.232 ms` (1.19×).
    - Warmed small-M W4 (`M=16, 3072×3072`): `0.426 -> 0.148–0.194 ms` (>2×).
    - `Anima SpatialC 2048×2048×8192`: W4 `8.109 -> 7.467 ms` (9.20 TFLOPS), W8 `7.230 -> 6.551 ms` (10.49 TFLOPS).
    - `Anima MLP Down 4096×8192×2048`: W4 `20.429 -> 17.610 ms` (1.16×), W8 `21.137 -> 15.856 ms` (1.33×).
    - `MOSS FFN Down 4096×8192×3072`: W4 `30.379 -> 23.277 ms` (1.31×), W8 `29.277 -> 23.142 ms` (1.27×); fused `forward_situ` W8 `28.884 -> 23.704 ms` (1.22×), W4 `29.936 -> 24.874 ms` (1.20×).
    - `Large MLP Down 4096×12288×3072`: W4 `53.593 -> 37.358 ms` (1.43×, 8.28 TFLOPS), W8 `52.343 -> 34.725 ms` (1.51×, 8.91 TFLOPS).
    - End-to-end Anima W8A8 1344×1776 2-pass hires (8+4 steps): `61.56s` (`2.62 s/it` base, `7.15 s/it` hires).
- **Gate small-M (`2 <= M <= 16`) Split-K WMMA (`_w4a16_splitk_gemm_kernel`, `BLOCK_M=16, BLOCK_N=64, SPLIT_K=4, waves_per_eu=2`) strictly to narrow-`N`, long-`K` layers (`K >= 4096 and N < 3072`)**:
  - Delivers `1.18×–2.79×` speedup on `8192×2048` (`0.252 -> 0.213 ms` at `M=2`, `0.652 -> 0.233 ms` at `M=16`).
- **Pin GEMM LoRA epilogue `BLOCK_R=16`** and exclude `BLOCK_R` from autotune keys (removing `_select_block_r`).

In the code: `backends/w4a16_triton.py`, `backends/w8a8_hip.py`, `backends/fused_ops.py`, `benchmarks/bench_kernels.py`.

## Tried and ruled out
- **Lowering `W4 -> W8` to `M=256`**: mixed winner — `W4A16` still beats `W4 -> W8` on `2048×8192` (`1.416 ms` vs `2.005 ms`), and keeping `M <= 256` in bf16 protects short text/conditioning accuracy.
- **Unconditional small-M (`2 <= M <= 16`) Split-K WMMA across all shapes**: loses or ties on wide-`N` or short-`K` layers (`2048×2048`, `3072×3072`, `2048×6144`, `6144×16384`, `12288×3072`) because `_w4a16_gemm_kernel` already saturates 12 CUs and Split-K adds `partial.sum(dim=0)` overhead.
- **Using `BLOCK_R=32` in the W8A8/W4A8 LoRA epilogue for `R >= 32`**: tied at `R=32` and regressed `R=64` by ~5% (`7.892 ms` vs `7.515 ms` for `BLOCK_R=16`).

## Watch out
- On gfx1103 (780M APU), `benchmarks/bench_kernels.py` sleeps `0.05s` between shapes, allowing DPM clocks to drop on sub-ms shapes (`M <= 256`). Always run a short GEMM spin warmup and take a 5-run median before drawing conclusions on sub-ms kernel latency.
