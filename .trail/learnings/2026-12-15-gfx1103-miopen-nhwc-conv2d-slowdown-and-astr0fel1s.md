---
title: gfx1103 MIOpen NHWC Conv2d slowdown and AceMusicFlashDecoder fast path
author: Astr0fel1s
date: 2026-12-15
branch: main
id: l-02fc5cfa
scope: repo
status: active
src: agent
touches:
  - backends/fused_ops.py
  - samplers/dmd2.py
  - samplers/foveated.py
  - seedvr2d.py
  - tests/test_autoround.py
  - tests/test_fused_ops.py
---

## Decided
- Keep `AceMusicFlashDecoder` in NCHW inside `seedvr2d.py` (`_patch_ace_music_decoder`), use single-pass Triton `fused_folded_snake` + zero-workspace Triton `fused_conv2d_small_cout` (`C_out=2`) in `backends/fused_ops.py`, and remove `--force-channels-last` from `/home/ruben/.local/bin/comfy`.

## Tried and ruled out
- Running `channels_last` (NHWC) `Conv2d` on ROCm `gfx1103` MIOpen: benchmarked `AceMusicFlashDecoder` `block[6]` `(1, 256, 512, 1024)` fp16 and measured `conv1` `103.1 ms` (NCHW) vs `558.3 ms` (NHWC, 5.4x slower) and `1x1 proj` `10.4 ms` (NCHW) vs `462.9 ms` (NHWC, 44.5x slower). Stock `output_conv` (`128->2, k=7`) also allocated a multi-GiB MIOpen workspace (`12.90 GiB` peak -> `3.27 GiB` peak, `3097.5 ms` -> `1787.3 ms` with fused fast path).

## Watch out
- Never enable `--force-channels-last` on `gfx1103` ROCm (where `libMIOpenCKGroupedConv_gfx1103.so` is absent), and watch out for large spatial `Conv2d` layers with `K >= 7` and tiny `C_out` triggering multi-GiB MIOpen im2col workspaces.
