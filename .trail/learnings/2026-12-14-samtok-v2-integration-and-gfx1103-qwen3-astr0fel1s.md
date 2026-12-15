---
title: SAMTok-v2 integration and gfx1103 Qwen3.5 Triton kernels
author: Astr0fel1s
date: 2026-12-14
branch: main
id: l-ba8088f2
scope: repo
status: active
src: agent
touches:
  - README.md
  - "__init__.py"
  - backends/w8a8_hip.py
  - block_patch.py
  - encoder.py
  - guidance/higs.py
  - nag/anima.py
  - samplers/foveated.py
  - tests/test_autoround.py
---

## Decided
- Built zero-dependency `SAMTokCodec` (`samtok/codec.py`) directly on `transformers.Sam2Model` with an exact 741-key `SAMTok-v2-Tokenizer` state-dict mapper, avoiding `sam2`/`timm`/`hydra`.
- Built zero-dependency W8A8 `compressed-tensors` (`llm_compressor`) loader (`load_w8a8_hf_model` in `encoder.py`) that swaps INT8 linears to `HipW8A8Linear` and validates symmetric zero points (`== 0`), avoiding `compressed-tensors`.
- Extended `block_patch.py` to 3 composable slots `("cache", "regional", "nag")` so `AutoRoundSpatialCache`, `AutoRoundRegionalXAttn`, and `AutoRoundNAG` compose in any node order on Anima and MOSS.
- Tuned `AutoRoundSAMTokRegions` defaults to `dilate_px=4, feather_px=8` (trimmed `soft_mask`) and `AutoRoundRegionalXAttn` default `global_suppress=1.0`, plus `exclusive_regions` carve-out.

## Tried and ruled out
- Passing `"samtok_seg": True` in Qwen3.5 chat messages: `chat_template.jinja` emits `<think>` without a newline, collapsing `enable_thinking=True` to empty `</think>`. Omitting `"samtok_seg"` restores `<think>\n` reasoning.
- `format="auto_round"` with `scheme="INT8"` in `auto_round 0.16.1`: rejected by AutoRound; must export with `format="llm_compressor"`.
- `BLOCK_V=32` or default `num_stages` in `_chunk_state_scan_kernel` (`backends/qwen35_triton.py`): exceeds `gfx1103` 64 KB LDS limit (`OutOfResources: 131072`). Must stay `BLOCK_V=16, num_stages=1`.

## Watch out
- Never load full multi-GB checkpoints onto the 780M iGPU in background test commands while ComfyUI may be running; use tiny synthetic models for GPU parity tests.
- Keep `dilate_px=4, feather_px=8` and `global_suppress=1.0` as defaults so regional masks don't spill past tight silhouettes or get drowned out by long global prompts.
