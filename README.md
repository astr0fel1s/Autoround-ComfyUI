# AutoRound-ComfyUI

A [ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom-node extension for loading AutoRound-quantized diffusion transformer (DiT) models and text encoders, plus inference acceleration and guidance utilities.

> Experimental project. Compatibility is focused on **Anima** (Circlestone Labs), **MOSS Image** (OpenMOSS-Team), **Krea2Turbo** (Krea), and **SeedVR2** (3B/7B). Other architectures may work if supported by ComfyUI's model detection, or may fail to load.

## Included Nodes & Samplers

- **AutoRound DiT Loader (W4A16 / W8A8)** (`AutoRoundDiTLoader`): Loads AutoRound/GPTQ-style W4A16 checkpoints (Triton W4A16 + hybrid W4A8/rocBLAS dispatch) and W8A8 INT8 checkpoints (Triton fused W8A8 GEMM + HIP `_int_mm` fallback, with fused LoRA/DoRA, INT8-input LoRA down, and in-place gated residual epilogues). Supports ComfyUI LoRA, LoCon (`mid`), DoRA, LoHa, LoKr, and dense weight patches, including fused QKV keys (`qkv`, `to_qkv`, `qkv_proj`).
- **Load AutoRound CLIP (Krea2 / MOSS)** (`AutoRoundCLIPLoader`): Loads AutoRound-quantized Qwen3/Qwen3-VL text encoders from `models/text_encoders/`, swapping eligible 4-bit linear layers to `TritonW4A16Linear`. Compatible with `CLIPTextEncode` and `TextGenerate`.
- **AutoRound NAG (CFG=1 Negative)** (`AutoRoundNAG`): Applies Normalized Attention Guidance (negative text-only guidance at `CFG=1`) for Anima, Krea2, and MOSS Image. Optional `cfg_zero_star` enables CFG-Zero* optimal projection of the negative branch onto the positive branch before NAG extrapolation. On MOSS Image, supports regional masks (`ConditioningSetMask`, `ConditioningSetArea`, `ConditioningCombine`) with sparse query slicing and preserves `context_attention_bias` (`TextEncodeMOSSImageEdit`).
- **AutoRound Spatial Cache (Anima / MOSS / Krea2) {Slightly broken atm, it's mostly fine, but can break}** (`AutoRoundSpatialCache`): Caches low-velocity spatial image tokens across middle transformer blocks with per-branch CFG isolation, automatic step/pass reset, damped 1st-order Spatial TaylorSeer forecasting (`taylor_scale`, `taylor_decay`; set `taylor_scale=0.0` for zero-order hold and zero extra VRAM), and order-independent composition with `AutoRoundNAG`.
- **AutoRound HiGS (History-Guided Sampling)** (`AutoRoundHiGS`): Step-size-invariant EMA history-guided sampling post-CFG hook with optional frequency-decoupled band multipliers (`w_low_mult`, `w_high_mult` via ROCm-safe separable Gaussian filtering), optional hybrid Foveated HiGS spatial weighting (`fovea_strength`, `fovea_spatial_weight`, `fovea_attn_weight` 0-NFE mid-block saliency for Anima/MOSS/Krea2), and APG per-sample norm clamping (`max_norm_ratio`).
- **AutoRound CFG Cache (FasterCache + Interval)** (`AutoRoundCFGCache`) {Not tested much yet}: Speeds up `CFG > 1` sampling by skipping redundant unconditional DiT passes via cached/extrapolated `(cond - uncond)` deltas (with optional high-frequency spatial boost) and dropping cleanly to `CFG = 1` outside `[start_percent, end_percent]`.
- **AutoRound DyPE (High-Res RoPE)** (`AutoRoundDyPE`): Dynamic Position Extrapolation across denoising steps (`cosine`, `linear`, or `quadratic` decay from `start_percent` to `end_percent`, with automatic latent-to-`base_resolution` scaling or manual `max_scale`), supporting MOSS Image (`rope_options`), Anima (`VideoRopePosition3DEmb` NTK factors), and Krea2 (`EmbedND`).
- **SeedVR2D VAE (2D Still-Image & Video Fast Path)** (`SeedVR2DVAE`): Patches SeedVR2 `VideoAutoencoderKLWrapper` 3D convolutions/upsamplers/downsamplers to use `Conv2d` fast paths (with in-place GroupNorm+SiLU for `Encoder3D` and high-res VAEs) without mutating sibling VAE branches.
- **Save Image (JXL) / Load Image (JXL)** (`SaveImageJXL`, `LoadImageJXL`): JPEG XL image I/O with optional ComfyUI workflow EXIF metadata.
- **DMD2 Flow Sampler** (`SamplerDMD2Flow` + `dmd2_flow_low`, `dmd2_flow`, `dmd2_flow_high`, `dmd2_flow_lcm` KSampler presets): Hybrid Euler/LCM consistency sampler for flow-matching and epsilon models.
- **Foveated Flow Sampler** (`SamplerFoveatedFlow` + `foveated_flow`, `foveated_flow_detail`, `foveated_flow_ode` KSampler presets): FLSampler-inspired 1-NFE/step sampler combining latent velocity, local spatial-detail energy, and optional 0-NFE mid-block attention saliency (`compute_fovea_mask`) to focus high-frequency detail and consistency noise on active focal regions, with damped 2nd-order multistep correction.
- **Distilled Detail Scheduler** (`DistilledDetailScheduler` + `distilled_detail`, `distilled_balanced`, `distilled_turbo` KSampler scheduler presets): Detail-biased sigma schedule for 4–8 step distilled models allocating more budget to mid-to-low detail sigmas (`~0.55 → 0.08`) with a non-wasted final step floor.
- **Spectral / Pyramid Noise** (`SpectralPyramidNoise`): 2D FFT spectral-tilted and multi-scale pyramid Gaussian noise generator.
- **OpenAI-Compat Chat (Multi-Provider)** (`OpenAICompatChat`): Prompt/chat helper supporting **NIM**, **Groq**, **OpenRouter**, **AI Studio / Gemini**, **OpenCode Go**, **Mistral**, **Local** (e.g. llama.cpp), and **Custom** endpoints with env-var API keys and dynamic widget presets.

## Fused Kernels & Automatic Acceleration

- **W8A8 / W4A8 GEMM Fusions:** Persistent Triton autotune disk cache, fused LoRA/DoRA up-projection epilogue, INT8-input LoRA down-projection, and in-place end-of-block gated residual epilogue.
- **DiT Block Fusions:**
  - **MOSS Image:** Fused norm+QKV / 3-way horizontal QKV, fused QK-Norm+RoPE+BHSD transpose (`skip_reshape=True`, including NAG paths), and fused residual+norm+FFN.
  - **Anima:** Fused RoPE/QKV, per-step text KV cache, and fused MLP/residual epilogue.
  - **SeedVR2 (3B & 7B):** Automatic DiT block hooks (`MLP` `gelu_tanh`, `SwiGLUMLP`, `NaSwinAttention` QK-Norm+RoPE, and fused residual+RMSNorm+AdaLN) installed at startup for both `AutoRoundDiTLoader` and ComfyUI's stock `UNETLoader` (including `convrot` INT8 checkpoints).
- **VAE Fusions:** High-res fused GroupNorm+SiLU (including `SeedVR2DVAE`).

## Requirements

- A working ComfyUI installation with PyTorch and Triton compatible with your accelerator.
- **Optional dependencies**:
  - `auto-round` and `transformers` (for `AutoRoundCLIPLoader`).
  - `pillow-jxl-plugin` (for `SaveImageJXL` and `.jxl` files in `LoadImageJXL`).

The repository does not pin core dependency versions; use the packages provided by your ComfyUI environment.

### Environment Variables

All optimization flags default to `1` (enabled); set any variable to `0` to disable:

| Variable | Description |
| --- | --- |
| `AUTOROUND_FUSED_OPS` | Fused DiT/VAE Triton kernels and SeedVR2 startup hooks. |
| `AUTOROUND_W4A8` | Hybrid W4A8 dispatch in `TritonW4A16Linear` (`M >= 1024`, `K <= 8192`, `group_size in (64, 128)`). |
| `AUTOROUND_W4_TO_W8` | Fused 1-pass `W4 -> temp W8 (N, K)` + W8A8 Triton GEMM fast path for `TritonW4A16Linear` (`M >= 2048`, with automatic outlier fallback). |
| `AUTOROUND_W4_TO_W8_EXCLUDE` | Comma-separated layer-name substrings to pin to exact `W4A16` (default empty). |
| `AUTOROUND_PROFILE_ACT_OUTLIERS` | Opt-in profiler (`0` by default) logging real-activation crest factor and `W4 -> W8` vs `W4A16` drift. |
| `AUTOROUND_W8A8_TRITON` | Triton fused W8A8 GEMM backend (set `0` to fall back to rocBLAS/HIP `_int_mm`). |
| `AUTOROUND_FUSED_LORA_EPILOGUE` | Fuse LoRA/DoRA up-projection directly into the W8A8/W4A8 GEMM epilogue. |
| `AUTOROUND_INT8_LORA_DOWN` | Run LoRA down-projection directly from quantized INT8 activations (`M >= 1024`, `R <= 64`). |
| `AUTOROUND_AUTOTUNE_CACHE` | Persist Triton autotune results to disk. |

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/astr0fel1s/Autoround-ComfyUI.git
```

Install any optional packages you need into the same Python environment used by ComfyUI, then restart ComfyUI.

## Checkpoint Compatibility

- **W4A16:** expects `int32` packed `qweight`, `scales`, and (optionally) `int32` `qzeros` in GPTQ/AutoRound layout, with `group_size >= 32` divisible by 32 and non-permuted `g_idx` (`desc_act=False`).
- **W8A8:** expects `int8` `weight` tensors and `weight_scale` (or `scales`) tensors. Non-`convrot` `.comfy_quant` metadata keys are ignored.
- **ComfyUI `convrot` INT8 (e.g. `seedvr2_7b_int8_convrot.safetensors`):** requires online Hadamard activation rotation and must be loaded with ComfyUI's built-in Diffusion Model / UNET loader (`AutoRoundDiTLoader` will raise a clear error directing you there); SeedVR2 DiT block fusions still activate automatically.
- Prefix stripping recognizes `model.diffusion_model.`, `diffusion_model.`, `net.`, and `model.` and strips `.orig_layer.` from key names.

## License

This project is licensed under the [MIT License](LICENSE).
