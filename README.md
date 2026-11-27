# AutoRound-ComfyUI

A [ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom-node extension for loading AutoRound-quantized diffusion transformer (DiT) models and text encoders, plus inference acceleration and guidance utilities.

> Experimental project. Compatibility is focused on **Anima** (Circlestone Labs), **MOSS Image** (OpenMOSS-Team), and **Krea2Turbo** (Krea). Other architectures may work if supported by ComfyUI's model detection, or may fail to load.

## Included Nodes & Samplers

- **AutoRound DiT Loader (W4A16 / W8A8)** (`AutoRoundDiTLoader`): Loads AutoRound/GPTQ-style W4A16 checkpoints (Triton W4A16 + hybrid W4A8/rocBLAS dispatch) and W8A8 INT8 checkpoints (HIP `_int_mm` + Triton quant/dequant epilogue). Supports ComfyUI LoRA, LoCon (`mid`), DoRA, LoHa, LoKr, and dense weight patches, including fused QKV keys (`qkv`, `to_qkv`, `qkv_proj`).
- **Load AutoRound CLIP (Krea2 / MOSS)** (`AutoRoundCLIPLoader`): Loads AutoRound-quantized Qwen3/Qwen3-VL text encoders from `models/text_encoders/`, swapping eligible 4-bit linear layers to `TritonW4A16Linear`. Compatible with `CLIPTextEncode` and `TextGenerate`.
- **AutoRound NAG (CFG=1 Negative)** (`AutoRoundNAG`): Applies Normalized Attention Guidance (negative text-only guidance at `CFG=1`) for Anima, Krea2, and MOSS Image. Optional `cfg_zero_star` enables CFG-Zero* optimal projection of the negative branch onto the positive branch before NAG extrapolation. On MOSS Image, supports regional masks (`ConditioningSetMask`, `ConditioningSetArea`, `ConditioningCombine`) with sparse query slicing and preserves `context_attention_bias` (`TextEncodeMOSSImageEdit`).
- **AutoRound Spatial Cache (Anima / MOSS / Krea2)** (`AutoRoundSpatialCache`): Caches low-velocity spatial image tokens across middle transformer blocks with per-branch CFG isolation, automatic step/pass reset, damped 1st-order Spatial TaylorSeer forecasting (`taylor_scale`, `taylor_decay`; set `taylor_scale=0.0` for zero-order hold and zero extra VRAM), and order-independent composition with `AutoRoundNAG`.
- **AutoRound HiGS (History-Guided Sampling)** (`AutoRoundHiGS`): Step-size-invariant EMA history-guided sampling post-CFG hook with optional frequency-decoupled band multipliers (`w_low_mult`, `w_high_mult` via ROCm-safe separable Gaussian filtering) and APG per-sample norm clamping (`max_norm_ratio`).
- **AutoRound DyPE (High-Res RoPE)** (`AutoRoundDyPE`): Dynamic Position Extrapolation across denoising steps (`cosine`, `linear`, or `quadratic` decay from `start_percent` to `end_percent`, with automatic latent-to-`base_resolution` scaling or manual `max_scale`), supporting MOSS Image (`rope_options`), Anima (`VideoRopePosition3DEmb` NTK factors), and Krea2 (`EmbedND`).
- **SeedVR2D VAE (2D Still-Image & Video Fast Path)** (`SeedVR2DVAE`): Patches SeedVR2 `VideoAutoencoderKLWrapper` 3D convolutions/upsamplers/downsamplers to use `Conv2d` fast paths without mutating sibling VAE branches.
- **Save Image (JXL) / Load Image (JXL)** (`SaveImageJXL`, `LoadImageJXL`): JPEG XL image I/O with optional ComfyUI workflow EXIF metadata.
- **DMD2 Flow Sampler** (`SamplerDMD2Flow` + `dmd2_flow_low`, `dmd2_flow`, `dmd2_flow_high`, `dmd2_flow_lcm` KSampler presets): Hybrid Euler/LCM consistency sampler for flow-matching and epsilon models.
- **Spectral / Pyramid Noise** (`SpectralPyramidNoise`): 2D FFT spectral-tilted and multi-scale pyramid Gaussian noise generator.

## Requirements

- A working ComfyUI installation with PyTorch and Triton compatible with your accelerator.
- **W4A8 hybrid dispatch** (enabled by default in `TritonW4A16Linear` for `M >= 1024`, `K <= 8192`, `group_size in (64, 128)`): set `AUTOROUND_W4A8=0` to force pure W4A16/dequant+rocBLAS.
- **Optional dependencies**:
  - `auto-round` and `transformers` (for `AutoRoundCLIPLoader`).
  - `pillow-jxl-plugin` (for `SaveImageJXL` and `.jxl` files in `LoadImageJXL`).

The repository does not pin core dependency versions; use the packages provided by your ComfyUI environment.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/astr0fel1s/Autoround-ComfyUI.git
```

Install any optional packages you need into the same Python environment used by ComfyUI, then restart ComfyUI.

## Checkpoint Compatibility

- **W4A16:** expects `int32` packed `qweight`, `scales`, and (optionally) `int32` `qzeros` in GPTQ/AutoRound layout, with `group_size >= 32` divisible by 32 and non-permuted `g_idx` (`desc_act=False`).
- **W8A8:** expects `int8` `weight` tensors and `weight_scale` (or `scales`) tensors.
- Prefix stripping recognizes `model.diffusion_model.`, `diffusion_model.`, `net.`, and `model.` and strips `.orig_layer.` from key names.

## License

This project is licensed under the [MIT License](LICENSE).
