# AutoRound-ComfyUI

A [ComfyUI](https://github.com/comfyanonymous/ComfyUI) custom-node extension for loading AutoRound-quantized diffusion transformer (DiT) models. It adds a **Load AutoRound DiT** node with W4A16 and W8A8 inference backends, plus support for applying standard LoRA patches to quantized layers.

> Experimental project. This loader is not guaranteed to work with arbitrary models. Compatibility is currently focused on the following checkpoints/models: Anima by Circlestone Labs, MOSS Image by OpenMOSS-Team, and Krea2Turbo by Krea.
>
> If a model isn't explicitly listed here, it may fail to load or produce incorrect results.

## Features

- Loads supported AutoRound/GPTQ-style **W4A16** checkpoints using a Triton backend.
- Loads **W8A8** INT8 checkpoints using the HIP backend where the required PyTorch/Triton operations are available.
- Integrates with ComfyUI's model patching and standard LoRA workflow, including recognized fused QKV projection keys.
- Keeps quantized weights packed during inference; weights are dequantized for the exposed virtual state-dict keys or the W8A8 fallback path as needed.

## Requirements

- A working ComfyUI installation and a ComfyUI-supported diffusion transformer architecture.
- PyTorch and Triton versions compatible with your ComfyUI installation and accelerator.
- For W8A8's accelerated path, an AMD/ROCm environment with support for the required INT8 matrix multiplication operation. Other environments may use its PyTorch fallback, but performance and compatibility are not guaranteed.

The repository does not pin dependency versions. Use the versions recommended by your ComfyUI installation rather than replacing its PyTorch/Triton packages blindly.

## Installation

From the ComfyUI installation directory:

```bash
cd custom_nodes
git clone https://github.com/astr0fel1s/Autoround-ComfyUI.git
```

Install or update any required packages in the same Python environment used by ComfyUI, then restart ComfyUI. The node should appear under **loaders → AutoRound** as **AutoRound DiT Loader (W4A16 / W8A8)**.

## Use

1. Place a compatible quantized checkpoint in ComfyUI's `models/diffusion_models/` directory.
2. Restart or refresh ComfyUI so it can discover the model file.
3. Add **AutoRound DiT Loader (W4A16 / W8A8)** and select the checkpoint.
4. Connect its `MODEL` output to the rest of your workflow, such as a sampler.

The loader expects a supported DiT state dict. It recognizes common `model.diffusion_model.`, `net.`, and `model.` key prefixes and strips `.orig_layer.` from keys. The model architecture must be detectable by ComfyUI.

## Checkpoint compatibility

Compatibility depends on the checkpoint's architecture, key layout, quantization metadata, and the installed ComfyUI/backend versions.

- **W4A16:** expects packed 4-bit `qweight` data in the supported GPTQ/AutoRound layout, along with compatible `scales` and (normally) `qzeros`. Permuted `g_idx` / `act_order` checkpoints are not supported. The loader reports an error if it encounters a detected permutation.
- **W8A8:** expects INT8 `weight` tensors and compatible `weight_scale` (or `scales`) values.
- Unsupported or unrecognized architectures, tensor shapes, or quantization variants may fail to load.
- Standard LoRA patches are applied to quantized layers. LoCon `mid` components and DoRA scale data are currently ignored on those layers, with a warning.

## Troubleshooting

- **The node does not appear:** confirm the repository is directly inside `ComfyUI/custom_nodes/`, check ComfyUI's startup log for import errors, and restart ComfyUI.
- **The model is not listed:** confirm it is under `models/diffusion_models/` and refresh/restart ComfyUI.
- **Architecture not recognized:** the checkpoint's model architecture or state-dict keys may not be supported by the installed ComfyUI version.
- **Unsupported `g_idx` permutation:** this checkpoint uses an activation-order/permuted layout that this loader does not currently handle.
- **Triton or accelerator errors:** check that your ComfyUI PyTorch/Triton build supports the selected backend and that the accelerator runtime is installed correctly.

## License

This project is licensed under the [MIT License](LICENSE).
