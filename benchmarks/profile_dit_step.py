"""1-step PyTorch CUDA/ROCm kernel profiler for AutoRound DiT checkpoints (Anima, MOSS, Krea2)."""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import types
from collections import defaultdict

import torch

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_BENCH_DIR)
_CUSTOM_NODES_DIR = os.path.dirname(_REPO_ROOT)
_COMFY_ROOT = os.path.dirname(_CUSTOM_NODES_DIR)
_PKG_NAME = os.path.basename(_REPO_ROOT)

for _p in (_COMFY_ROOT, _CUSTOM_NODES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "folder_paths" not in sys.modules:
    _fp = types.ModuleType("folder_paths")
    _fp.get_filename_list = lambda *_a, **_kw: []
    _fp.get_folder_paths = lambda *_a, **_kw: []
    _fp.get_full_path_or_raise = lambda *_a, **_kw: ""
    _fp.get_output_directory = lambda: "/tmp"
    _fp.get_input_directory = lambda: "/tmp"
    sys.modules["folder_paths"] = _fp


def _infer_anima_ctx_dim(dm) -> int:
    for attr in ("llm_adapter", "crossattn_proj", "t_embedder"):
        sub = getattr(dm, attr, None)
        if sub is None:
            continue
        for m in sub.modules():
            in_f = getattr(m, "in_features", None)
            if isinstance(in_f, int) and in_f > 0:
                return in_f
    return 1024


def _build_inputs(base_model, dm, height: int, width: int, txt_len: int, dev: torch.device):
    is_anima = importlib.import_module(f"{_PKG_NAME}.spatial_cache.anima").is_anima_model
    is_moss = importlib.import_module(f"{_PKG_NAME}.nag.moss").is_moss_model
    is_krea2 = importlib.import_module(f"{_PKG_NAME}.nag.krea2").is_krea2_model

    if is_anima(dm):
        arch = "Anima"
        lat_ch = getattr(base_model.latent_format, "latent_channels", 16)
        down = getattr(base_model.latent_format, "spacial_downscale_ratio", 8)
        x = torch.randn((1, lat_ch, 1, height // down, width // down), device=dev, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
        ctx = torch.randn((1, txt_len, _infer_anima_ctx_dim(dm)), device=dev, dtype=torch.bfloat16)
        return arch, (x, t, ctx)

    if is_moss(dm):
        arch = "MOSS"
        lat_ch = getattr(base_model.latent_format, "latent_channels", 32)
        down = getattr(base_model.latent_format, "spacial_downscale_ratio", 16)
        x = torch.randn((1, lat_ch, height // down, width // down), device=dev, dtype=torch.bfloat16)
        t = torch.tensor([500.0], device=dev, dtype=torch.bfloat16)
        ctx_dim = dm.text_embedder.proj.in_features
        ctx = torch.randn((1, txt_len, ctx_dim), device=dev, dtype=torch.bfloat16)
        return arch, (x, t, ctx)

    if is_krea2(dm):
        arch = "Krea2"
        lat_ch = getattr(base_model.latent_format, "latent_channels", 32)
        down = getattr(base_model.latent_format, "spacial_downscale_ratio", 16)
        x = torch.randn((1, lat_ch, height // down, width // down), device=dev, dtype=torch.bfloat16)
        t = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
        ctx = torch.randn((1, txt_len, dm.txtlayers * dm.txtdim), device=dev, dtype=torch.bfloat16)
        return arch, (x, t, ctx)

    raise RuntimeError(f"Unsupported architecture for profiling: {type(dm).__name__}")


def _classify_kernel(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("_w8a8_", "_w4a16_", "_w4a8_", "_dequant_w4_", "gemm", "cijk", "rocblas", "hipblas", "_int_mm", "int8_lora")):
        return "GEMM (W8A8 / W4 / rocBLAS)"
    if any(k in low for k in ("flash", "fmha", "sdpa", "attention", "scaled_dot_product", "ck_", "softmax")):
        return "Attention (SDPA / Flash / CK)"
    if any(k in low for k in ("rms_", "adaln", "quant_", "situ", "gelu", "swiglu", "sigmoid_mul", "pair_act", "rope", "group_norm", "layer_norm")):
        return "Fused Ops (Norm/AdaLN/Act/Quant/RoPE)"
    if any(k in low for k in ("copy_", "cat", "elementwise", "transpose", "memcpy", "memset", "index", "fill", "unrolled")):
        return "Memory / Copy / Cat / Transpose"
    return "Other"


def _event_cuda_us(evt) -> float:
    val = getattr(evt, "self_device_time_total", None)
    if val is None:
        val = getattr(evt, "self_cuda_time_total", 0.0)
    return float(val)


def main():
    parser = argparse.ArgumentParser(description="Profile 1 DiT forward step on CUDA/ROCm.")
    parser.add_argument("model_path", help="Path to AutoRound DiT .safetensors checkpoint")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--txt-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--ck-attn", action="store_true", help="Set comfy_attention to ck_attention if available")
    args = parser.parse_args()

    loader_mod = importlib.import_module(f"{_PKG_NAME}.loader")
    base_model = loader_mod.load_autoround_base_model(args.model_path, os.path.basename(args.model_path))
    dev = torch.device("cuda")
    dm = base_model.diffusion_model.to(device=dev, dtype=torch.bfloat16).eval()

    if args.ck_attn:
        import comfy.ldm.modules.attention as ma
        ck_fn = getattr(ma, "attention_comfy_kitchen_int8", None)
        if ck_fn is not None:
            for mod in dm.modules():
                ca = getattr(mod, "comfy_attention", None)
                if ca is not None and hasattr(ca, "function"):
                    ca.function = ck_fn
                    ca.method = "comfy_kitchen_int8"

    arch, fwd_args = _build_inputs(base_model, dm, args.height, args.width, args.txt_len, dev)

    with torch.inference_mode():
        for _ in range(args.warmup):
            _ = dm(*fwd_args)
        torch.cuda.synchronize()

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        _ = dm(*fwd_args)
        ev_end.record()
        torch.cuda.synchronize()
        wall_ms = float(ev_start.elapsed_time(ev_end))

        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            _ = dm(*fwd_args)
        torch.cuda.synchronize()

    events = prof.key_averages()
    cuda_dev_type = torch.autograd.DeviceType.CUDA
    cuda_events = [
        e for e in events
        if _event_cuda_us(e) > 0 and getattr(e, "device_type", cuda_dev_type) == cuda_dev_type
    ]
    cuda_events.sort(key=_event_cuda_us, reverse=True)
    total_gpu_us = sum(_event_cuda_us(e) for e in cuda_events)
    total_gpu_ms = total_gpu_us / 1000.0
    util_pct = (100.0 * total_gpu_ms / wall_ms) if wall_ms > 0 else 0.0

    buckets: dict[str, float] = defaultdict(float)
    for e in cuda_events:
        buckets[_classify_kernel(e.key)] += _event_cuda_us(e)

    print(f"\n=== {arch} | {os.path.basename(args.model_path)} | {args.width}x{args.height} | txt={args.txt_len} ===")
    print(f"Wall-clock step: {wall_ms:.1f} ms | GPU kernel sum: {total_gpu_ms:.1f} ms | GPU busy: {util_pct:.1f}%")
    print("\nBucket Breakdown:")
    for b_name, b_us in sorted(buckets.items(), key=lambda kv: kv[1], reverse=True):
        pct = (100.0 * b_us / total_gpu_us) if total_gpu_us > 0 else 0.0
        print(f"  {b_name:36s} {b_us/1000.0:8.2f} ms  ({pct:5.1f}%)")

    print(f"\nTop {args.top} CUDA Kernels:")
    for i, e in enumerate(cuda_events[: args.top], 1):
        us = _event_cuda_us(e)
        pct = (100.0 * us / total_gpu_us) if total_gpu_us > 0 else 0.0
        kname = e.key if len(e.key) <= 72 else e.key[:69] + "..."
        print(f"  {i:2d}. {us/1000.0:7.2f} ms ({pct:5.1f}%) x{e.count:<4d} {kname}")


if __name__ == "__main__":
    main()
