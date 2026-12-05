"""Opt-in real-activation outlier & W4->W8 drift profiler helper.

Usage inside ComfyUI or a standalone script:
    from AutoRoundDiTLoader.benchmarks.profile_act_outliers import (
        attach_profiler, detach_profiler, print_summary, reset,
    )
    attach_profiler(model)   # enables profiling & labels every TritonW4A16Linear
    # ... run generation / denoising steps ...
    print_summary(top_n=20)
    detach_profiler()

Or simply launch ComfyUI with:
    AUTOROUND_PROFILE_ACT_OUTLIERS=1
"""

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    from ..backends import w4a16_triton as _w4_mod
except ImportError:
    from backends import w4a16_triton as _w4_mod


def attach_profiler(model=None, reset_stats: bool = True) -> int:
    """Enable activation-outlier & W4->W8 drift profiling and label W4 modules on `model`."""
    if reset_stats:
        _w4_mod.reset_act_outlier_profiler()
    _w4_mod._PROFILE_ACT_OUTLIERS = True
    labeled = 0
    if model is not None:
        root = getattr(model, "model", model)
        dm = getattr(root, "diffusion_model", root)
        for name, mod in dm.named_modules():
            if isinstance(mod, _w4_mod.TritonW4A16Linear):
                if not mod._layer_name:
                    mod._layer_name = name
                labeled += 1
    return labeled


def detach_profiler() -> None:
    _w4_mod._PROFILE_ACT_OUTLIERS = False


def reset() -> None:
    _w4_mod.reset_act_outlier_profiler()


def print_summary(top_n: int = 20) -> str:
    return _w4_mod.print_act_outlier_summary(top_n=top_n)


if __name__ == "__main__":
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        print("CUDA/ROCm required for smoke run.")
        raise SystemExit(0)

    w4 = _w4_mod.TritonW4A16Linear(256, 128, group_size=128, bias=True).to(dev)
    w4.qweight.random_(-(2**31), 2**31 - 1)
    w4.qzeros.fill_(0x77777777)
    w4.scales.copy_(torch.rand_like(w4.scales) * 0.02 + 0.005)
    w4._layer_name = "demo.block0.ffn_down"

    attach_profiler()
    x = torch.randn((2048, 256), device=dev, dtype=torch.bfloat16) * 0.5
    x[0, 0] = 25.0  # synthetic token outlier
    _ = w4(x)
    print_summary(top_n=5)
    detach_profiler()
