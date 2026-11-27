import math
from typing import Tuple

import torch
import comfy.patcher_extension


def compute_dype_ratios(
    cur_sigma: float,
    sigma_start: float,
    sigma_end: float,
    x_shape: Tuple[int, ...],
    downscale_ratio: int = 8,
    base_resolution: int = 1024,
    auto_scale: bool = True,
    max_scale: float = 2.0,
    schedule: str = "cosine",
) -> Tuple[float, float]:
    """Compute (r_h, r_w) RoPE extrapolation ratios (>= 1.0) for the current sigma."""
    if cur_sigma > sigma_start + 1e-5 or cur_sigma < sigma_end - 1e-5:
        return (1.0, 1.0)

    span = sigma_start - sigma_end
    if span <= 1e-8:
        p = 0.0
    else:
        p = max(0.0, min(1.0, (sigma_start - cur_sigma) / span))

    if schedule == "linear":
        w = 1.0 - p
    elif schedule == "quadratic":
        w = (1.0 - p) ** 2
    else:
        w = 0.5 * (1.0 + math.cos(math.pi * p))

    if auto_scale and len(x_shape) >= 4:
        h_px = int(x_shape[-2]) * int(downscale_ratio)
        w_px = int(x_shape[-1]) * int(downscale_ratio)
        target_h = min(float(max_scale), max(1.0, h_px / float(base_resolution)))
        target_w = min(float(max_scale), max(1.0, w_px / float(base_resolution)))
    elif auto_scale:
        target_h = 1.0
        target_w = 1.0
    else:
        target_h = max(1.0, float(max_scale))
        target_w = max(1.0, float(max_scale))

    r_h = 1.0 + (target_h - 1.0) * w
    r_w = 1.0 + (target_w - 1.0) * w
    return (r_h, r_w)


def _extract_cur_sigma(t, transformer_options) -> float:
    sigmas = transformer_options.get("sigmas") if transformer_options else None
    if sigmas is not None and len(sigmas) > 0:
        return float(sigmas[0].item())
    if torch.is_tensor(t) and t.numel() > 0:
        return float(t.flatten()[0].item())
    return 0.0


def apply_dype(
    model_patcher,
    base_resolution: int = 1024,
    auto_scale: bool = True,
    max_scale: float = 2.0,
    start_percent: float = 0.0,
    end_percent: float = 0.65,
    schedule: str = "cosine",
) -> None:
    """Attach DyPE (Dynamic Position Extrapolation) wrapper to a ModelPatcher."""
    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    latent_fmt = getattr(getattr(model_patcher, "model", None), "latent_format", None)
    downscale_ratio = int(getattr(latent_fmt, "spacial_downscale_ratio", 8))

    has_anima_pos = (
        dm is not None
        and hasattr(dm, "pos_embedder")
        and hasattr(dm.pos_embedder, "h_ntk_factor")
        and hasattr(dm.pos_embedder, "w_ntk_factor")
        and hasattr(dm.pos_embedder, "dim_spatial_range")
    )
    has_krea2_pe = (
        dm is not None
        and not has_anima_pos
        and hasattr(dm, "pe_embedder")
        and hasattr(dm.pe_embedder, "axes_dim")
        and hasattr(dm.pe_embedder, "theta")
    )

    state = {"ratios": (1.0, 1.0)}

    if has_krea2_pe:
        from comfy.ldm.flux.math import rope as flux_rope

        pe = dm.pe_embedder
        orig_forward = pe.forward

        def _dype_pe_forward(ids):
            r_h, r_w = state["ratios"]
            if r_h <= 1.0 + 1e-4 and r_w <= 1.0 + 1e-4:
                return orig_forward(ids)
            n_axes = ids.shape[-1]
            axes_dim = pe.axes_dim
            theta = pe.theta
            factors = [1.0] * n_axes
            if n_axes >= 3:
                d_h = axes_dim[-2]
                d_w = axes_dim[-1]
                factors[-2] = r_h ** (d_h / max(d_h - 2, 1))
                factors[-1] = r_w ** (d_w / max(d_w - 2, 1))
            emb = torch.cat(
                [flux_rope(ids[..., i], axes_dim[i], theta * factors[i]) for i in range(n_axes)],
                dim=-3,
            )
            return emb.unsqueeze(1)

        model_patcher.add_object_patch("diffusion_model.pe_embedder.forward", _dype_pe_forward)

    def _clear_state(*args, **kwargs):
        state["ratios"] = (1.0, 1.0)

    if hasattr(model_patcher, "add_callback_with_key"):
        model_patcher.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_CLEANUP,
            "autoround_dype",
            _clear_state,
        )
        model_patcher.add_callback_with_key(
            comfy.patcher_extension.CallbacksMP.ON_DETACH,
            "autoround_dype",
            _clear_state,
        )

    def _apply_model_wrapper(
        executor,
        x,
        t,
        c_concat=None,
        c_crossattn=None,
        control=None,
        transformer_options=None,
        **kwargs,
    ):
        opts = transformer_options if isinstance(transformer_options, dict) else {}
        ms = model_patcher.get_model_object("model_sampling")
        sigma_start = float(ms.percent_to_sigma(start_percent))
        sigma_end = float(ms.percent_to_sigma(end_percent))
        cur_sigma = _extract_cur_sigma(t, opts)

        r_h, r_w = compute_dype_ratios(
            cur_sigma=cur_sigma,
            sigma_start=sigma_start,
            sigma_end=sigma_end,
            x_shape=tuple(x.shape),
            downscale_ratio=downscale_ratio,
            base_resolution=base_resolution,
            auto_scale=auto_scale,
            max_scale=max_scale,
            schedule=schedule,
        )

        if r_h <= 1.0 + 1e-4 and r_w <= 1.0 + 1e-4:
            return executor(
                x,
                t,
                c_concat=c_concat,
                c_crossattn=c_crossattn,
                control=control,
                transformer_options=transformer_options,
                **kwargs,
            )

        if has_anima_pos:
            pos_emb = dm.pos_embedder
            orig_h_ntk = pos_emb.h_ntk_factor
            orig_w_ntk = pos_emb.w_ntk_factor
            dim_h = pos_emb.dim_spatial_range.numel() * 2
            exp = dim_h / max(dim_h - 2, 1)
            try:
                pos_emb.h_ntk_factor = orig_h_ntk * (r_h ** exp)
                pos_emb.w_ntk_factor = orig_w_ntk * (r_w ** exp)
                return executor(
                    x,
                    t,
                    c_concat=c_concat,
                    c_crossattn=c_crossattn,
                    control=control,
                    transformer_options=transformer_options,
                    **kwargs,
                )
            finally:
                pos_emb.h_ntk_factor = orig_h_ntk
                pos_emb.w_ntk_factor = orig_w_ntk

        if has_krea2_pe:
            state["ratios"] = (r_h, r_w)
            try:
                return executor(
                    x,
                    t,
                    c_concat=c_concat,
                    c_crossattn=c_crossattn,
                    control=control,
                    transformer_options=transformer_options,
                    **kwargs,
                )
            finally:
                state["ratios"] = (1.0, 1.0)

        # MOSS Image / ComfyUI generic rope_options path: scale < 1.0 compresses coords
        had_rope_options = "rope_options" in opts
        orig_rope_options = opts.get("rope_options")
        new_rope_options = dict(orig_rope_options) if isinstance(orig_rope_options, dict) else {}
        new_rope_options["scale_y"] = float(new_rope_options.get("scale_y", 1.0)) / r_h
        new_rope_options["scale_x"] = float(new_rope_options.get("scale_x", 1.0)) / r_w
        opts["rope_options"] = new_rope_options
        try:
            return executor(
                x,
                t,
                c_concat=c_concat,
                c_crossattn=c_crossattn,
                control=control,
                transformer_options=opts,
                **kwargs,
            )
        finally:
            if had_rope_options:
                opts["rope_options"] = orig_rope_options
            else:
                opts.pop("rope_options", None)

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL,
        "autoround_dype",
        _apply_model_wrapper,
    )


class AutoRoundDyPE:
    DESCRIPTION = "Dynamic Position Extrapolation (DyPE): smoothly compresses RoPE spatial coordinates during early denoising steps to prevent duplicated anatomy/subjects above training resolution, then decays to 1.0 for crisp native detail."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "base_resolution": (
                    "INT",
                    {
                        "default": 1024,
                        "min": 256,
                        "max": 4096,
                        "step": 64,
                        "tooltip": "Model's native training resolution in pixels (typically 1024). Auto-scaling activates only when the latent exceeds this size.",
                    },
                ),
                "auto_scale": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically compute per-axis RoPE extrapolation ratios from latent resolution / base_resolution (clamped by max_scale). Disable to force max_scale manually.",
                    },
                ),
                "max_scale": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 1.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Maximum RoPE extrapolation ratio (or fixed starting scale when auto_scale is off). E.g. 2.0 covers up to 2048px at base_resolution=1024; 1.0 disables DyPE.",
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where DyPE begins. Keep at 0.0 so global layout forms cleanly from the first step.",
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 0.65,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where RoPE scale finishes decaying back to 1.0. Sweet spot: 0.50-0.70 (lower = crisper fine detail, higher = stronger anti-duplication).",
                    },
                ),
                "schedule": (
                    ["cosine", "linear", "quadratic"],
                    {
                        "default": "cosine",
                        "tooltip": "Decay curve from peak scale down to 1.0: cosine (smooth balanced default), linear (steady), or quadratic (faster return to native frequencies).",
                    },
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "AutoRound"

    def patch(
        self,
        model,
        base_resolution=1024,
        auto_scale=True,
        max_scale=2.0,
        start_percent=0.0,
        end_percent=0.65,
        schedule="cosine",
    ):
        if start_percent >= end_percent or max_scale <= 1.0:
            return (model,)
        m = model.clone()
        apply_dype(
            m,
            base_resolution=base_resolution,
            auto_scale=auto_scale,
            max_scale=max_scale,
            start_percent=start_percent,
            end_percent=end_percent,
            schedule=schedule,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundDyPE": AutoRoundDyPE,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundDyPE": "AutoRound DyPE (High-Res RoPE)",
}
