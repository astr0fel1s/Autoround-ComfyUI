import torch
import torch.nn.functional as F
import comfy.patcher_extension


def apply_nag_blend(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    scale: float,
    tau: float,
    alpha: float,
    cfg_zero_star: bool = False,
    spatial_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    z_p = z_pos.float()
    z_n = z_neg.float()
    if cfg_zero_star:
        denom = (z_n * z_n).sum(dim=-1, keepdim=True).clamp(min=1e-6)
        s_star = ((z_p * z_n).sum(dim=-1, keepdim=True) / denom).clamp(0.0, 2.0)
        z_n = z_n * s_star
    z_hat = z_p * scale - z_n * (scale - 1.0)

    norm_p = torch.linalg.vector_norm(z_p, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    norm_h = torch.linalg.vector_norm(z_hat, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    clamp_factor = ((tau * norm_p) / norm_h).clamp(max=1.0)
    z_hat = z_hat * clamp_factor

    if spatial_mask is not None:
        alpha_eff = (alpha * spatial_mask.float()).clamp(0.0, 1.0)
        return (alpha_eff * z_hat + (1.0 - alpha_eff) * z_p).to(z_pos.dtype)

    return (alpha * z_hat + (1.0 - alpha) * z_p).to(z_pos.dtype)


def build_nag_spatial_mask(cond_dict: dict, h: int, w: int, device) -> torch.Tensor | None:
    """Build (B_m, h * w, 1) float32 spatial mask from ComfyUI conditioning metadata, or None if unmasked."""
    if not cond_dict or h <= 0 or w <= 0:
        return None

    mask = cond_dict.get("mask", None)
    mask_strength = float(cond_dict.get("mask_strength", 1.0))
    area = cond_dict.get("area", None)
    area_strength = float(cond_dict.get("strength", 1.0))

    if mask is None and area is None:
        if area_strength >= 1.0 - 1e-6:
            return None
        return torch.full((1, h * w, 1), max(0.0, min(1.0, area_strength)), device=device, dtype=torch.float32)

    out_mask = None
    if mask is not None:
        m = mask.to(device=device, dtype=torch.float32)
        if m.ndim == 2:
            m = m.unsqueeze(0)
        elif m.ndim == 4:
            m = m[:, 0]
        if m.shape[-2] != h or m.shape[-1] != w:
            m = F.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
        out_mask = (m * mask_strength).clamp(0.0, 1.0)

    if area is not None:
        if isinstance(area, (tuple, list)) and len(area) == 5 and area[0] == "percentage":
            ah = max(0, min(h, round(float(area[1]) * h)))
            aw = max(0, min(w, round(float(area[2]) * w)))
            ay = max(0, min(h, round(float(area[3]) * h)))
            ax = max(0, min(w, round(float(area[4]) * w)))
        else:
            # Pixel-space or latent-space (h, w, y, x): ComfyUI stores latent-grid units on DiT conds
            ah, aw, ay, ax = (int(v) for v in area[:4])
            if ay + ah > h or ax + aw > w:
                # Fallback if pixel coordinates were passed directly (8x or 16x)
                scale = 16 if (ay + ah > h * 8 or ax + aw > w * 8) else 8
                ah, aw, ay, ax = max(1, ah // scale), max(1, aw // scale), ay // scale, ax // scale
        y0, y1 = max(0, ay), min(h, ay + ah)
        x0, x1 = max(0, ax), min(w, ax + aw)
        a_mask = torch.zeros((1, h, w), device=device, dtype=torch.float32)
        if y1 > y0 and x1 > x0:
            a_mask[:, y0:y1, x0:x1] = max(0.0, min(1.0, area_strength))
        out_mask = a_mask if out_mask is None else (out_mask * a_mask)
    elif area_strength != 1.0 and out_mask is not None:
        out_mask = (out_mask * area_strength).clamp(0.0, 1.0)

    if out_mask is None:
        return None
    return out_mask.reshape(out_mask.shape[0], h * w, 1)


def extract_cur_sigma(t) -> float:
    if isinstance(t, torch.Tensor):
        return float(t.reshape(-1)[0])
    if hasattr(t, "__len__"):
        return float(t[0])
    return float(t)


def align_batch(tensor: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Align tensor's leading batch dimension to batch_size."""
    cur = tensor.shape[0]
    if cur == batch_size:
        return tensor
    extra_dims = (-1,) * (tensor.ndim - 1)
    if cur == 1:
        return tensor.expand(batch_size, *extra_dims)
    if batch_size % cur == 0:
        return tensor.repeat(batch_size // cur, *(1,) * (tensor.ndim - 1))
    return tensor[:1].expand(batch_size, *extra_dims)


def register_nag_hooks(
    model_patcher,
    state: dict,
    start_sigma: float,
    end_sigma: float,
    diffusion_model_wrapper,
    clear_cache,
):
    """Register shared NAG wrappers and lifecycle callbacks on a ModelPatcher."""
    def _apply_model_wrapper(
        executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs
    ):
        cur_sigma = extract_cur_sigma(t)
        state["active"] = (end_sigma - 1e-5) <= cur_sigma <= (start_sigma + 1e-5)
        to = transformer_options if isinstance(transformer_options, dict) else {}
        had_flag = "_autoround_nag_active" in to
        orig_flag = to.get("_autoround_nag_active")
        to["_autoround_nag_active"] = bool(state["active"])
        try:
            return executor(x, t, c_concat, c_crossattn, control, to, **kwargs)
        finally:
            state["active"] = False
            if had_flag:
                to["_autoround_nag_active"] = orig_flag
            else:
                to.pop("_autoround_nag_active", None)

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL, "autoround_nag", _apply_model_wrapper
    )
    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "autoround_nag", diffusion_model_wrapper
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_nag", clear_cache
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_nag", clear_cache
    )
