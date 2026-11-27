import torch
import comfy.patcher_extension


def apply_nag_blend(
    z_pos: torch.Tensor,
    z_neg: torch.Tensor,
    scale: float,
    tau: float,
    alpha: float,
    cfg_zero_star: bool = False,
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

    return (alpha * z_hat + (1.0 - alpha) * z_p).to(z_pos.dtype)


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
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            state["active"] = False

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
