import torch
import torch.nn.functional as F
import comfy.patcher_extension


def new_branch_state() -> dict:
    return {
        "step_idx": -1,
        "last_sigma": None,
        "last_shape": None,
        "is_final_step": False,
        "prev_h": None,
        "err_acc": None,
        "active_idx": None,
        "select_pending": False,
        "delta_cache": {},
        "d_delta_cache": {},
        "h_grid": 0,
        "w_grid": 0,
        "img_len": 0,
        "txt_len": 0,
        "last_nag_active": None,
        "last_regional_active": None,
    }


def reset_branch(bstate: dict):
    bstate["step_idx"] = -1
    bstate["last_sigma"] = None
    bstate["last_shape"] = None
    bstate["is_final_step"] = False
    bstate["prev_h"] = None
    bstate["err_acc"] = None
    bstate["active_idx"] = None
    bstate["select_pending"] = False
    bstate["delta_cache"].clear()
    bstate["d_delta_cache"].clear()
    bstate["h_grid"] = 0
    bstate["w_grid"] = 0
    bstate["img_len"] = 0
    bstate["txt_len"] = 0
    bstate["last_nag_active"] = None
    bstate["last_regional_active"] = None


def begin_step_branch(state: dict, x_shape: tuple, t, transformer_options: dict | None) -> dict:
    to = transformer_options or {}
    branch_key = tuple(to.get("cond_or_uncond", ()))
    bstate = state["branches"].get(branch_key)
    if bstate is None:
        bstate = new_branch_state()
        state["branches"][branch_key] = bstate

    cur_sigma = float(t.reshape(-1)[0].item()) if t.numel() > 0 else 0.0
    if (
        bstate["last_shape"] != x_shape
        or bstate["last_sigma"] is None
        or cur_sigma > bstate["last_sigma"] + 1e-6
    ):
        reset_branch(bstate)

    if bstate["last_sigma"] is None or cur_sigma < bstate["last_sigma"] - 1e-6:
        bstate["step_idx"] += 1
        bstate["select_pending"] = True

    is_final = False
    sample_sigmas = to.get("sample_sigmas")
    if sample_sigmas is not None and sample_sigmas.numel() >= 1:
        if sample_sigmas.numel() >= 2 and float(sample_sigmas[-1].item()) == 0.0:
            last_sigma = float(sample_sigmas[-2].item())
        else:
            last_sigma = float(sample_sigmas[-1].item())
        is_final = abs(cur_sigma - last_sigma) <= max(1e-6, abs(last_sigma) * 1e-4)

    bstate["is_final_step"] = is_final
    bstate["last_shape"] = x_shape
    bstate["last_sigma"] = cur_sigma
    return bstate


def register_spatial_cache_hooks(model_patcher, state: dict, apply_model_wrapper, diffusion_model_wrapper=None):
    apply_model_wrapper._state = state

    def _clear_all(*_args):
        for bstate in state["branches"].values():
            reset_branch(bstate)
        state["branches"].clear()
        state["current_branch"] = None

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL, "autoround_spatial_cache", apply_model_wrapper
    )
    if diffusion_model_wrapper is not None:
        model_patcher.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "autoround_spatial_cache", diffusion_model_wrapper
        )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_spatial_cache", _clear_all
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_spatial_cache", _clear_all
    )


def compute_spatial_velocity_score(vel_norm: torch.Tensor, h_grid: int, w_grid: int) -> torch.Tensor:
    """Blend raw normalized velocity with 3x3 max-pooled dilation, re-normalized to mean=1.0."""
    vel_max = F.max_pool2d(
        vel_norm.view(1, 1, h_grid, w_grid), kernel_size=3, stride=1, padding=1
    ).view(h_grid * w_grid)
    vel_score = 0.5 * vel_norm + 0.5 * vel_max
    return vel_score / vel_score.mean().clamp(min=1e-6)


def prepare_spatial_priority_mask(
    mask, h_grid: int, w_grid: int, device: torch.device
) -> torch.Tensor | None:
    """Downsample a ComfyUI ``MASK`` (2D/3D/4D) to a ``(h_grid * w_grid,)`` boolean priority mask."""
    if mask is None or not torch.is_tensor(mask) or mask.numel() == 0:
        return None
    m = mask.detach().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m.unsqueeze(1)
    elif m.ndim == 4:
        pass
    else:
        return None
    m = m[:1, :1]
    if m.shape[-2:] != (h_grid, w_grid):
        m = F.interpolate(m, size=(h_grid, w_grid), mode="area")
    flat = (m.reshape(-1) > 0.1).to(device=device)
    if not bool(flat.any().item()):
        return None
    return flat


def select_active_tokens(
    bstate: dict,
    x_img: torch.Tensor,
    h_grid: int,
    w_grid: int,
    threshold: float,
    min_ratio: float,
    max_ratio: float,
    warmup_steps: int,
    final_step_full: bool,
    extra_tokens: int = 0,
    cur_nag_active: bool = False,
    cur_regional_active: bool = False,
    priority_mask: torch.Tensor | None = None,
    anchor_stride: int = 0,
):
    L = h_grid * w_grid
    if (
        bstate["err_acc"] is None
        or bstate["err_acc"].numel() != L
        or bstate["err_acc"].device != x_img.device
    ):
        bstate["err_acc"] = torch.zeros(L, device=x_img.device, dtype=torch.float32)

    nag_transition = (
        bstate["last_nag_active"] is not None
        and bool(cur_nag_active) != bool(bstate["last_nag_active"])
    )
    bstate["last_nag_active"] = bool(cur_nag_active)
    regional_transition = (
        bstate.get("last_regional_active") is not None
        and bool(cur_regional_active) != bool(bstate["last_regional_active"])
    )
    bstate["last_regional_active"] = bool(cur_regional_active)

    step = bstate["step_idx"]
    if nag_transition or regional_transition:
        bstate["delta_cache"].clear()
        bstate["d_delta_cache"].clear()
        bstate["active_idx"] = None
        bstate["err_acc"].zero_()
    elif (
        step < warmup_steps
        or (final_step_full and bstate["is_final_step"])
        or bstate["prev_h"] is None
        or bstate["prev_h"].shape != x_img.shape
        or L <= 32
    ):
        bstate["active_idx"] = None
        bstate["err_acc"].zero_()
    else:
        vel = (x_img - bstate["prev_h"]).abs().mean(dim=(0, -1)).float()
        vel_norm = vel / vel.mean().clamp(min=1e-6)
        vel_score = compute_spatial_velocity_score(vel_norm, h_grid, w_grid)

        err_acc = bstate["err_acc"] + vel_score
        n_hot = int((err_acc >= threshold).sum().item())

        def _align_m(raw_m: int) -> int:
            total_aligned = ((raw_m + extra_tokens + 31) // 32) * 32
            return max(32, min(L, total_aligned - extra_tokens))

        forced = None
        if anchor_stride and anchor_stride > 0:
            stride = int(anchor_stride)
            offset = step % stride
            rows = torch.arange(h_grid, device=x_img.device)
            cols = torch.arange(w_grid, device=x_img.device)
            anchor_2d = ((rows[:, None] % stride) == offset) & ((cols[None, :] % stride) == offset)
            forced = anchor_2d.reshape(L)
        if priority_mask is not None and priority_mask.numel() == L:
            pm = priority_mask.to(device=x_img.device, dtype=torch.bool)
            forced = pm if forced is None else (forced | pm)

        min_act = _align_m(int(L * min_ratio))
        if forced is not None:
            min_act = max(min_act, _align_m(int(forced.sum().item())))
        max_act = max(min_act, _align_m(int(L * max_ratio)))
        target_act = _align_m(n_hot)
        m_act = max(min_act, min(max_act, target_act))

        if m_act >= L:
            bstate["active_idx"] = None
            err_acc.zero_()
        else:
            if forced is not None and bool(forced.any().item()):
                sel_score = err_acc.clone()
                sel_score[forced] = float("inf")
            else:
                sel_score = err_acc
            idx_unsorted = torch.topk(sel_score, m_act, largest=True, sorted=False).indices
            active_idx = idx_unsorted.sort().values
            err_acc[active_idx] = 0.0
            bstate["active_idx"] = active_idx

        bstate["err_acc"] = err_acc

    bstate["prev_h"] = x_img.detach().clone()


def update_full_step_cache(bstate: dict, block_idx: int, full_delta: torch.Tensor, taylor_scale: float):
    full_delta = full_delta.detach()
    cached_delta = bstate["delta_cache"].get(block_idx)
    if taylor_scale > 0.0:
        if cached_delta is not None and cached_delta.shape == full_delta.shape:
            d_cached = bstate["d_delta_cache"].get(block_idx)
            if (
                d_cached is not None
                and d_cached.shape == full_delta.shape
                and d_cached.dtype == full_delta.dtype
                and d_cached.device == full_delta.device
            ):
                torch.sub(full_delta, cached_delta, out=d_cached)
            else:
                bstate["d_delta_cache"][block_idx] = (full_delta - cached_delta).detach()
        else:
            bstate["d_delta_cache"].pop(block_idx, None)
    bstate["delta_cache"][block_idx] = full_delta


def update_sparse_step_cache(
    bstate: dict,
    block_idx: int,
    active_idx: torch.Tensor,
    delta_act: torch.Tensor,
    taylor_scale: float,
    taylor_decay: float,
) -> torch.Tensor:
    cached_delta = bstate["delta_cache"][block_idx]
    delta_act = delta_act.to(cached_delta.dtype).detach()
    if taylor_scale > 0.0:
        prev_delta_act = cached_delta.index_select(1, active_idx)
        d_cached = bstate["d_delta_cache"].get(block_idx)
        if (
            d_cached is not None
            and d_cached.shape == cached_delta.shape
            and d_cached.dtype == cached_delta.dtype
            and d_cached.device == cached_delta.device
        ):
            d_cached.mul_(taylor_decay)
            cached_delta.add_(d_cached, alpha=taylor_scale)
        else:
            d_cached = torch.zeros_like(cached_delta)
            bstate["d_delta_cache"][block_idx] = d_cached
        d_cached.index_copy_(1, active_idx, delta_act - prev_delta_act)
    cached_delta.index_copy_(1, active_idx, delta_act)
    return cached_delta
