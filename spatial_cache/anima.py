import torch
import torch.nn.functional as F
import comfy.patcher_extension


def is_anima_model(dm) -> bool:
    blocks = getattr(dm, "blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    b0 = blocks[0]
    return hasattr(b0, "self_attn") and hasattr(b0, "cross_attn")


def _slice_rope(rope, active_idx: torch.Tensor, seq_len: int):
    if rope is None:
        return None
    if rope.ndim >= 2 and rope.shape[0] == 1 and rope.shape[1] == seq_len:
        return rope[:, active_idx]
    if rope.shape[0] == seq_len:
        return rope[active_idx]
    for dim in range(rope.ndim):
        if rope.shape[dim] == seq_len:
            return rope.index_select(dim, active_idx)
    return rope


def _new_branch_state() -> dict:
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
    }


def _reset_branch(bstate: dict):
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


def apply_anima_spatial_cache(
    model_patcher,
    threshold: float = 0.85,
    min_ratio: float = 0.30,
    max_ratio: float = 0.85,
    warmup_steps: int = 2,
    skip_first_blocks: int = 2,
    skip_last_blocks: int = 2,
    final_step_full: bool = True,
    taylor_scale: float = 0.5,
    taylor_decay: float = 0.5,
) -> bool:
    taylor_scale = float(taylor_scale)
    taylor_decay = float(taylor_decay)
    dm = model_patcher.model.diffusion_model
    if not is_anima_model(dm):
        return False

    num_blocks = len(dm.blocks)
    start_block = max(0, min(skip_first_blocks, num_blocks))
    end_block = max(start_block, num_blocks - max(0, skip_last_blocks))
    if start_block >= end_block or min_ratio >= 1.0:
        return False

    state = {
        "branches": {},
        "current_branch": None,
    }

    def _clear_all(*_args):
        for bstate in state["branches"].values():
            _reset_branch(bstate)
        state["branches"].clear()
        state["current_branch"] = None

    def _apply_model_wrapper(
        executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs
    ):
        to = transformer_options or {}
        branch_key = tuple(to.get("cond_or_uncond", ()))
        bstate = state["branches"].get(branch_key)
        if bstate is None:
            bstate = _new_branch_state()
            state["branches"][branch_key] = bstate

        cur_sigma = float(t.reshape(-1)[0].item()) if t.numel() > 0 else 0.0
        cur_shape = tuple(x.shape)

        # Reset automatically on a new KSampler pass (Pass 1 -> Pass 2 or new seed)
        if (
            bstate["last_shape"] != cur_shape
            or bstate["last_sigma"] is None
            or cur_sigma > bstate["last_sigma"] + 1e-6
        ):
            _reset_branch(bstate)

        # Only advance step_idx when sigma actually progresses (safe for 2nd-order samplers)
        if bstate["last_sigma"] is None or cur_sigma < bstate["last_sigma"] - 1e-6:
            bstate["step_idx"] += 1
            bstate["select_pending"] = True

        # Detect final denoising step from sample_sigmas (sigmas[-1] is usually 0.0)
        is_final = False
        sample_sigmas = to.get("sample_sigmas")
        if sample_sigmas is not None and sample_sigmas.numel() >= 1:
            if sample_sigmas.numel() >= 2 and float(sample_sigmas[-1].item()) == 0.0:
                last_sigma = float(sample_sigmas[-2].item())
            else:
                last_sigma = float(sample_sigmas[-1].item())
            is_final = abs(cur_sigma - last_sigma) <= max(1e-6, abs(last_sigma) * 1e-4)

        bstate["is_final_step"] = is_final
        bstate["last_shape"] = cur_shape
        bstate["last_sigma"] = cur_sigma

        prev_branch = state["current_branch"]
        state["current_branch"] = bstate
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            state["current_branch"] = prev_branch

    _apply_model_wrapper._state = state

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL, "autoround_spatial_cache", _apply_model_wrapper
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_spatial_cache", _clear_all
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_spatial_cache", _clear_all
    )

    for idx in range(start_block, end_block):
        block = dm.blocks[idx]
        orig_forward = getattr(block.forward, "_autoround_cache_orig", block.forward)

        def _make_patched_block(block_idx: int, orig_fn):
            def _patched_forward(*args, **kwargs):
                bstate = state["current_branch"]
                if bstate is None:
                    return orig_fn(*args, **kwargs)

                if len(args) > 0:
                    x = args[0]
                    rest_args = args[1:]
                    x_in_kwargs = False
                else:
                    x = kwargs["x_B_T_H_W_D"]
                    rest_args = ()
                    x_in_kwargs = True

                # Only handle standard 5D image tensors (T == 1)
                if x.ndim != 5 or x.shape[1] != 1:
                    return orig_fn(*args, **kwargs)

                B, _, H, W, D = x.shape
                L = H * W
                x_flat = x.reshape(B, L, D)

                if block_idx == start_block and bstate["select_pending"]:
                    bstate["select_pending"] = False
                    step = bstate["step_idx"]

                    if (
                        bstate["err_acc"] is None
                        or bstate["err_acc"].numel() != L
                        or bstate["err_acc"].device != x.device
                    ):
                        bstate["err_acc"] = torch.zeros(L, device=x.device, dtype=torch.float32)

                    if (
                        step < warmup_steps
                        or (final_step_full and bstate["is_final_step"])
                        or bstate["prev_h"] is None
                        or bstate["prev_h"].shape != x_flat.shape
                    ):
                        bstate["active_idx"] = None
                        bstate["err_acc"].zero_()
                    else:
                        # Normalized velocity (mean = 1.0), smoothed 3x3 on the 2D latent grid
                        vel = (x_flat - bstate["prev_h"]).abs().mean(dim=(0, -1)).float()
                        vel_norm = vel / vel.mean().clamp(min=1e-6)
                        vel_smooth = F.avg_pool2d(
                            vel_norm.view(1, 1, H, W), kernel_size=3, stride=1, padding=1
                        ).view(L)

                        err_acc = bstate["err_acc"] + vel_smooth
                        n_hot = int((err_acc >= threshold).sum().item())

                        # Clamp to [min_ratio, max_ratio] and align to 32 for HipW8A8Linear (_int_mm)
                        min_act = max(32, min(L, ((int(L * min_ratio) + 31) // 32) * 32))
                        max_act = max(min_act, min(L, ((int(L * max_ratio) + 31) // 32) * 32))
                        target_act = ((n_hot + 31) // 32) * 32
                        m_act = max(min_act, min(max_act, target_act))

                        if m_act >= L:
                            bstate["active_idx"] = None
                            err_acc.zero_()
                        else:
                            idx_unsorted = torch.topk(err_acc, m_act, largest=True, sorted=False).indices
                            active_idx = idx_unsorted.sort().values
                            err_acc[active_idx] = 0.0
                            bstate["active_idx"] = active_idx

                        bstate["err_acc"] = err_acc

                    bstate["prev_h"] = x_flat.detach()

                active_idx = bstate["active_idx"]
                cached_delta = bstate["delta_cache"].get(block_idx)

                if active_idx is None or cached_delta is None or cached_delta.shape != x_flat.shape:
                    out = orig_fn(*args, **kwargs)
                    full_delta = (out.reshape(B, L, D) - x_flat).detach()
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
                    return out

                m_act = active_idx.numel()
                x_act = x_flat[:, active_idx, :]
                x_act_5d = x_act.reshape(B, 1, m_act, 1, D)

                new_kwargs = dict(kwargs)
                if "rope_emb_L_1_1_D" in new_kwargs and new_kwargs["rope_emb_L_1_1_D"] is not None:
                    new_kwargs["rope_emb_L_1_1_D"] = _slice_rope(new_kwargs["rope_emb_L_1_1_D"], active_idx, L)
                if "extra_per_block_pos_emb" in new_kwargs and new_kwargs["extra_per_block_pos_emb"] is not None:
                    ep = new_kwargs["extra_per_block_pos_emb"]
                    if ep.shape[:4] == (B, 1, H, W):
                        new_kwargs["extra_per_block_pos_emb"] = ep.reshape(B, L, -1)[:, active_idx, :].reshape(
                            B, 1, m_act, 1, -1
                        )

                if x_in_kwargs:
                    new_kwargs["x_B_T_H_W_D"] = x_act_5d
                    out_act = orig_fn(*rest_args, **new_kwargs)
                else:
                    out_act = orig_fn(x_act_5d, *rest_args, **new_kwargs)

                delta_act = (out_act.reshape(B, m_act, D) - x_act).to(cached_delta.dtype).detach()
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
                return (x_flat + cached_delta.to(x_flat.dtype)).reshape(B, 1, H, W, D)

            _patched_forward._autoround_cache_orig = orig_fn
            return _patched_forward

        model_patcher.add_object_patch(
            f"diffusion_model.blocks.{idx}.forward",
            _make_patched_block(idx, orig_forward),
        )

    return True
