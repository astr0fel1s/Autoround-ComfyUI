import torch
from ..block_patch import install_block_patch
from .common import (
    begin_step_branch,
    new_branch_state,
    prepare_spatial_priority_mask,
    register_spatial_cache_hooks,
    reset_branch,
    select_active_tokens,
    update_full_step_cache,
    update_sparse_step_cache,
)

# Backward-compatible aliases for tests
_new_branch_state = new_branch_state
_reset_branch = reset_branch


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
    priority_mask=None,
    anchor_stride: int = 0,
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
        "priority_cache": {},
    }

    def _apply_model_wrapper(
        executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs
    ):
        bstate = begin_step_branch(state, tuple(x.shape), t, transformer_options)
        prev_branch = state["current_branch"]
        state["current_branch"] = bstate
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            state["current_branch"] = prev_branch

    register_spatial_cache_hooks(model_patcher, state, _apply_model_wrapper)

    for idx in range(start_block, end_block):
        block = dm.blocks[idx]

        def _make_patched_block(block_idx: int):
            def _patched_forward(orig_fn, *args, **kwargs):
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
                    pm_key = (H, W, x_flat.device)
                    if pm_key not in state["priority_cache"]:
                        state["priority_cache"][pm_key] = prepare_spatial_priority_mask(
                            priority_mask, H, W, x_flat.device
                        )
                    select_active_tokens(
                        bstate,
                        x_flat,
                        H,
                        W,
                        threshold=threshold,
                        min_ratio=min_ratio,
                        max_ratio=max_ratio,
                        warmup_steps=warmup_steps,
                        final_step_full=final_step_full,
                        extra_tokens=0,
                        cur_nag_active=bool((kwargs.get("transformer_options") or {}).get("_autoround_nag_active", False)),
                        cur_regional_active=bool((kwargs.get("transformer_options") or {}).get("_autoround_regional_active", False)),
                        priority_mask=state["priority_cache"][pm_key],
                        anchor_stride=anchor_stride,
                    )

                active_idx = bstate["active_idx"]
                cached_delta = bstate["delta_cache"].get(block_idx)

                if active_idx is None or cached_delta is None or cached_delta.shape != x_flat.shape:
                    x_in = x_flat.detach().clone()
                    out = orig_fn(*args, **kwargs)
                    update_full_step_cache(bstate, block_idx, out.reshape(B, L, D) - x_in, taylor_scale)
                    return out

                m_act = active_idx.numel()
                x_act = x_flat[:, active_idx, :]
                x_act_in = x_act.detach().clone()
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

                to = new_kwargs.get("transformer_options")
                if not isinstance(to, dict):
                    to = {}
                    new_kwargs["transformer_options"] = to
                had_len = "_autoround_active_img_len" in to
                orig_len = to.get("_autoround_active_img_len")
                had_idx = "_autoround_active_img_idx" in to
                orig_idx = to.get("_autoround_active_img_idx")
                to["_autoround_active_img_len"] = m_act
                to["_autoround_active_img_idx"] = active_idx
                try:
                    if x_in_kwargs:
                        new_kwargs["x_B_T_H_W_D"] = x_act_5d
                        out_act = orig_fn(*rest_args, **new_kwargs)
                    else:
                        out_act = orig_fn(x_act_5d, *rest_args, **new_kwargs)
                finally:
                    if had_len:
                        to["_autoround_active_img_len"] = orig_len
                    else:
                        to.pop("_autoround_active_img_len", None)
                    if had_idx:
                        to["_autoround_active_img_idx"] = orig_idx
                    else:
                        to.pop("_autoround_active_img_idx", None)

                delta_act = out_act.reshape(B, m_act, D) - x_act_in
                updated_delta = update_sparse_step_cache(
                    bstate, block_idx, active_idx, delta_act, taylor_scale, taylor_decay
                )
                return (x_flat + updated_delta.to(x_flat.dtype)).reshape(B, 1, H, W, D)

            return _patched_forward

        install_block_patch(
            model_patcher,
            f"diffusion_model.blocks.{idx}.forward",
            block.forward,
            "cache",
            _make_patched_block(idx),
        )

    return True
