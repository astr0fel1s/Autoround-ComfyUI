import torch
from ..block_patch import install_block_patch
from .common import (
    begin_step_branch,
    prepare_spatial_priority_mask,
    register_spatial_cache_hooks,
    select_active_tokens,
    update_full_step_cache,
    update_sparse_step_cache,
)


def is_krea2_model(dm) -> bool:
    blocks = getattr(dm, "blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    b0 = blocks[0]
    attn = getattr(b0, "attn", None)
    return (
        hasattr(dm, "txtfusion")
        and hasattr(dm, "txtmlp")
        and hasattr(dm, "_unpack_context")
        and hasattr(dm, "pe_embedder")
        and hasattr(b0, "mod")
        and hasattr(b0, "prenorm")
        and hasattr(b0, "postnorm")
        and hasattr(b0, "mlp")
        and attn is not None
        and hasattr(attn, "wq")
        and hasattr(attn, "wk")
        and hasattr(attn, "wv")
        and hasattr(attn, "wo")
        and hasattr(attn, "gate")
        and hasattr(attn, "qknorm")
    )


def apply_krea2_spatial_cache(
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
    if not is_krea2_model(dm):
        return False

    num_blocks = len(dm.blocks)
    start_block = max(0, min(skip_first_blocks, num_blocks))
    end_block = max(start_block, num_blocks - max(0, skip_last_blocks))
    if start_block >= end_block or min_ratio >= 1.0:
        return False

    patch = getattr(dm, "patch", 2)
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

    def _diffusion_model_wrapper(executor, x, timesteps, context, *args, **kwargs):
        bstate = state["current_branch"]
        if bstate is not None and context is not None:
            h_grid = (x.shape[-2] + patch - 1) // patch
            w_grid = (x.shape[-1] + patch - 1) // patch
            bstate["h_grid"] = h_grid
            bstate["w_grid"] = w_grid
            bstate["img_len"] = h_grid * w_grid
            bstate["txt_len"] = context.shape[1]
        return executor(x, timesteps, context, *args, **kwargs)

    register_spatial_cache_hooks(model_patcher, state, _apply_model_wrapper, _diffusion_model_wrapper)

    for idx in range(start_block, end_block):
        block = dm.blocks[idx]

        def _make_patched_block(block_idx: int):
            def _patched_block(orig_fn, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None, **kwargs):
                bstate = state["current_branch"]
                if bstate is None or bstate["img_len"] <= 0:
                    return orig_fn(
                        x, vec, freqs, mask,
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=transformer_options,
                        **kwargs,
                    )

                B, total_len, D = x.shape
                txt_len = bstate["txt_len"]
                img_len = bstate["img_len"]
                h_grid = bstate["h_grid"]
                w_grid = bstate["w_grid"]
                img_start = txt_len
                img_end = txt_len + img_len
                if img_end > total_len:
                    return orig_fn(
                        x, vec, freqs, mask,
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=transformer_options,
                        **kwargs,
                    )

                ref_len = total_len - img_end

                if block_idx == start_block and bstate["select_pending"]:
                    bstate["select_pending"] = False
                    pm_key = (h_grid, w_grid, x.device)
                    if pm_key not in state["priority_cache"]:
                        state["priority_cache"][pm_key] = prepare_spatial_priority_mask(
                            priority_mask, h_grid, w_grid, x.device
                        )
                    select_active_tokens(
                        bstate,
                        x[:, img_start:img_end],
                        h_grid,
                        w_grid,
                        threshold=threshold,
                        min_ratio=min_ratio,
                        max_ratio=max_ratio,
                        warmup_steps=warmup_steps,
                        final_step_full=final_step_full,
                        extra_tokens=txt_len + ref_len,
                        cur_nag_active=bool((transformer_options or {}).get("_autoround_nag_active", False)),
                        cur_regional_active=bool((transformer_options or {}).get("_autoround_regional_active", False)),
                        priority_mask=state["priority_cache"][pm_key],
                        anchor_stride=anchor_stride,
                    )

                active_idx = bstate["active_idx"]
                cached_delta = bstate["delta_cache"].get(block_idx)

                if active_idx is None or cached_delta is None or cached_delta.shape != (B, img_len, D):
                    x_img_in = x[:, img_start:img_end].detach().clone()
                    out = orig_fn(
                        x, vec, freqs, mask,
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=transformer_options,
                        **kwargs,
                    )
                    update_full_step_cache(bstate, block_idx, out[:, img_start:img_end] - x_img_in, taylor_scale)
                    return out

                m_act = active_idx.numel()
                parts = [
                    torch.arange(0, txt_len, device=x.device, dtype=torch.long),
                    txt_len + active_idx,
                ]
                if ref_len > 0:
                    parts.append(torch.arange(img_end, total_len, device=x.device, dtype=torch.long))
                keep_idx = torch.cat(parts)

                x_sub = x.index_select(1, keep_idx).contiguous()
                x_act_in = x_sub[:, txt_len:txt_len + m_act].detach().clone()
                freqs_sub = freqs[:, :, keep_idx] if freqs is not None else None

                mask_sub = mask
                if mask is not None:
                    mask_sub = mask.index_select(-1, keep_idx)
                    if mask_sub.ndim >= 3 and mask_sub.shape[-2] == total_len:
                        mask_sub = mask_sub.index_select(-2, keep_idx)

                t0_sub = (timestep_zero_index - (img_len - m_act)) if timestep_zero_index is not None else None

                to = transformer_options if isinstance(transformer_options, dict) else {}
                had_len = "_autoround_active_img_len" in to
                orig_len = to.get("_autoround_active_img_len")
                had_idx = "_autoround_active_img_idx" in to
                orig_idx = to.get("_autoround_active_img_idx")
                to["_autoround_active_img_len"] = m_act
                to["_autoround_active_img_idx"] = active_idx
                try:
                    out_sub = orig_fn(
                        x_sub,
                        vec,
                        freqs_sub,
                        mask_sub,
                        timestep_zero_index=t0_sub,
                        transformer_options=to,
                        **kwargs,
                    )
                finally:
                    if had_len:
                        to["_autoround_active_img_len"] = orig_len
                    else:
                        to.pop("_autoround_active_img_len", None)
                    if had_idx:
                        to["_autoround_active_img_idx"] = orig_idx
                    else:
                        to.pop("_autoround_active_img_idx", None)

                delta_act = out_sub[:, txt_len:txt_len + m_act] - x_act_in
                updated_delta = update_sparse_step_cache(
                    bstate, block_idx, active_idx, delta_act, taylor_scale, taylor_decay
                )
                img_out = x[:, img_start:img_end] + updated_delta.to(x.dtype)
                if ref_len > 0:
                    return torch.cat((out_sub[:, :txt_len], img_out, out_sub[:, txt_len + m_act:]), dim=1)
                return torch.cat((out_sub[:, :txt_len], img_out), dim=1)

            return _patched_block

        install_block_patch(
            model_patcher,
            f"diffusion_model.blocks.{idx}.forward",
            block.forward,
            "cache",
            _make_patched_block(idx),
        )

    return True
