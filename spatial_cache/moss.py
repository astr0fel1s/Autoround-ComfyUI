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


def is_moss_model(dm) -> bool:
    layers = getattr(dm, "layers", None)
    if not layers or len(layers) == 0:
        return False
    b0 = layers[0]
    return (
        hasattr(dm, "text_embedder")
        and hasattr(dm, "rope")
        and hasattr(dm, "shared_block_modulation")
        and hasattr(b0, "proj")
        and hasattr(b0, "q_norm")
        and hasattr(b0, "k_norm")
    )


def apply_moss_spatial_cache(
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
    if not is_moss_model(dm):
        return False

    num_layers = len(dm.layers)
    start_block = max(0, min(skip_first_blocks, num_layers))
    end_block = max(start_block, num_layers - max(0, skip_last_blocks))
    if start_block >= end_block or min_ratio >= 1.0:
        return False

    patch_size = getattr(dm, "patch_size", 1)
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

    def _diffusion_model_wrapper(executor, x, timestep, *args, **kwargs):
        bstate = state["current_branch"]
        context = kwargs.get("context", args[0] if len(args) > 0 else None)
        if bstate is not None and context is not None:
            h_grid = x.shape[-2] // patch_size
            w_grid = x.shape[-1] // patch_size
            bstate["h_grid"] = h_grid
            bstate["w_grid"] = w_grid
            bstate["img_len"] = h_grid * w_grid
            bstate["txt_len"] = context.shape[1]
        return executor(x, timestep, *args, **kwargs)

    register_spatial_cache_hooks(model_patcher, state, _apply_model_wrapper, _diffusion_model_wrapper)

    for idx in range(start_block, end_block):
        layer = dm.layers[idx]

        def _make_patched_layer(block_idx: int):
            def _patched_layer(orig_fn, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None, **kwargs):
                bstate = state["current_branch"]
                if bstate is None or kv_out is not None or bstate["img_len"] <= 0:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)

                B, total_len, D = x.shape
                img_len = bstate["img_len"]
                h_grid = bstate["h_grid"]
                w_grid = bstate["w_grid"]
                if img_len > total_len:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)

                tail_len = total_len - img_len
                ref_kv_len = ref_kv.shape[2] if ref_kv is not None else 0

                if block_idx == start_block and bstate["select_pending"]:
                    bstate["select_pending"] = False
                    pm_key = (h_grid, w_grid, x.device)
                    if pm_key not in state["priority_cache"]:
                        state["priority_cache"][pm_key] = prepare_spatial_priority_mask(
                            priority_mask, h_grid, w_grid, x.device
                        )
                    select_active_tokens(
                        bstate,
                        x[:, :img_len],
                        h_grid,
                        w_grid,
                        threshold=threshold,
                        min_ratio=min_ratio,
                        max_ratio=max_ratio,
                        warmup_steps=warmup_steps,
                        final_step_full=final_step_full,
                        extra_tokens=tail_len + ref_kv_len,
                        cur_nag_active=bool((transformer_options or {}).get("_autoround_nag_active", False)),
                        cur_regional_active=bool((transformer_options or {}).get("_autoround_regional_active", False)),
                        priority_mask=state["priority_cache"][pm_key],
                        anchor_stride=anchor_stride,
                    )

                active_idx = bstate["active_idx"]
                cached_delta = bstate["delta_cache"].get(block_idx)

                if active_idx is None or cached_delta is None or cached_delta.shape != (B, img_len, D):
                    x_img_in = x[:, :img_len].detach().clone()
                    out = orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)
                    update_full_step_cache(bstate, block_idx, out[:, :img_len] - x_img_in, taylor_scale)
                    return out

                m_act = active_idx.numel()
                if tail_len > 0:
                    tail_idx = torch.arange(img_len, total_len, device=x.device, dtype=torch.long)
                    keep_idx = torch.cat((active_idx, tail_idx))
                else:
                    keep_idx = active_idx

                x_sub = x.index_select(1, keep_idx).contiguous()
                x_act_in = x_sub[:, :m_act].detach().clone()
                pe_sub = pe.index_select(1, keep_idx) if pe is not None else None
                ref_sub = (ref[0] - (img_len - m_act), ref[1]) if ref is not None else None

                mask_sub = mask
                if mask is not None:
                    if ref_kv_len > 0:
                        col_idx = torch.cat(
                            (keep_idx, torch.arange(total_len, total_len + ref_kv_len, device=x.device, dtype=torch.long))
                        )
                    else:
                        col_idx = keep_idx
                    mask_sub = mask.index_select(-1, col_idx)
                    if mask_sub.ndim >= 3 and mask_sub.shape[-2] == total_len:
                        mask_sub = mask_sub.index_select(-2, keep_idx)

                to = transformer_options if isinstance(transformer_options, dict) else {}
                had_len = "_autoround_active_img_len" in to
                orig_len = to.get("_autoround_active_img_len")
                had_idx = "_autoround_active_img_idx" in to
                orig_idx = to.get("_autoround_active_img_idx")
                to["_autoround_active_img_len"] = m_act
                to["_autoround_active_img_idx"] = active_idx
                try:
                    out_sub = orig_fn(x_sub, mod, pe_sub, to, ref_sub, ref_kv, kv_out, mask_sub, **kwargs)
                finally:
                    if had_len:
                        to["_autoround_active_img_len"] = orig_len
                    else:
                        to.pop("_autoround_active_img_len", None)
                    if had_idx:
                        to["_autoround_active_img_idx"] = orig_idx
                    else:
                        to.pop("_autoround_active_img_idx", None)

                delta_act = out_sub[:, :m_act] - x_act_in
                updated_delta = update_sparse_step_cache(
                    bstate, block_idx, active_idx, delta_act, taylor_scale, taylor_decay
                )
                img_out = x[:, :img_len] + updated_delta.to(x.dtype)
                if tail_len > 0:
                    return torch.cat((img_out, out_sub[:, m_act:]), dim=1)
                return img_out

            return _patched_layer

        install_block_patch(
            model_patcher,
            f"diffusion_model.layers.{idx}.forward",
            layer.forward,
            "cache",
            _make_patched_layer(idx),
        )

    return True
