import torch
from comfy.ldm.modules.attention import optimized_attention
from ..block_patch import get_base_block_forward, install_block_patch
from .common import align_batch, apply_nag_blend, build_nag_spatial_mask, register_nag_hooks


def is_anima_model(dm) -> bool:
    blocks = getattr(dm, "blocks", None)
    if not blocks or len(blocks) == 0:
        return False
    ca = getattr(blocks[0], "cross_attn", None)
    return (
        ca is not None
        and hasattr(ca, "compute_qkv")
        and hasattr(ca, "k_proj")
        and hasattr(ca, "v_proj")
        and hasattr(ca, "k_norm")
        and hasattr(ca, "output_proj")
    )


def apply_anima_nag(
    model_patcher,
    nag_negative,
    nag_scale: float,
    nag_tau: float,
    nag_alpha: float,
    start_percent: float,
    end_percent: float,
    cfg_zero_star: bool = False,
) -> bool:
    dm = model_patcher.model.diffusion_model
    if not is_anima_model(dm):
        return False

    raw_entries = []
    for item in nag_negative:
        cond = item[0]
        meta = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
        raw_entries.append((cond, meta))
    if not raw_entries:
        return False

    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))
    patch_spatial = int(getattr(dm, "patch_spatial", 2) or 2)

    state = {
        "active": False,
        "entries": [],
        "kv_cache": {},
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["entries"] = []
        state["kv_cache"].clear()

    def _project_neg_context(neg_cond, neg_meta, device, dtype):
        with torch.no_grad():
            ctx = neg_cond.to(device=device, dtype=dtype)
            if ctx.ndim == 2:
                ctx = ctx.unsqueeze(0)
            t5_ids = neg_meta.get("t5xxl_ids", None)
            t5_weights = neg_meta.get("t5xxl_weights", None)
            if t5_ids is not None:
                if t5_ids.ndim == 1:
                    t5_ids = t5_ids.unsqueeze(0)
                t5_ids = t5_ids.to(device=device)
            if t5_weights is not None:
                if t5_weights.ndim == 1:
                    t5_weights = t5_weights.unsqueeze(0).unsqueeze(-1)
                elif t5_weights.ndim == 2:
                    t5_weights = t5_weights.unsqueeze(-1)
                t5_weights = t5_weights.to(device=device, dtype=dtype)

            if hasattr(dm, "preprocess_text_embeds"):
                ctx = dm.preprocess_text_embeds(ctx, t5_ids, t5xxl_weights=t5_weights)
            elif getattr(dm, "use_llm_adapter", False) and hasattr(dm, "llm_adapter"):
                src_mask = neg_meta.get("attention_mask", None)
                if src_mask is not None:
                    src_mask = src_mask.to(device=device)
                ctx = dm.llm_adapter(ctx, t5_ids, source_attention_mask=src_mask)
                if t5_weights is not None:
                    ctx = ctx * t5_weights
            return ctx.to(device=device, dtype=dtype)

    def _prepare_entries(x: torch.Tensor):
        h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
        h_grid = max(1, h_in // patch_spatial)
        w_grid = max(1, w_in // patch_spatial)
        t_len = int(x.shape[2]) if x.ndim == 5 else 1

        new_entries = []
        prev_entries = state["entries"]
        for idx_e, (neg_cond, neg_meta) in enumerate(raw_entries):
            cond_key = (neg_cond.data_ptr(), tuple(neg_cond.shape), x.device, x.dtype)
            prev = prev_entries[idx_e] if idx_e < len(prev_entries) else None
            if prev is not None and prev.get("cond_key") == cond_key:
                ctx_proj = prev["ctx_proj"]
            else:
                ctx_proj = _project_neg_context(neg_cond, neg_meta, x.device, x.dtype)
                state["kv_cache"].clear()

            spatial_mask = build_nag_spatial_mask(neg_meta, h_grid, w_grid, x.device)
            if spatial_mask is not None and t_len > 1:
                spatial_mask = spatial_mask.repeat(1, t_len, 1)

            new_entries.append(
                {
                    "cond_key": cond_key,
                    "ctx_proj": ctx_proj,
                    "spatial_mask": spatial_mask,
                }
            )
        state["entries"] = new_entries

    def _diffusion_model_wrapper(executor, x, *args, **kwargs):
        if state["active"]:
            _prepare_entries(x)
        return executor(x, *args, **kwargs)

    register_nag_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    for idx, block in enumerate(dm.blocks):
        attn = block.cross_attn
        key = f"diffusion_model.blocks.{idx}.cross_attn.forward"
        base_orig = get_base_block_forward(model_patcher, key, attn.forward)

        def _make_patched_forward(block_idx, mod):
            def _patched_forward(orig_fn, x, context=None, mask=None, rope_emb=None, transformer_options=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                entries = state["entries"]
                if not state["active"] or context is None or not entries:
                    if mask is not None:
                        return orig_fn(
                            x, context=context, mask=mask, rope_emb=rope_emb, transformer_options=transformer_options, **kwargs
                        )
                    return orig_fn(
                        x, context=context, rope_emb=rope_emb, transformer_options=transformer_options, **kwargs
                    )

                q, k_pos, v_pos = mod.compute_qkv(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
                q = q.transpose(1, 2)
                k_pos = k_pos.transpose(1, 2)
                v_pos = v_pos.transpose(1, 2)

                pref_attn = getattr(mod, "comfy_attention", None)
                regional_fn = transformer_options.get("_autoround_anima_regional")
                if regional_fn is not None:
                    z_pos = regional_fn(block_idx, mod, q, k_pos, v_pos, mask, transformer_options)
                else:
                    z_pos = optimized_attention(
                        q, k_pos, v_pos, mod.n_heads,
                        mask=mask, skip_reshape=True, transformer_options=transformer_options,
                        preferred_attention=pref_attn,
                    )

                B = q.shape[0]
                for idx_e, entry in enumerate(entries):
                    cache_key = (block_idx, idx_e)
                    cached = state["kv_cache"].get(cache_key)
                    if cached is None or cached[0].device != q.device or cached[0].dtype != q.dtype:
                        neg_ctx = entry["ctx_proj"].to(device=q.device, dtype=q.dtype)
                        bn = neg_ctx.shape[0]
                        k_neg = mod.k_norm(
                            mod.k_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim)
                        ).transpose(1, 2).contiguous()
                        v_neg = mod.v_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim).transpose(1, 2).contiguous()
                        cached = (k_neg, v_neg)
                        state["kv_cache"][cache_key] = cached

                    k_neg = align_batch(cached[0], B)
                    v_neg = align_batch(cached[1], B)
                    s_mask = entry["spatial_mask"]
                    active_img_idx = transformer_options.get("_autoround_active_img_idx", None)
                    if s_mask is not None and active_img_idx is not None:
                        s_mask = s_mask.index_select(1, active_img_idx)

                    if s_mask is None:
                        z_neg = optimized_attention(
                            q, k_neg, v_neg, mod.n_heads,
                            mask=None, skip_reshape=True, transformer_options=transformer_options,
                            preferred_attention=pref_attn,
                        )
                        z_pos = apply_nag_blend(z_pos, z_neg, nag_scale, nag_tau, nag_alpha, cfg_zero_star=cfg_zero_star)
                    else:
                        q_nonzero = (s_mask.amax(dim=(0, 2)) > 0).nonzero(as_tuple=False).squeeze(-1)
                        if q_nonzero.numel() > 0:
                            q_sparse = q.index_select(2, q_nonzero)
                            z_neg_sparse = optimized_attention(
                                q_sparse, k_neg, v_neg, mod.n_heads,
                                mask=None, skip_reshape=True, transformer_options=transformer_options,
                                preferred_attention=pref_attn,
                            )
                            z_pos_sparse = z_pos.index_select(1, q_nonzero)
                            z_nag_sparse = apply_nag_blend(
                                z_pos_sparse, z_neg_sparse, nag_scale, nag_tau, nag_alpha, cfg_zero_star=cfg_zero_star
                            )
                            s_q = align_batch(s_mask.index_select(1, q_nonzero), B).to(dtype=z_pos.dtype)
                            z_blended = s_q * z_nag_sparse + (1.0 - s_q) * z_pos_sparse
                            z_pos = z_pos.index_copy(1, q_nonzero, z_blended)

                return mod.output_proj(z_pos)

            return _patched_forward

        install_block_patch(model_patcher, key, base_orig, "nag", _make_patched_forward(idx, attn))

    return True
