import torch
from comfy.ldm.modules.attention import optimized_attention
from .common import align_batch, apply_nag_blend, register_nag_hooks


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

    neg_cond = nag_negative[0][0]
    neg_meta = nag_negative[0][1] if len(nag_negative[0]) > 1 and isinstance(nag_negative[0][1], dict) else {}

    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))

    state = {
        "active": False,
        "neg_ctx_projected": None,
        "kv_cache": {},
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["neg_ctx_projected"] = None
        state["kv_cache"].clear()

    def _prepare_neg_context(device, dtype):
        cached = state["neg_ctx_projected"]
        if cached is not None and cached.device == device and cached.dtype == dtype:
            return cached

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
            state["neg_ctx_projected"] = ctx.to(device=device, dtype=dtype)
            state["kv_cache"].clear()
            return state["neg_ctx_projected"]

    def _diffusion_model_wrapper(executor, x, *args, **kwargs):
        if state["active"]:
            _prepare_neg_context(x.device, x.dtype)
        return executor(x, *args, **kwargs)

    register_nag_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    for idx, block in enumerate(dm.blocks):
        attn = block.cross_attn
        orig_forward = getattr(attn.forward, "_autoround_nag_orig", attn.forward)

        def _make_patched_forward(block_idx, mod, orig_fn):
            def _patched_forward(x, context=None, mask=None, rope_emb=None, transformer_options=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                if not state["active"] or context is None or state["neg_ctx_projected"] is None:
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

                cached = state["kv_cache"].get(block_idx)
                if cached is None or cached[0].device != q.device or cached[0].dtype != q.dtype:
                    neg_ctx = state["neg_ctx_projected"].to(device=q.device, dtype=q.dtype)
                    bn = neg_ctx.shape[0]
                    k_neg = mod.k_norm(
                        mod.k_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim)
                    ).transpose(1, 2).contiguous()
                    v_neg = mod.v_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim).transpose(1, 2).contiguous()
                    cached = (k_neg, v_neg)
                    state["kv_cache"][block_idx] = cached

                k_neg = align_batch(cached[0], q.shape[0])
                v_neg = align_batch(cached[1], q.shape[0])

                pref_attn = getattr(mod, "comfy_attention", None)
                z_pos = optimized_attention(
                    q, k_pos, v_pos, mod.n_heads,
                    mask=mask, skip_reshape=True, transformer_options=transformer_options,
                    preferred_attention=pref_attn,
                )
                z_neg = optimized_attention(
                    q, k_neg, v_neg, mod.n_heads,
                    mask=None, skip_reshape=True, transformer_options=transformer_options,
                    preferred_attention=pref_attn,
                )
                z_nag = apply_nag_blend(z_pos, z_neg, nag_scale, nag_tau, nag_alpha, cfg_zero_star=cfg_zero_star)
                return mod.output_proj(z_nag)

            _patched_forward._autoround_nag_orig = orig_fn
            return _patched_forward

        model_patcher.add_object_patch(
            f"diffusion_model.blocks.{idx}.cross_attn.forward",
            _make_patched_forward(idx, attn, orig_forward),
        )

    return True
