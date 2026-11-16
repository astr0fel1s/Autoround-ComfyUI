import torch
import comfy.patcher_extension
from comfy.ldm.modules.attention import optimized_attention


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


def _apply_nag_blend(z_pos: torch.Tensor, z_neg: torch.Tensor, scale: float, tau: float, alpha: float) -> torch.Tensor:
    z_p = z_pos.float()
    z_n = z_neg.float()
    z_hat = z_p * scale - z_n * (scale - 1.0)

    norm_p = torch.linalg.vector_norm(z_p, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    norm_h = torch.linalg.vector_norm(z_hat, ord=1, dim=-1, keepdim=True).clamp(min=1e-6)
    clamp_factor = torch.minimum(torch.ones_like(norm_h), (tau * norm_p) / norm_h)
    z_hat = z_hat * clamp_factor

    return (alpha * z_hat + (1.0 - alpha) * z_p).to(z_pos.dtype)


def apply_anima_nag(
    model_patcher,
    nag_negative,
    nag_scale: float,
    nag_tau: float,
    nag_alpha: float,
    start_percent: float,
    end_percent: float,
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

    def _prepare_neg_context(device, dtype):
        if state["neg_ctx_projected"] is not None:
            cached = state["neg_ctx_projected"]
            if cached.device == device and cached.dtype == dtype:
                return cached

        with torch.no_grad():
            ctx = neg_cond.to(device=device, dtype=dtype)
            if getattr(dm, "use_llm_adapter", False) and hasattr(dm, "llm_adapter"):
                t5_ids = neg_meta.get("t5xxl_ids", None)
                t5_weights = neg_meta.get("t5xxl_weights", None)
                src_mask = neg_meta.get("attention_mask", None)
                if t5_ids is not None:
                    t5_ids = t5_ids.to(device=device)
                if t5_weights is not None:
                    t5_weights = t5_weights.to(device=device)
                if src_mask is not None:
                    src_mask = src_mask.to(device=device)
                ctx = dm.llm_adapter(
                    ctx,
                    t5_ids,
                    target_attention_mask=t5_weights,
                    source_attention_mask=src_mask,
                )
            state["neg_ctx_projected"] = ctx.to(device=device, dtype=dtype)
            state["kv_cache"].clear()
            return state["neg_ctx_projected"]

    def _apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs):
        cur_sigma = float(t[0]) if hasattr(t, "__len__") else float(t)
        is_in_range = (end_sigma <= cur_sigma <= start_sigma)
        state["active"] = is_in_range
        if is_in_range:
            _prepare_neg_context(x.device, x.dtype)
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            state["active"] = False

    model_patcher.add_wrapper(comfy.patcher_extension.WrappersMP.APPLY_MODEL, _apply_model_wrapper)

    for idx, block in enumerate(dm.blocks):
        attn = block.cross_attn
        orig_forward = attn.forward

        def _make_patched_forward(block_idx, mod, orig_fn):
            def _patched_forward(x, context=None, mask=None, rope_emb=None, transformer_options={}):
                if not state["active"] or context is None:
                    return orig_fn(x, context=context, mask=mask, rope_emb=rope_emb, transformer_options=transformer_options)

                q, k_pos, v_pos = mod.compute_qkv(x, context, rope_emb=rope_emb)

                cached = state["kv_cache"].get(block_idx)
                if cached is None or cached[0].device != q.device or cached[0].dtype != q.dtype:
                    neg_ctx = state["neg_ctx_projected"].to(device=q.device, dtype=q.dtype)
                    bn = neg_ctx.shape[0]
                    k_neg = mod.k_norm(
                        mod.k_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim)
                    ).transpose(1, 2)
                    v_neg = mod.v_proj(neg_ctx).view(bn, -1, mod.n_heads, mod.head_dim).transpose(1, 2)
                    cached = (k_neg, v_neg)
                    state["kv_cache"][block_idx] = cached

                k_neg, v_neg = cached
                if k_neg.shape[0] != q.shape[0]:
                    k_neg = k_neg.expand(q.shape[0], -1, -1, -1)
                    v_neg = v_neg.expand(q.shape[0], -1, -1, -1)

                z_pos = optimized_attention(
                    q, k_pos, v_pos, mod.n_heads,
                    mask=mask, skip_reshape=True, transformer_options=transformer_options,
                )
                z_neg = optimized_attention(
                    q, k_neg, v_neg, mod.n_heads,
                    mask=None, skip_reshape=True, transformer_options=transformer_options,
                )
                z_nag = _apply_nag_blend(z_pos, z_neg, nag_scale, nag_tau, nag_alpha)
                return mod.output_proj(z_nag)

            return _patched_forward

        model_patcher.add_object_patch(
            f"diffusion_model.blocks.{idx}.cross_attn.forward",
            _make_patched_forward(idx, attn, orig_forward),
        )

    return True
