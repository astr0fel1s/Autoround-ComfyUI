import torch
import comfy.model_management
import comfy.ops
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.moss_image.model import (
    modulate,
    residual,
    rope_split_half,
)
from ..backends.fused_ops import (
    moss_fused_norm_qkv,
    moss_fused_res_norm_ffn_up_gate,
    rms_norm_rope_split_half,
)
from ..block_patch import install_block_patch
from .common import align_batch, apply_nag_blend, build_nag_spatial_mask, register_nag_hooks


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


def _moss_qk_rope_bhsd(blk, q, k, v, pe, B: int, seq_len: int, heads: int):
    q_v = q.view(B, seq_len, heads, -1)
    k_v = k.view(B, seq_len, heads, -1)
    v_v = v.view(B, seq_len, heads, -1)
    q_scale, _, q_stream = comfy.ops.cast_bias_weight(blk.q_norm, q_v, offloadable=True)
    k_scale, _, k_stream = comfy.ops.cast_bias_weight(blk.k_norm, k_v, offloadable=True)
    try:
        return rms_norm_rope_split_half(
            q_v, k_v, pe, q_scale, k_scale,
            eps=blk.q_norm.eps, output_bhsd=True, v=v_v,
        )
    finally:
        comfy.ops.uncast_bias_weight(blk.q_norm, q_scale, None, q_stream)
        comfy.ops.uncast_bias_weight(blk.k_norm, k_scale, None, k_stream)


def _normalize_context_bias(bias: torch.Tensor | None, neg_len: int, device, dtype) -> torch.Tensor | None:
    if bias is None:
        return None
    b = bias.to(device=device, dtype=dtype)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    elif b.ndim > 2:
        b = b.reshape(b.shape[0], -1)
    if b.shape[-1] < neg_len:
        b = torch.nn.functional.pad(b, (0, neg_len - b.shape[-1]))
    elif b.shape[-1] > neg_len:
        b = b[:, :neg_len]
    return b


def _build_neg_img_mask(
    pos_mask: torch.Tensor | None,
    neg_bias: torch.Tensor | None,
    active_img_len: int,
    pos_txt_len: int,
    neg_len: int,
    ref_len: int,
    B: int,
    device,
    dtype,
    query_idx: torch.Tensor | None = None,
) -> torch.Tensor | None:
    if pos_mask is None and neg_bias is None:
        return None

    if pos_mask is not None:
        pm = pos_mask.to(device=device, dtype=dtype)
        if query_idx is not None and pm.ndim >= 3 and pm.shape[-2] > 1:
            pm = pm.index_select(-2, query_idx)
        img_cols = pm[..., :active_img_len]
        tail_start = active_img_len + pos_txt_len
        ref_cols = pm[..., tail_start:] if tail_start < pm.shape[-1] else None

        if neg_bias is not None:
            nb = align_batch(neg_bias, pm.shape[0]).to(device=device, dtype=dtype)
            txt_cols = nb[:, None, None, :] if pm.ndim == 4 else nb[:, None, :]
            if pm.ndim == 4 and txt_cols.shape[1] != pm.shape[1]:
                txt_cols = txt_cols.expand(pm.shape[0], pm.shape[1], pm.shape[2], neg_len)
            elif pm.ndim == 3 and txt_cols.shape[1] != pm.shape[1]:
                txt_cols = txt_cols.expand(pm.shape[0], pm.shape[1], neg_len)
            elif pm.ndim == 4 and txt_cols.shape[2] != pm.shape[2]:
                txt_cols = txt_cols.expand(pm.shape[0], pm.shape[1], pm.shape[2], neg_len)
        else:
            txt_shape = list(pm.shape[:-1]) + [neg_len]
            txt_cols = torch.zeros(txt_shape, device=device, dtype=dtype)

        parts = [img_cols, txt_cols]
        if ref_cols is not None and ref_cols.shape[-1] > 0:
            parts.append(ref_cols)
        return torch.cat(parts, dim=-1)

    # pos_mask is None, neg_bias is not None -> pad image cols on left and ref cols on right
    nb = align_batch(neg_bias, B).to(device=device, dtype=dtype)
    return torch.nn.functional.pad(nb, (active_img_len, ref_len))[:, None, None]


def apply_moss_nag(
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
    if not is_moss_model(dm):
        return False

    raw_entries = []
    for cond_t, cond_d in nag_negative:
        c = cond_t.unsqueeze(0) if cond_t.ndim == 2 else cond_t
        raw_entries.append((c, cond_d or {}))
    if not raw_entries:
        return False

    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))
    patch_size = getattr(dm, "patch_size", 1)

    state = {
        "active": False,
        "img_len": 0,
        "pos_txt_len": 0,
        "entries": [],
        "cur_txt_negs": [],
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["entries"] = []
        state["cur_txt_negs"] = []

    def _diffusion_model_wrapper(executor, x, timestep, *args, **kwargs):
        context = kwargs.get("context", args[0] if len(args) > 0 else None)
        transformer_options = kwargs.get("transformer_options", args[1] if len(args) > 1 else None)
        if transformer_options is None:
            transformer_options = {}
        if state["active"] and context is not None:
            _, _, H, W = x.shape
            h_grid = H // patch_size
            w_grid = W // patch_size
            pos_txt_len = context.shape[1]
            refs = kwargs.get("ref_latents", [])
            ref_kv = kwargs.get("ref_kv", None)
            ref_method = kwargs.get("ref_latents_method", None)
            f_offset = (
                -pos_txt_len
                if (len(refs) > 0 or ref_kv is not None) and ref_method != "index_timestep_zero_text_start"
                else 0
            )

            state["img_len"] = h_grid * w_grid
            state["pos_txt_len"] = pos_txt_len

            new_entries = []
            prev_entries = state["entries"]
            for idx_e, (neg_cond, cond_dict) in enumerate(raw_entries):
                neg_len = neg_cond.shape[1]
                neg_f_offset = (pos_txt_len + f_offset) - neg_len
                raw_bias = cond_dict.get("context_attention_bias", None)
                bias_key = (
                    (raw_bias.data_ptr(), tuple(raw_bias.shape))
                    if isinstance(raw_bias, torch.Tensor)
                    else None
                )
                cache_key = (neg_len, neg_f_offset, bias_key, x.device, x.dtype)

                prev_e = prev_entries[idx_e] if idx_e < len(prev_entries) else None
                if prev_e is not None and prev_e["cache_key"] == cache_key:
                    txt_neg = prev_e["txt_neg"]
                    pe_neg = prev_e["pe_neg"]
                    neg_bias = prev_e["neg_bias"]
                else:
                    neg_bias = _normalize_context_bias(raw_bias, neg_len, x.device, x.dtype)
                    neg_text_mask = neg_bias[:, None, None] if neg_bias is not None else None
                    with torch.no_grad():
                        pe_neg = dm.rope(0, 0, neg_len, x.device, transformer_options, f_offset=neg_f_offset)
                        txt_neg = dm.text_embedder(
                            neg_cond.to(device=x.device, dtype=x.dtype),
                            pe_neg,
                            transformer_options,
                            neg_text_mask,
                        )
                spatial_mask = build_nag_spatial_mask(cond_dict, h_grid, w_grid, x.device)
                new_entries.append(
                    {
                        "cache_key": cache_key,
                        "txt_neg": txt_neg,
                        "pe_neg": pe_neg,
                        "neg_bias": neg_bias,
                        "spatial_mask": spatial_mask,
                    }
                )
            state["entries"] = new_entries

        state["cur_txt_negs"] = [None] * len(state["entries"])
        try:
            return executor(x, timestep, *args, **kwargs)
        finally:
            state["cur_txt_negs"] = []

    register_nag_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    num_layers = len(dm.layers)
    for idx, block in enumerate(dm.layers):
        is_last = idx == (num_layers - 1)

        def _make_patched_block(blk, is_last_layer):
            def _patched_block(orig_fn, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                entries = state["entries"]
                if not state["active"] or kv_out is not None or not entries:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)

                B = x.shape[0]
                img_len = transformer_options.get("_autoround_active_img_len", state["img_len"])
                active_img_idx = transformer_options.get("_autoround_active_img_idx", None)
                pos_txt_len = state["pos_txt_len"]
                heads = blk.num_heads

                # 1. Positive path prep (mirrors moss_image/model.py; fused norm+quant when ref is None)
                qkv = (
                    moss_fused_norm_qkv(blk, x, mod)
                    if (ref is None and not comfy.model_management.in_training)
                    else None
                )
                if qkv is not None:
                    q, k, v = qkv
                else:
                    y = modulate(x, blk.norm1, mod, 0, ref)
                    if blk.fused_qkv:
                        q, k, v = blk.proj["qkv"](y).chunk(3, dim=-1)
                    else:
                        q, k, v = blk.proj["q"](y), blk.proj["k"](y), blk.proj["v"](y)
                    del y

                regional_fn = transformer_options.get("_autoround_moss_regional")
                use_bhsd = (
                    ref_kv is None
                    and x.is_cuda
                    and not comfy.model_management.in_training
                    and blk.q_norm.eps == blk.k_norm.eps
                )
                if use_bhsd:
                    q_pos, k_pos_bhsd, v_pos_bhsd = _moss_qk_rope_bhsd(blk, q, k, v, pe, B, x.shape[1], heads)
                    del q, k, v
                    if regional_fn is not None:
                        z_pos = regional_fn(
                            blk,
                            is_last_layer,
                            x.shape[1],
                            img_len,
                            active_img_idx,
                            mod,
                            q_pos,
                            k_pos_bhsd,
                            v_pos_bhsd,
                            mask,
                            True,
                            transformer_options,
                        )
                    else:
                        z_pos = optimized_attention(
                            AttentionTensorContainer(q_pos),
                            AttentionTensorContainer(k_pos_bhsd),
                            AttentionTensorContainer(v_pos_bhsd),
                            heads,
                            mask=mask,
                            skip_reshape=True,
                            transformer_options=transformer_options,
                            preferred_attention=blk.comfy_attention,
                        )
                else:
                    q_v = q.view(B, x.shape[1], heads, -1)
                    k_v = k.view(B, x.shape[1], heads, -1)
                    q_roped = rope_split_half(blk.q_norm(q_v), pe).flatten(2)
                    k_roped = rope_split_half(blk.k_norm(k_v), pe).flatten(2)
                    del q, k, q_v, k_v

                    if ref_kv is not None:
                        k_pos = torch.cat((k_roped, ref_kv[:, 0]), dim=1)
                        v_pos = torch.cat((v, ref_kv[:, 1]), dim=1)
                    else:
                        k_pos, v_pos = k_roped, v

                    if regional_fn is not None:
                        z_pos = regional_fn(
                            blk,
                            is_last_layer,
                            x.shape[1],
                            img_len,
                            active_img_idx,
                            mod,
                            q_roped,
                            k_pos,
                            v_pos,
                            mask,
                            False,
                            transformer_options,
                        )
                    else:
                        z_pos = optimized_attention(
                            AttentionTensorContainer(q_roped),
                            AttentionTensorContainer(k_pos),
                            AttentionTensorContainer(v_pos),
                            heads,
                            mask=mask,
                            transformer_options=transformer_options,
                            preferred_attention=blk.comfy_attention,
                        )
                    del k_pos, v_pos

                has_inline_ref = x.shape[1] > (img_len + pos_txt_len)
                ref_len = (
                    ref_kv.shape[2]
                    if ref_kv is not None
                    else (x.shape[1] - (img_len + pos_txt_len) if has_inline_ref else 0)
                )

                # 2. Negative text-only path(s) (supporting ConditioningCombine + regional masks + edit bias)
                for idx_e, entry in enumerate(entries):
                    txt_neg = state["cur_txt_negs"][idx_e]
                    if txt_neg is None:
                        txt_neg = align_batch(entry["txt_neg"], B)

                    qkv_neg = (
                        moss_fused_norm_qkv(blk, txt_neg, mod)
                        if not comfy.model_management.in_training
                        else None
                    )
                    if qkv_neg is not None:
                        q_neg, k_neg, v_neg = qkv_neg
                    else:
                        y_neg = modulate(txt_neg, blk.norm1, mod, 0, None)
                        if blk.fused_qkv:
                            q_neg, k_neg, v_neg = blk.proj["qkv"](y_neg).chunk(3, dim=-1)
                        else:
                            q_neg, k_neg, v_neg = blk.proj["q"](y_neg), blk.proj["k"](y_neg), blk.proj["v"](y_neg)
                        del y_neg

                    neg_len = k_neg.shape[1]
                    neg_bias = entry["neg_bias"]
                    if use_bhsd:
                        q_neg_bhsd, k_neg_bhsd, v_neg_bhsd = _moss_qk_rope_bhsd(
                            blk, q_neg, k_neg, v_neg, entry["pe_neg"], B, neg_len, heads
                        )
                        del q_neg, k_neg, v_neg
                        if not is_last_layer:
                            neg_txt_mask = align_batch(neg_bias, B)[:, None, None] if neg_bias is not None else None
                            z_neg_txt = optimized_attention(
                                AttentionTensorContainer(q_neg_bhsd),
                                AttentionTensorContainer(k_neg_bhsd),
                                AttentionTensorContainer(v_neg_bhsd),
                                heads,
                                mask=neg_txt_mask,
                                skip_reshape=True,
                                transformer_options=transformer_options,
                                preferred_attention=blk.comfy_attention,
                            )
                            del q_neg_bhsd
                            txt_neg = residual(txt_neg, blk.proj["o"](z_neg_txt), mod, 2, None)
                            del z_neg_txt
                            y_neg_ffn = modulate(txt_neg, blk.norm2, mod, 3, None)
                            y_neg_ffn = blk.proj["ffn_up_gate"](y_neg_ffn)
                            txt_neg = comfy.ops.linear_input_act(
                                blk.proj["ffn_down"],
                                y_neg_ffn,
                                "situ",
                                residual=txt_neg,
                                residual_scale=mod[5],
                                _residual_inplace=True,
                            )
                            del y_neg_ffn
                            state["cur_txt_negs"][idx_e] = txt_neg
                        else:
                            del q_neg_bhsd
                        del txt_neg

                        if has_inline_ref:
                            ref_start = img_len + pos_txt_len
                            k_neg_full = torch.cat((k_pos_bhsd[:, :, :img_len], k_neg_bhsd, k_pos_bhsd[:, :, ref_start:]), dim=2)
                            v_neg_full = torch.cat((v_pos_bhsd[:, :, :img_len], v_neg_bhsd, v_pos_bhsd[:, :, ref_start:]), dim=2)
                        else:
                            k_neg_full = torch.cat((k_pos_bhsd[:, :, :img_len], k_neg_bhsd), dim=2)
                            v_neg_full = torch.cat((v_pos_bhsd[:, :, :img_len], v_neg_bhsd), dim=2)
                        del k_neg_bhsd, v_neg_bhsd
                    else:
                        k_neg = rope_split_half(
                            blk.k_norm(k_neg.view(B, neg_len, heads, -1)),
                            entry["pe_neg"],
                        ).flatten(2)

                        if not is_last_layer:
                            q_neg = rope_split_half(
                                blk.q_norm(q_neg.view(B, neg_len, heads, -1)),
                                entry["pe_neg"],
                            ).flatten(2)
                            neg_txt_mask = align_batch(neg_bias, B)[:, None, None] if neg_bias is not None else None
                            z_neg_txt = optimized_attention(
                                AttentionTensorContainer(q_neg),
                                AttentionTensorContainer(k_neg),
                                AttentionTensorContainer(v_neg),
                                heads,
                                mask=neg_txt_mask,
                                transformer_options=transformer_options,
                                preferred_attention=blk.comfy_attention,
                            )
                            del q_neg
                            txt_neg = residual(txt_neg, blk.proj["o"](z_neg_txt), mod, 2, None)
                            del z_neg_txt
                            y_neg_ffn = modulate(txt_neg, blk.norm2, mod, 3, None)
                            y_neg_ffn = blk.proj["ffn_up_gate"](y_neg_ffn)
                            if not comfy.model_management.in_training:
                                txt_neg = comfy.ops.linear_input_act(
                                    blk.proj["ffn_down"],
                                    y_neg_ffn,
                                    "situ",
                                    residual=txt_neg,
                                    residual_scale=mod[5],
                                    _residual_inplace=True,
                                )
                            else:
                                txt_neg = residual(
                                    txt_neg,
                                    comfy.ops.linear_input_act(blk.proj["ffn_down"], y_neg_ffn, "situ"),
                                    mod,
                                    5,
                                    None,
                                )
                            del y_neg_ffn
                            state["cur_txt_negs"][idx_e] = txt_neg
                        else:
                            del q_neg
                        del txt_neg

                        # Replace positive text tokens with negative ones (preserving active image + any ref tokens)
                        if ref_kv is not None:
                            k_neg_full = torch.cat((k_roped[:, :img_len], k_neg, ref_kv[:, 0]), dim=1)
                            v_neg_full = torch.cat((v[:, :img_len], v_neg, ref_kv[:, 1]), dim=1)
                        elif has_inline_ref:
                            ref_start = img_len + pos_txt_len
                            k_neg_full = torch.cat((k_roped[:, :img_len], k_neg, k_roped[:, ref_start:]), dim=1)
                            v_neg_full = torch.cat((v[:, :img_len], v_neg, v[:, ref_start:]), dim=1)
                        else:
                            k_neg_full = torch.cat((k_roped[:, :img_len], k_neg), dim=1)
                            v_neg_full = torch.cat((v[:, :img_len], v_neg), dim=1)
                        del k_neg, v_neg

                    s_mask = entry["spatial_mask"]
                    if s_mask is None:
                        neg_img_mask = _build_neg_img_mask(
                            mask, neg_bias, img_len, pos_txt_len, neg_len, ref_len, B, x.device, x.dtype
                        )
                        q_img = q_pos[:, :, :img_len].contiguous() if use_bhsd else q_roped[:, :img_len]
                        z_neg_img = optimized_attention(
                            AttentionTensorContainer(q_img),
                            AttentionTensorContainer(k_neg_full),
                            AttentionTensorContainer(v_neg_full),
                            heads,
                            mask=neg_img_mask,
                            transformer_options=transformer_options,
                            preferred_attention=blk.comfy_attention,
                            **({"skip_reshape": True} if use_bhsd else {}),
                        )
                        z_pos[:, :img_len] = apply_nag_blend(
                            z_pos[:, :img_len],
                            z_neg_img,
                            nag_scale,
                            nag_tau,
                            nag_alpha,
                            cfg_zero_star=cfg_zero_star,
                        )
                        del q_img, z_neg_img, neg_img_mask
                    else:
                        s_cur = s_mask.index_select(1, active_img_idx) if active_img_idx is not None else s_mask
                        q_nonzero = (s_cur.amax(dim=(0, 2)) > 0).nonzero(as_tuple=False).squeeze(-1)
                        if q_nonzero.numel() > 0:
                            q_sparse = (
                                q_pos[:, :, :img_len].index_select(2, q_nonzero)
                                if use_bhsd
                                else q_roped[:, :img_len].index_select(1, q_nonzero)
                            )
                            neg_img_mask = _build_neg_img_mask(
                                mask,
                                neg_bias,
                                img_len,
                                pos_txt_len,
                                neg_len,
                                ref_len,
                                B,
                                x.device,
                                x.dtype,
                                query_idx=q_nonzero,
                            )
                            z_neg_sparse = optimized_attention(
                                AttentionTensorContainer(q_sparse),
                                AttentionTensorContainer(k_neg_full),
                                AttentionTensorContainer(v_neg_full),
                                heads,
                                mask=neg_img_mask,
                                transformer_options=transformer_options,
                                preferred_attention=blk.comfy_attention,
                                **({"skip_reshape": True} if use_bhsd else {}),
                            )
                            z_pos_sparse = z_pos[:, :img_len].index_select(1, q_nonzero)
                            s_sparse = align_batch(s_cur.index_select(1, q_nonzero), B)
                            blended = apply_nag_blend(
                                z_pos_sparse,
                                z_neg_sparse,
                                nag_scale,
                                nag_tau,
                                nag_alpha,
                                cfg_zero_star=cfg_zero_star,
                                spatial_mask=s_sparse,
                            )
                            z_pos[:, :img_len].index_copy_(1, q_nonzero, blended)
                            del q_sparse, neg_img_mask, z_neg_sparse, z_pos_sparse, s_sparse, blended
                    del k_neg_full, v_neg_full

                if use_bhsd:
                    del q_pos, k_pos_bhsd, v_pos_bhsd
                else:
                    del q_roped, k_roped, v

                proj_o_out = blk.proj["o"](z_pos)
                del z_pos
                res_ffn = (
                    moss_fused_res_norm_ffn_up_gate(blk, x, proj_o_out, mod)
                    if (ref is None and not comfy.model_management.in_training)
                    else None
                )
                if res_ffn is not None:
                    x, y = res_ffn
                    del proj_o_out
                else:
                    x = residual(x, proj_o_out, mod, 2, ref)
                    del proj_o_out
                    y = modulate(x, blk.norm2, mod, 3, ref)
                    y = blk.proj["ffn_up_gate"](y)
                if ref is None and not comfy.model_management.in_training:
                    return comfy.ops.linear_input_act(
                        blk.proj["ffn_down"],
                        y,
                        "situ",
                        residual=x,
                        residual_scale=mod[5],
                        _residual_inplace=True,
                    )
                return residual(x, comfy.ops.linear_input_act(blk.proj["ffn_down"], y, "situ"), mod, 5, ref)

            return _patched_block

        install_block_patch(
            model_patcher,
            f"diffusion_model.layers.{idx}.forward",
            block.forward,
            "nag",
            _make_patched_block(block, is_last),
        )

    return True
