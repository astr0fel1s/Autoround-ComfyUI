"""Regional positive cross/joint-attention masking for Anima and MOSS Image."""

from __future__ import annotations

import math
from typing import Optional

import comfy.model_management
import comfy.ops
import comfy.patcher_extension
import torch
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.moss_image.model import modulate, residual, rope_split_half

from ..backends.fused_ops import (
    moss_fused_norm_qkv,
    moss_fused_res_norm_ffn_up_gate,
    rms_norm_rope_split_half,
)
from ..block_patch import get_base_block_forward, install_block_patch
from ..nag.anima import is_anima_model
from ..nag.common import align_batch, build_nag_spatial_mask, extract_cur_sigma
from ..nag.moss import _moss_qk_rope_bhsd, is_moss_model

_MASK_OUT_BIAS = -1e4


def _merge_attn_masks(base_mask: Optional[torch.Tensor], extra_bias: torch.Tensor, total_kv_len: int) -> torch.Tensor:
    """Merge an optional incoming attention mask with an additive ``(B, 1, L_q, total_kv_len)`` bias."""
    if base_mask is None:
        return extra_bias
    bm = base_mask.to(device=extra_bias.device, dtype=extra_bias.dtype)
    if bm.dtype == torch.bool:
        bm = torch.where(bm, torch.zeros((), device=bm.device, dtype=extra_bias.dtype), torch.full((), _MASK_OUT_BIAS, device=bm.device, dtype=extra_bias.dtype))
    while bm.ndim < 4:
        bm = bm.unsqueeze(1)
    if bm.shape[-1] < total_kv_len:
        bm = torch.nn.functional.pad(bm, (0, total_kv_len - bm.shape[-1]), value=0.0)
    elif bm.shape[-1] > total_kv_len:
        bm = bm[..., :total_kv_len]
    return bm + extra_bias


def build_regional_attn_bias(
    masks: list[torch.Tensor],
    strengths: list[float],
    global_len: int,
    reg_lens: list[int],
    *,
    global_suppress: float = 0.0,
    mask_mode: str = "soft_log",
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
) -> torch.Tensor:
    """Build ``(B, 1, L_q, global_len + sum(reg_lens))`` additive bias for regional positive xattn."""
    if not masks or not reg_lens:
        raise ValueError("build_regional_attn_bias requires at least one mask and reg_len")

    l_q = masks[0].shape[1]
    total_kv = global_len + sum(reg_lens)
    bias = torch.zeros((batch_size, 1, l_q, total_kv), device=device, dtype=dtype)

    union_mask: Optional[torch.Tensor] = None
    col = global_len
    for m_raw, r_len, st in zip(masks, reg_lens, strengths):
        m = align_batch(m_raw, batch_size).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        # m shape: (B, L_q, 1) -> (B, 1, L_q, 1)
        m_4d = m.unsqueeze(1)
        if union_mask is None:
            union_mask = m_4d
        else:
            union_mask = torch.maximum(union_mask, m_4d)

        st_f = max(0.0, float(st))
        if mask_mode == "hard":
            active = m_4d > 0.5
            in_val = math.log(max(st_f, 1e-4)) if abs(st_f - 1.0) > 1e-6 else 0.0
            r_bias = torch.where(
                active,
                torch.full_like(m_4d, in_val),
                torch.full_like(m_4d, _MASK_OUT_BIAS),
            )
        else:
            m_eff = (m_4d * st_f).clamp(0.0, 50.0)
            active = m_4d > 1e-4
            log_val = torch.log(m_eff.clamp(min=1e-4)).clamp(-12.0, 4.0)
            r_bias = torch.where(active, log_val, torch.full_like(m_4d, _MASK_OUT_BIAS))

        bias[:, :, :, col : col + r_len] = r_bias.to(dtype=dtype).expand(batch_size, 1, l_q, r_len)
        col += r_len

    if global_suppress > 0.0 and global_len > 0 and union_mask is not None:
        sup = (-float(global_suppress) * union_mask).to(dtype=dtype)
        bias[:, :, :, :global_len] = sup.expand(batch_size, 1, l_q, global_len)

    return bias


def _project_anima_context(dm, cond: torch.Tensor, meta: dict, device, dtype) -> torch.Tensor:
    with torch.no_grad():
        ctx = cond.to(device=device, dtype=dtype)
        if ctx.ndim == 2:
            ctx = ctx.unsqueeze(0)
        t5_ids = meta.get("t5xxl_ids", None)
        t5_weights = meta.get("t5xxl_weights", None)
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
            src_mask = meta.get("attention_mask", None)
            if src_mask is not None:
                src_mask = src_mask.to(device=device)
            ctx = dm.llm_adapter(ctx, t5_ids, source_attention_mask=src_mask)
            if t5_weights is not None:
                ctx = ctx * t5_weights
        return ctx.to(device=device, dtype=dtype)


def _register_regional_hooks(
    model_patcher,
    state: dict,
    start_sigma: float,
    end_sigma: float,
    diffusion_model_wrapper,
    clear_cache,
):
    def _apply_model_wrapper(
        executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs
    ):
        cur_sigma = extract_cur_sigma(t)
        state["active"] = (end_sigma - 1e-5) <= cur_sigma <= (start_sigma + 1e-5)
        to = dict(transformer_options) if isinstance(transformer_options, dict) else {}
        had_reg_flag = "_autoround_regional_active" in to
        prev_reg_flag = to.get("_autoround_regional_active")
        to["_autoround_regional_active"] = bool(state["active"])
        try:
            return executor(x, t, c_concat, c_crossattn, control, to, **kwargs)
        finally:
            state["active"] = False
            if had_reg_flag:
                to["_autoround_regional_active"] = prev_reg_flag
            else:
                to.pop("_autoround_regional_active", None)

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL, "autoround_regional", _apply_model_wrapper
    )
    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "autoround_regional", diffusion_model_wrapper
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_regional", clear_cache
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_regional", clear_cache
    )


def _apply_anima_regional_xattn(
    model_patcher,
    regional_cond,
    strength: float,
    start_percent: float,
    end_percent: float,
    global_suppress: float,
    mask_mode: str,
) -> bool:
    dm = model_patcher.model.diffusion_model
    if not is_anima_model(dm):
        return False

    raw_entries = []
    for item in regional_cond:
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
        "bias_cache": {},
        "grid_hw": (0, 0),
        "t_len": 1,
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["entries"] = []
        state["kv_cache"].clear()
        state["bias_cache"].clear()

    def _prepare_entries(x: torch.Tensor):
        h_in, w_in = int(x.shape[-2]), int(x.shape[-1])
        h_grid = max(1, h_in // patch_spatial)
        w_grid = max(1, w_in // patch_spatial)
        t_len = int(x.shape[2]) if x.ndim == 5 else 1
        state["grid_hw"] = (h_grid, w_grid)
        state["t_len"] = t_len

        new_entries = []
        prev_entries = state["entries"]
        for idx_e, (cond, meta) in enumerate(raw_entries):
            spatial_mask = build_nag_spatial_mask(meta, h_grid, w_grid, x.device)
            if spatial_mask is None:
                continue
            if t_len > 1:
                spatial_mask = spatial_mask.repeat(1, t_len, 1)

            prev = prev_entries[idx_e] if idx_e < len(prev_entries) else None
            cond_key = (cond.data_ptr(), tuple(cond.shape), x.device, x.dtype)
            if prev is not None and prev.get("cond_key") == cond_key:
                ctx_proj = prev["ctx_proj"]
            else:
                ctx_proj = _project_anima_context(dm, cond, meta, x.device, x.dtype)
                state["kv_cache"].clear()

            new_entries.append(
                {
                    "cond_key": cond_key,
                    "ctx_proj": ctx_proj,
                    "spatial_mask": spatial_mask,
                    "strength": float(strength),
                }
            )
        state["entries"] = new_entries
        state["bias_cache"].clear()

    def _get_block_reg_kv(block_idx: int, mod, B: int, device, dtype):
        entries = state["entries"]
        cached = state["kv_cache"].get(block_idx)
        if cached is None or cached[0].device != device or cached[0].dtype != dtype:
            k_list = []
            v_list = []
            reg_lens = []
            with torch.no_grad():
                for e in entries:
                    ctx = e["ctx_proj"].to(device=device, dtype=dtype)
                    bn = ctx.shape[0]
                    k_r = mod.k_norm(
                        mod.k_proj(ctx).view(bn, -1, mod.n_heads, mod.head_dim)
                    ).transpose(1, 2).contiguous()
                    v_r = mod.v_proj(ctx).view(bn, -1, mod.n_heads, mod.head_dim).transpose(1, 2).contiguous()
                    k_list.append(k_r)
                    v_list.append(v_r)
                    reg_lens.append(k_r.shape[2])
            k_cat = torch.cat(k_list, dim=2)
            v_cat = torch.cat(v_list, dim=2)
            cached = (k_cat, v_cat, reg_lens)
            state["kv_cache"][block_idx] = cached
        return align_batch(cached[0], B), align_batch(cached[1], B), cached[2]

    def _compute_regional_pos_z(
        block_idx: int,
        mod,
        q_bhsd: torch.Tensor,
        k_pos_bhsd: torch.Tensor,
        v_pos_bhsd: torch.Tensor,
        mask: Optional[torch.Tensor],
        transformer_options: dict,
    ) -> torch.Tensor:
        B = q_bhsd.shape[0]
        k_reg, v_reg, reg_lens = _get_block_reg_kv(block_idx, mod, B, q_bhsd.device, q_bhsd.dtype)
        global_len = k_pos_bhsd.shape[2]
        active_img_idx = transformer_options.get("_autoround_active_img_idx", None)

        entries = state["entries"]
        if active_img_idx is not None:
            s_masks = [e["spatial_mask"].index_select(1, active_img_idx) for e in entries]
            reg_bias = build_regional_attn_bias(
                s_masks,
                [e["strength"] for e in entries],
                global_len=global_len,
                reg_lens=reg_lens,
                global_suppress=global_suppress,
                mask_mode=mask_mode,
                device=q_bhsd.device,
                dtype=q_bhsd.dtype,
                batch_size=B,
            )
        else:
            bias_key = (B, global_len, tuple(reg_lens), q_bhsd.shape[2], q_bhsd.device, q_bhsd.dtype)
            reg_bias = state["bias_cache"].get(bias_key)
            if reg_bias is None:
                reg_bias = build_regional_attn_bias(
                    [e["spatial_mask"] for e in entries],
                    [e["strength"] for e in entries],
                    global_len=global_len,
                    reg_lens=reg_lens,
                    global_suppress=global_suppress,
                    mask_mode=mask_mode,
                    device=q_bhsd.device,
                    dtype=q_bhsd.dtype,
                    batch_size=B,
                )
                state["bias_cache"][bias_key] = reg_bias

        k_all = torch.cat([k_pos_bhsd, k_reg], dim=2)
        v_all = torch.cat([v_pos_bhsd, v_reg], dim=2)
        combined_mask = _merge_attn_masks(mask, reg_bias, k_all.shape[2])
        pref_attn = getattr(mod, "comfy_attention", None)
        return optimized_attention(
            q_bhsd,
            k_all,
            v_all,
            mod.n_heads,
            mask=combined_mask,
            skip_reshape=True,
            transformer_options=transformer_options,
            preferred_attention=pref_attn,
        )

    def _diffusion_model_wrapper(executor, x, *args, **kwargs):
        if state["active"]:
            _prepare_entries(x)
        to = kwargs.get("transformer_options", None)
        if not isinstance(to, dict):
            to = {}
            kwargs["transformer_options"] = to
        had_reg = "_autoround_anima_regional" in to
        prev_reg = to.get("_autoround_anima_regional")
        if state["active"] and state["entries"]:
            to["_autoround_anima_regional"] = _compute_regional_pos_z
        try:
            return executor(x, *args, **kwargs)
        finally:
            if had_reg:
                to["_autoround_anima_regional"] = prev_reg
            else:
                to.pop("_autoround_anima_regional", None)

    _register_regional_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    for idx, block in enumerate(dm.blocks):
        attn = block.cross_attn
        key = f"diffusion_model.blocks.{idx}.cross_attn.forward"
        base_orig = get_base_block_forward(model_patcher, key, attn.forward)

        def _make_regional_forward(block_idx, mod):
            def _regional_forward(orig_fn, x, context=None, mask=None, rope_emb=None, transformer_options=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                # When NAG is also active on Anima, its inner slot delegates z_pos to _autoround_anima_regional.
                if (
                    not state["active"]
                    or not state["entries"]
                    or context is None
                    or transformer_options.get("_autoround_nag_active", False)
                ):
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
                z = _compute_regional_pos_z(block_idx, mod, q, k_pos, v_pos, mask, transformer_options)
                return mod.output_proj(z)

            return _regional_forward

        install_block_patch(model_patcher, key, base_orig, "regional", _make_regional_forward(idx, attn))

    return True


def _apply_moss_regional_xattn(
    model_patcher,
    regional_cond,
    strength: float,
    start_percent: float,
    end_percent: float,
    global_suppress: float,
    mask_mode: str,
) -> bool:
    dm = model_patcher.model.diffusion_model
    if not is_moss_model(dm):
        return False

    raw_entries = []
    for item in regional_cond:
        cond = item[0]
        meta = item[1] if len(item) > 1 and isinstance(item[1], dict) else {}
        raw_entries.append((cond, meta))
    if not raw_entries:
        return False

    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))
    patch_size = int(getattr(dm, "patch_size", 2) or 2)

    state = {
        "active": False,
        "entries": [],
        "cur_txts": [],
        "img_len": 0,
        "pos_txt_len": 0,
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["entries"] = []
        state["cur_txts"] = []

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
            for idx_e, (cond, meta) in enumerate(raw_entries):
                spatial_mask = build_nag_spatial_mask(meta, h_grid, w_grid, x.device)
                if spatial_mask is None:
                    continue
                reg_len = cond.shape[1]
                reg_f_offset = (pos_txt_len + f_offset) - reg_len
                cache_key = (cond.data_ptr(), reg_len, reg_f_offset, x.device, x.dtype)
                prev = prev_entries[idx_e] if idx_e < len(prev_entries) else None
                if prev is not None and prev.get("cache_key") == cache_key:
                    txt_reg = prev["txt_reg"]
                    pe_reg = prev["pe_reg"]
                else:
                    with torch.no_grad():
                        pe_reg = dm.rope(0, 0, reg_len, x.device, transformer_options, f_offset=reg_f_offset)
                        txt_reg = dm.text_embedder(
                            cond.to(device=x.device, dtype=x.dtype),
                            pe_reg,
                            transformer_options,
                            None,
                        )
                new_entries.append(
                    {
                        "cache_key": cache_key,
                        "txt_reg": txt_reg,
                        "pe_reg": pe_reg,
                        "spatial_mask": spatial_mask,
                        "strength": float(strength),
                    }
                )
            state["entries"] = new_entries

        state["cur_txts"] = [None] * len(state["entries"])
        to = kwargs.get("transformer_options", args[1] if len(args) > 1 else None)
        if to is None:
            to = {}
            if len(args) <= 1:
                kwargs["transformer_options"] = to
        had_reg = "_autoround_moss_regional" in to
        prev_reg = to.get("_autoround_moss_regional")
        if state["active"] and state["entries"]:
            to["_autoround_moss_regional"] = _compute_moss_regional_pos_z
        try:
            return executor(x, timestep, *args, **kwargs)
        finally:
            state["cur_txts"] = []
            if had_reg:
                to["_autoround_moss_regional"] = prev_reg
            else:
                to.pop("_autoround_moss_regional", None)

    def _compute_moss_regional_pos_z(
        blk,
        is_last_layer: bool,
        l_x: int,
        img_len: int,
        active_img_idx,
        mod,
        q_pos: torch.Tensor,
        k_pos: torch.Tensor,
        v_pos: torch.Tensor,
        mask: Optional[torch.Tensor],
        use_bhsd: bool,
        transformer_options: dict,
    ) -> torch.Tensor:
        entries = state["entries"]
        B = q_pos.shape[0]
        pos_txt_len = state["pos_txt_len"]
        heads = blk.num_heads
        seq_dim = 2 if use_bhsd else 1

        k_regs = []
        v_regs = []
        reg_lens = []
        for idx_e, entry in enumerate(entries):
            txt_reg = state["cur_txts"][idx_e]
            if txt_reg is None:
                txt_reg = align_batch(entry["txt_reg"], B)

            qkv_r = (
                moss_fused_norm_qkv(blk, txt_reg, mod)
                if not comfy.model_management.in_training
                else None
            )
            if qkv_r is not None:
                q_r, k_r, v_r = qkv_r
            else:
                y_r = modulate(txt_reg, blk.norm1, mod, 0, None)
                if blk.fused_qkv:
                    q_r, k_r, v_r = blk.proj["qkv"](y_r).chunk(3, dim=-1)
                else:
                    q_r, k_r, v_r = blk.proj["q"](y_r), blk.proj["k"](y_r), blk.proj["v"](y_r)
                del y_r

            r_len = k_r.shape[1]
            if use_bhsd:
                q_r_b, k_r_b, v_r_b = _moss_qk_rope_bhsd(blk, q_r, k_r, v_r, entry["pe_reg"], B, r_len, heads)
                del q_r, k_r, v_r
                if not is_last_layer:
                    z_r = optimized_attention(
                        AttentionTensorContainer(q_r_b),
                        AttentionTensorContainer(k_r_b),
                        AttentionTensorContainer(v_r_b),
                        heads,
                        mask=None,
                        skip_reshape=True,
                        transformer_options=transformer_options,
                        preferred_attention=blk.comfy_attention,
                    )
                    del q_r_b
                    proj_o_r = blk.proj["o"](z_r)
                    del z_r
                    res_ffn_r = (
                        moss_fused_res_norm_ffn_up_gate(blk, txt_reg, proj_o_r, mod)
                        if not comfy.model_management.in_training
                        else None
                    )
                    if res_ffn_r is not None:
                        txt_reg, y_r_ffn = res_ffn_r
                        del proj_o_r
                    else:
                        txt_reg = residual(txt_reg, proj_o_r, mod, 2, None)
                        del proj_o_r
                        y_r_ffn = modulate(txt_reg, blk.norm2, mod, 3, None)
                        y_r_ffn = blk.proj["ffn_up_gate"](y_r_ffn)
                    txt_reg = comfy.ops.linear_input_act(
                        blk.proj["ffn_down"],
                        y_r_ffn,
                        "situ",
                        residual=txt_reg,
                        residual_scale=mod[5],
                        _residual_inplace=True,
                    )
                    del y_r_ffn
                    state["cur_txts"][idx_e] = txt_reg
                else:
                    del q_r_b
                k_regs.append(k_r_b)
                v_regs.append(v_r_b)
            else:
                k_r_roped = rope_split_half(blk.k_norm(k_r.view(B, r_len, heads, -1)), entry["pe_reg"]).flatten(2)
                if not is_last_layer:
                    q_r_roped = rope_split_half(blk.q_norm(q_r.view(B, r_len, heads, -1)), entry["pe_reg"]).flatten(2)
                    z_r = optimized_attention(
                        AttentionTensorContainer(q_r_roped),
                        AttentionTensorContainer(k_r_roped),
                        AttentionTensorContainer(v_r),
                        heads,
                        mask=None,
                        transformer_options=transformer_options,
                        preferred_attention=blk.comfy_attention,
                    )
                    del q_r_roped
                    proj_o_r = blk.proj["o"](z_r)
                    del z_r
                    res_ffn_r = (
                        moss_fused_res_norm_ffn_up_gate(blk, txt_reg, proj_o_r, mod)
                        if not comfy.model_management.in_training
                        else None
                    )
                    if res_ffn_r is not None:
                        txt_reg, y_r_ffn = res_ffn_r
                        del proj_o_r
                    else:
                        txt_reg = residual(txt_reg, proj_o_r, mod, 2, None)
                        del proj_o_r
                        y_r_ffn = modulate(txt_reg, blk.norm2, mod, 3, None)
                        y_r_ffn = blk.proj["ffn_up_gate"](y_r_ffn)
                    txt_reg = comfy.ops.linear_input_act(
                        blk.proj["ffn_down"],
                        y_r_ffn,
                        "situ",
                        residual=txt_reg,
                        residual_scale=mod[5],
                        _residual_inplace=True,
                    )
                    del y_r_ffn
                    state["cur_txts"][idx_e] = txt_reg
                else:
                    del q_r
                k_regs.append(k_r_roped)
                v_regs.append(v_r)
            reg_lens.append(r_len)

        l_kv_pos = k_pos.shape[seq_dim]
        sum_reg = sum(reg_lens)
        joint_bias = torch.zeros((B, 1, l_x, l_kv_pos + sum_reg), device=q_pos.device, dtype=q_pos.dtype)
        if l_x > img_len:
            joint_bias[:, :, img_len:, l_kv_pos:] = _MASK_OUT_BIAS

        s_masks = [
            e["spatial_mask"].index_select(1, active_img_idx) if active_img_idx is not None else e["spatial_mask"]
            for e in entries
        ]
        img_reg_bias = build_regional_attn_bias(
            s_masks,
            [e["strength"] for e in entries],
            global_len=pos_txt_len,
            reg_lens=reg_lens,
            global_suppress=global_suppress,
            mask_mode=mask_mode,
            device=q_pos.device,
            dtype=q_pos.dtype,
            batch_size=B,
        )
        if global_suppress > 0.0 and pos_txt_len > 0:
            joint_bias[:, :, :img_len, img_len : img_len + pos_txt_len] = img_reg_bias[:, :, :, :pos_txt_len]
        joint_bias[:, :, :img_len, l_kv_pos:] = img_reg_bias[:, :, :, pos_txt_len:]

        k_all = torch.cat([k_pos, *k_regs], dim=seq_dim)
        v_all = torch.cat([v_pos, *v_regs], dim=seq_dim)
        combined_mask = _merge_attn_masks(mask, joint_bias, k_all.shape[seq_dim])

        return optimized_attention(
            AttentionTensorContainer(q_pos),
            AttentionTensorContainer(k_all),
            AttentionTensorContainer(v_all),
            heads,
            mask=combined_mask,
            skip_reshape=use_bhsd,
            transformer_options=transformer_options,
            preferred_attention=blk.comfy_attention,
        )

    _register_regional_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    num_layers = len(dm.layers)
    for idx, block in enumerate(dm.layers):
        is_last = idx == (num_layers - 1)
        key = f"diffusion_model.layers.{idx}.forward"
        base_orig = get_base_block_forward(model_patcher, key, block.forward)

        def _make_moss_regional(blk, is_last_layer):
            def _moss_regional_forward(
                orig_fn, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None, **kwargs
            ):
                if transformer_options is None:
                    transformer_options = {}
                entries = state["entries"]
                # When NAG is also active on MOSS, its inner slot delegates z_pos to _autoround_moss_regional.
                if (
                    not state["active"]
                    or kv_out is not None
                    or not entries
                    or transformer_options.get("_autoround_nag_active", False)
                ):
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)

                B = x.shape[0]
                img_len = transformer_options.get("_autoround_active_img_len", state["img_len"])
                active_img_idx = transformer_options.get("_autoround_active_img_idx", None)
                heads = blk.num_heads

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

                use_bhsd = (
                    ref_kv is None
                    and x.is_cuda
                    and not comfy.model_management.in_training
                    and blk.q_norm.eps == blk.k_norm.eps
                )
                if use_bhsd:
                    q_pos, k_pos, v_pos = _moss_qk_rope_bhsd(blk, q, k, v, pe, B, x.shape[1], heads)
                    del q, k, v
                else:
                    q_v = q.view(B, x.shape[1], heads, -1)
                    k_v = k.view(B, x.shape[1], heads, -1)
                    q_pos = rope_split_half(blk.q_norm(q_v), pe).flatten(2)
                    k_pos = rope_split_half(blk.k_norm(k_v), pe).flatten(2)
                    del q, k, q_v, k_v
                    if ref_kv is not None:
                        k_pos = torch.cat((k_pos, ref_kv[:, 0]), dim=1)
                        v_pos = torch.cat((v, ref_kv[:, 1]), dim=1)
                    else:
                        v_pos = v

                z_pos = _compute_moss_regional_pos_z(
                    blk,
                    is_last_layer,
                    x.shape[1],
                    img_len,
                    active_img_idx,
                    mod,
                    q_pos,
                    k_pos,
                    v_pos,
                    mask,
                    use_bhsd,
                    transformer_options,
                )
                del q_pos, k_pos, v_pos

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

            return _moss_regional_forward

        install_block_patch(model_patcher, key, base_orig, "regional", _make_moss_regional(block, is_last))

    return True


def apply_regional_xattn(
    model_patcher,
    regional_cond,
    strength: float = 1.0,
    start_percent: float = 0.0,
    end_percent: float = 1.0,
    global_suppress: float = 0.0,
    mask_mode: str = "soft_log",
) -> bool:
    if _apply_anima_regional_xattn(
        model_patcher, regional_cond, strength, start_percent, end_percent, global_suppress, mask_mode
    ):
        return True
    if _apply_moss_regional_xattn(
        model_patcher, regional_cond, strength, start_percent, end_percent, global_suppress, mask_mode
    ):
        return True
    return False


class AutoRoundRegionalXAttn:
    DESCRIPTION = "Applies regional masked positive cross/joint-attention conditioning for Anima and MOSS Image (compatible with CK masked attention and AutoRoundNAG)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "regional_cond": ("CONDITIONING",),
                "strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Relative attention weight for masked regional prompts (1.0 = neutral, >1.0 boosts regional softmax share).",
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "end_percent": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
            },
            "optional": {
                "global_suppress": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 6.0,
                        "step": 0.1,
                        "tooltip": "Subtracts bias from global prompt tokens inside masked regions so short detail prompts win attention.",
                    },
                ),
                "mask_mode": (
                    ["soft_log", "hard"],
                    {
                        "default": "soft_log",
                        "tooltip": "soft_log applies smooth log(mask) attenuation across feathered borders; hard uses binary threshold at 0.5.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "AutoRound/SAMTok"

    def apply(
        self,
        model,
        regional_cond,
        strength=1.0,
        start_percent=0.0,
        end_percent=1.0,
        global_suppress=1.0,
        mask_mode="soft_log",
    ):
        if strength <= 0.0 or start_percent >= end_percent or not regional_cond:
            return (model,)
        m = model.clone()
        apply_regional_xattn(
            m,
            regional_cond,
            strength=strength,
            start_percent=start_percent,
            end_percent=end_percent,
            global_suppress=global_suppress,
            mask_mode=mask_mode,
        )
        return (m,)
