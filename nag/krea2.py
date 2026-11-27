import torch
import torch.nn.functional as F
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import optimized_attention_masked
from ..block_patch import install_block_patch
from .common import align_batch, apply_nag_blend, register_nag_hooks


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


def apply_krea2_nag(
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
    if not is_krea2_model(dm):
        return False

    neg_cond = nag_negative[0][0]
    if neg_cond.ndim == 2:
        neg_cond = neg_cond.unsqueeze(0)
    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))
    patch_size = getattr(dm, "patch", 2)

    state = {
        "active": False,
        "pos_txt_len": 0,
        "img_len": 0,
        "txt_neg": None,
        "freqs_neg": None,
        "cache_key": None,
        "cur_txt_neg": None,
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["txt_neg"] = None
        state["freqs_neg"] = None
        state["cache_key"] = None
        state["cur_txt_neg"] = None

    def _diffusion_model_wrapper(executor, x, timestep, *args, **kwargs):
        context = kwargs.get("context", args[0] if len(args) > 0 else None)
        transformer_options = kwargs.get("transformer_options", args[3] if len(args) > 3 else None)
        if transformer_options is None:
            transformer_options = {}
        if state["active"] and context is not None:
            h_in, w_in = x.shape[-2], x.shape[-1]
            h_ = (h_in + patch_size - 1) // patch_size
            w_ = (w_in + patch_size - 1) // patch_size
            state["pos_txt_len"] = context.shape[1]
            state["img_len"] = h_ * w_

            neg_len = neg_cond.shape[1]
            cache_key = (neg_len, x.device, x.dtype)
            if state["cache_key"] != cache_key:
                with torch.no_grad():
                    neg_unpacked = dm._unpack_context(neg_cond.to(device=x.device, dtype=x.dtype))
                    txt_neg = dm.txtfusion(neg_unpacked, mask=None, transformer_options=transformer_options)
                    txt_neg = dm.txtmlp(txt_neg)
                    txtpos = torch.zeros((1, txt_neg.shape[1], 3), device=x.device, dtype=torch.float32)
                    freqs_neg = dm.pe_embedder(txtpos)
                state["txt_neg"] = txt_neg
                state["freqs_neg"] = freqs_neg
                state["cache_key"] = cache_key

        state["cur_txt_neg"] = None
        try:
            return executor(x, timestep, *args, **kwargs)
        finally:
            state["cur_txt_neg"] = None

    register_nag_hooks(
        model_patcher, state, start_sigma, end_sigma, _diffusion_model_wrapper, _clear_cache
    )

    num_blocks = len(dm.blocks)
    for idx, block in enumerate(dm.blocks):
        is_last = idx == (num_blocks - 1)

        def _make_patched_block(blk, is_last_block):
            def _patched_block(orig_fn, x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                if not state["active"] or state["txt_neg"] is None:
                    return orig_fn(
                        x, vec, freqs, mask,
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=transformer_options,
                        **kwargs,
                    )

                B, L, _ = x.shape
                pos_txt_len = state["pos_txt_len"]
                img_len = transformer_options.get("_autoround_active_img_len", state["img_len"])
                img_start = pos_txt_len
                img_end = pos_txt_len + img_len
                if img_end > L:
                    return orig_fn(
                        x, vec, freqs, mask,
                        timestep_zero_index=timestep_zero_index,
                        transformer_options=transformer_options,
                        **kwargs,
                    )

                prescale, preshift, pregate, postscale, postshift, postgate = blk.mod(vec)
                has_t0 = timestep_zero_index is not None and vec.shape[0] >= 2 * B
                if has_t0:
                    ref_prescale = prescale[B:]
                    ref_preshift = preshift[B:]
                    ref_pregate = pregate[B:]
                    ref_postscale = postscale[B:]
                    ref_postshift = postshift[B:]
                    ref_postgate = postgate[B:]
                    prescale = prescale[:B]
                    preshift = preshift[:B]
                    pregate = pregate[:B]
                    postscale = postscale[:B]
                    postshift = postshift[:B]
                    postgate = postgate[:B]
                    h_in = blk.prenorm(x)
                    h_in[:, :timestep_zero_index].mul_(1 + prescale).add_(preshift)
                    h_in[:, timestep_zero_index:].mul_(1 + ref_prescale).add_(ref_preshift)
                else:
                    h_in = (1 + prescale) * blk.prenorm(x) + preshift

                attn = blk.attn
                heads = attn.heads
                kvheads = attn.kvheads
                pref_attn = getattr(attn, "comfy_attention", None)

                # 1. Positive path prep (identical to SingleStreamDiT.Attention)
                q_pos, k_pos, v_pos, gate = attn.wq(h_in), attn.wk(h_in), attn.wv(h_in), attn.gate(h_in)
                del h_in

                head_dim = q_pos.shape[-1] // heads
                q_pos = q_pos.view(B, L, heads, head_dim).transpose(1, 2)
                k_pos = k_pos.view(B, L, kvheads, head_dim).transpose(1, 2)
                v_pos = v_pos.view(B, L, kvheads, head_dim).transpose(1, 2)
                q_pos, k_pos = attn.qknorm(q_pos, k_pos)
                if freqs is not None:
                    q_pos, k_pos = apply_rope(q_pos, k_pos, freqs)

                if kvheads != heads:
                    rep = heads // kvheads
                    k_pos_gqa = k_pos.repeat_interleave(rep, dim=1)
                    v_pos_gqa = v_pos.repeat_interleave(rep, dim=1)
                else:
                    k_pos_gqa, v_pos_gqa = k_pos, v_pos

                z_pos = optimized_attention_masked(
                    q_pos, k_pos_gqa, v_pos_gqa, heads,
                    mask=mask, skip_reshape=True, transformer_options=transformer_options,
                    preferred_attention=pref_attn,
                )
                del k_pos_gqa, v_pos_gqa

                # 2. Negative text-only path (evolved per block so it stays in layer-N distribution)
                txt_neg = state["cur_txt_neg"]
                if txt_neg is None:
                    txt_neg = align_batch(state["txt_neg"], B)

                h_neg = (1 + prescale) * blk.prenorm(txt_neg) + preshift
                if is_last_block:
                    k_neg, v_neg = attn.wk(h_neg), attn.wv(h_neg)
                    q_neg = gate_neg = None
                else:
                    q_neg, k_neg, v_neg, gate_neg = (
                        attn.wq(h_neg), attn.wk(h_neg), attn.wv(h_neg), attn.gate(h_neg)
                    )
                del h_neg

                neg_len = k_neg.shape[1]
                k_neg = k_neg.view(B, neg_len, kvheads, head_dim).transpose(1, 2)
                v_neg = v_neg.view(B, neg_len, kvheads, head_dim).transpose(1, 2)
                if q_neg is not None:
                    q_neg = q_neg.view(B, neg_len, heads, head_dim).transpose(1, 2)
                    q_neg, k_neg = attn.qknorm(q_neg, k_neg)
                else:
                    k_neg = attn.qknorm.knorm(k_neg)
                if state["freqs_neg"] is not None:
                    if q_neg is not None:
                        q_neg, k_neg = apply_rope(q_neg, k_neg, state["freqs_neg"])
                    else:
                        _, k_neg = apply_rope(k_neg, k_neg, state["freqs_neg"])

                k_neg_full = torch.cat((k_neg, k_pos[:, :, img_start:]), dim=2)
                v_neg_full = torch.cat((v_neg, v_pos[:, :, img_start:]), dim=2)
                del k_pos, v_pos

                if kvheads != heads:
                    rep = heads // kvheads
                    k_neg_full = k_neg_full.repeat_interleave(rep, dim=1)
                    v_neg_full = v_neg_full.repeat_interleave(rep, dim=1)
                    if not is_last_block:
                        k_neg_gqa = k_neg.repeat_interleave(rep, dim=1)
                        v_neg_gqa = v_neg.repeat_interleave(rep, dim=1)
                elif not is_last_block:
                    k_neg_gqa, v_neg_gqa = k_neg, v_neg
                del k_neg, v_neg

                if not is_last_block:
                    # Advance txt_neg to layer N+1 (~30 tokens, practically free)
                    z_neg_txt = optimized_attention_masked(
                        q_neg, k_neg_gqa, v_neg_gqa, heads,
                        mask=None, skip_reshape=True, transformer_options=transformer_options,
                        preferred_attention=pref_attn,
                    )
                    del q_neg, k_neg_gqa, v_neg_gqa
                    txt_neg = txt_neg + pregate * attn.wo(z_neg_txt * F.sigmoid(gate_neg))
                    del z_neg_txt, gate_neg
                    txt_neg = txt_neg + postgate * blk.mlp((1 + postscale) * blk.postnorm(txt_neg) + postshift)
                    state["cur_txt_neg"] = txt_neg
                del txt_neg

                z_neg_img = optimized_attention_masked(
                    q_pos[:, :, img_start:img_end], k_neg_full, v_neg_full, heads,
                    mask=None, skip_reshape=True, transformer_options=transformer_options,
                    preferred_attention=pref_attn,
                )
                del q_pos, k_neg_full, v_neg_full

                z_pos[:, img_start:img_end] = apply_nag_blend(
                    z_pos[:, img_start:img_end],
                    z_neg_img,
                    nag_scale,
                    nag_tau,
                    nag_alpha,
                    cfg_zero_star=cfg_zero_star,
                )
                del z_neg_img

                attn_out = attn.wo(z_pos * F.sigmoid(gate))
                del z_pos, gate

                if has_t0:
                    attn_out[:, :timestep_zero_index].mul_(pregate)
                    attn_out[:, timestep_zero_index:].mul_(ref_pregate)
                    x = x + attn_out
                    del attn_out
                    post = blk.postnorm(x)
                    post[:, :timestep_zero_index].mul_(1 + postscale).add_(postshift)
                    post[:, timestep_zero_index:].mul_(1 + ref_postscale).add_(ref_postshift)
                    mlp = blk.mlp(post)
                    del post
                    mlp[:, :timestep_zero_index].mul_(postgate)
                    mlp[:, timestep_zero_index:].mul_(ref_postgate)
                    return x + mlp

                x = x + pregate * attn_out
                del attn_out
                x = x + postgate * blk.mlp((1 + postscale) * blk.postnorm(x) + postshift)
                return x

            return _patched_block

        install_block_patch(
            model_patcher,
            f"diffusion_model.blocks.{idx}.forward",
            block.forward,
            "nag",
            _make_patched_block(block, is_last),
        )

    return True
