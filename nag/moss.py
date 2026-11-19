import torch
import comfy.patcher_extension
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.moss_image.model import (
    modulate,
    residual,
    rope_split_half,
)
from .common import apply_nag_blend, extract_cur_sigma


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


def apply_moss_nag(
    model_patcher,
    nag_negative,
    nag_scale: float,
    nag_tau: float,
    nag_alpha: float,
    start_percent: float,
    end_percent: float,
) -> bool:
    dm = model_patcher.model.diffusion_model
    if not is_moss_model(dm):
        return False

    neg_cond = nag_negative[0][0]
    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))
    patch_size = getattr(dm, "patch_size", 1)

    state = {
        "active": False,
        "img_len": 0,
        "pos_txt_len": 0,
        "txt_neg": None,
        "pe_neg": None,
        "cache_key": None,
        "cur_txt_neg": None,
    }

    def _clear_cache(*_args):
        state["active"] = False
        state["txt_neg"] = None
        state["pe_neg"] = None
        state["cache_key"] = None
        state["cur_txt_neg"] = None

    def _apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kwargs):
        cur_sigma = extract_cur_sigma(t)
        state["active"] = (end_sigma <= cur_sigma <= start_sigma)
        try:
            return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)
        finally:
            state["active"] = False

    def _diffusion_model_wrapper(executor, x, timestep, *args, **kwargs):
        context = args[0] if len(args) > 0 else kwargs.get("context", None)
        transformer_options = args[1] if len(args) > 1 else kwargs.get("transformer_options", None)
        if transformer_options is None:
            transformer_options = {}
        if state["active"] and context is not None:
            _, _, H, W = x.shape
            pos_txt_len = context.shape[1]
            refs = kwargs.get("ref_latents", [])
            ref_kv = kwargs.get("ref_kv", None)
            ref_method = kwargs.get("ref_latents_method", None)
            f_offset = (
                -pos_txt_len
                if (len(refs) > 0 or ref_kv is not None) and ref_method != "index_timestep_zero_text_start"
                else 0
            )

            state["img_len"] = (H // patch_size) * (W // patch_size)
            state["pos_txt_len"] = pos_txt_len

            neg_len = neg_cond.shape[1]
            cache_key = (neg_len, f_offset, x.device, x.dtype)
            if state["cache_key"] != cache_key:
                with torch.no_grad():
                    pe_neg = dm.rope(0, 0, neg_len, x.device, transformer_options, f_offset=f_offset)
                    txt_neg = dm.text_embedder(
                        neg_cond.to(device=x.device, dtype=x.dtype),
                        pe_neg,
                        transformer_options,
                        None,
                    )
                state["txt_neg"] = txt_neg
                state["pe_neg"] = pe_neg
                state["cache_key"] = cache_key

        state["cur_txt_neg"] = None
        try:
            return executor(x, timestep, *args, **kwargs)
        finally:
            state["cur_txt_neg"] = None

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.APPLY_MODEL, "autoround_nag", _apply_model_wrapper
    )
    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "autoround_nag", _diffusion_model_wrapper
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_nag", _clear_cache
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_nag", _clear_cache
    )

    for idx, block in enumerate(dm.layers):
        orig_forward = getattr(block.forward, "_autoround_nag_orig", block.forward)

        def _make_patched_block(blk, orig_fn):
            def _patched_block(x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None, **kwargs):
                if transformer_options is None:
                    transformer_options = {}
                if not state["active"] or kv_out is not None or state["txt_neg"] is None:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask, **kwargs)

                B = x.shape[0]
                img_len = state["img_len"]
                pos_txt_len = state["pos_txt_len"]
                heads = blk.num_heads

                # 1. Positive path prep (identica a moss_image/model.py)
                y = modulate(x, blk.norm1, mod, 0, ref)
                if blk.fused_qkv:
                    q, k, v = blk.proj["qkv"](y).chunk(3, dim=-1)
                else:
                    q, k, v = blk.proj["q"](y), blk.proj["k"](y), blk.proj["v"](y)
                del y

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

                z_pos = optimized_attention(
                    AttentionTensorContainer(q_roped),
                    AttentionTensorContainer(k_pos),
                    AttentionTensorContainer(v_pos),
                    heads,
                    mask=mask,
                    transformer_options=transformer_options,
                    preferred_attention=blk.comfy_attention,
                )

                # 2. Negative text-only path (evolved per block so it stays in layer-N distribution)
                txt_neg = state["cur_txt_neg"]
                if txt_neg is None:
                    txt_neg = state["txt_neg"]
                    if txt_neg.shape[0] != B:
                        if txt_neg.shape[0] == 1:
                            txt_neg = txt_neg.expand(B, -1, -1)
                        elif B % txt_neg.shape[0] == 0:
                            txt_neg = txt_neg.repeat(B // txt_neg.shape[0], 1, 1)
                        else:
                            txt_neg = txt_neg[:1].expand(B, -1, -1)

                y_neg = modulate(txt_neg, blk.norm1, mod, 0, None)
                if blk.fused_qkv:
                    q_neg, k_neg, v_neg = blk.proj["qkv"](y_neg).chunk(3, dim=-1)
                else:
                    q_neg, k_neg, v_neg = blk.proj["q"](y_neg), blk.proj["k"](y_neg), blk.proj["v"](y_neg)
                del y_neg

                neg_len = k_neg.shape[1]
                q_neg = rope_split_half(
                    blk.q_norm(q_neg.view(B, neg_len, heads, -1)),
                    state["pe_neg"],
                ).flatten(2)
                k_neg = rope_split_half(
                    blk.k_norm(k_neg.view(B, neg_len, heads, -1)),
                    state["pe_neg"],
                ).flatten(2)

                # Advance txt_neg to layer N+1 (~30-50 tokens, practically free)
                z_neg_txt = optimized_attention(
                    AttentionTensorContainer(q_neg),
                    AttentionTensorContainer(k_neg),
                    AttentionTensorContainer(v_neg),
                    heads,
                    mask=None,
                    transformer_options=transformer_options,
                    preferred_attention=blk.comfy_attention,
                )
                del q_neg
                txt_neg = residual(txt_neg, blk.proj["o"](z_neg_txt), mod, 2, None)
                del z_neg_txt
                y_neg_ffn = modulate(txt_neg, blk.norm2, mod, 3, None)
                y_neg_ffn = blk.proj["ffn_up_gate"](y_neg_ffn)
                txt_neg = residual(
                    txt_neg,
                    comfy.ops.linear_input_act(blk.proj["ffn_down"], y_neg_ffn, "situ"),
                    mod,
                    5,
                    None,
                )
                del y_neg_ffn
                state["cur_txt_neg"] = txt_neg
                del txt_neg

                # Sostituisce i token di testo positivi con quelli negativi (mantenendo img + eventuali ref)
                if ref_kv is not None:
                    k_neg_full = torch.cat((k_roped[:, :img_len], k_neg, ref_kv[:, 0]), dim=1)
                    v_neg_full = torch.cat((v[:, :img_len], v_neg, ref_kv[:, 1]), dim=1)
                elif x.shape[1] > img_len + pos_txt_len:
                    ref_start = img_len + pos_txt_len
                    k_neg_full = torch.cat((k_roped[:, :img_len], k_neg, k_roped[:, ref_start:]), dim=1)
                    v_neg_full = torch.cat((v[:, :img_len], v_neg, v[:, ref_start:]), dim=1)
                else:
                    k_neg_full = torch.cat((k_roped[:, :img_len], k_neg), dim=1)
                    v_neg_full = torch.cat((v[:, :img_len], v_neg), dim=1)

                z_neg_img = optimized_attention(
                    AttentionTensorContainer(q_roped[:, :img_len]),
                    AttentionTensorContainer(k_neg_full),
                    AttentionTensorContainer(v_neg_full),
                    heads,
                    mask=None,
                    transformer_options=transformer_options,
                    preferred_attention=blk.comfy_attention,
                )
                del q_roped, k_roped, k_pos, v_pos, v, k_neg, v_neg, k_neg_full, v_neg_full

                # Applica il blend NAG solo ai token immagine
                img_nag = apply_nag_blend(z_pos[:, :img_len], z_neg_img, nag_scale, nag_tau, nag_alpha)
                out = torch.cat((img_nag, z_pos[:, img_len:]), dim=1)
                del z_pos, z_neg_img, img_nag

                x = residual(x, blk.proj["o"](out), mod, 2, ref)
                del out
                y = modulate(x, blk.norm2, mod, 3, ref)
                y = blk.proj["ffn_up_gate"](y)
                return residual(x, comfy.ops.linear_input_act(blk.proj["ffn_down"], y, "situ"), mod, 5, ref)

            _patched_block._autoround_nag_orig = orig_fn
            return _patched_block

        model_patcher.add_object_patch(
            f"diffusion_model.layers.{idx}.forward",
            _make_patched_block(block, orig_forward),
        )

    return True
