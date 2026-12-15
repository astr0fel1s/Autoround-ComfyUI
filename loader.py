import gc
import json
import os
import torch
import comfy.model_detection
import comfy.utils
from safetensors import safe_open
from safetensors.torch import load_file
from .backends import TritonW4A16Linear, HipW8A8Linear
from .patcher import AutoRoundLinear
from .quirks import expose_virtual_weight_keys

_ST_DTYPE_MAP = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}


def build_shape_proxy(sd: dict, bits: int = 4) -> dict:
    pack_factor = 32 // bits
    proxy = {}
    for k, v in sd.items():
        if k.endswith(".qweight"):
            prefix = k[:-8]
            in_features = v.shape[0] * pack_factor
            out_features = v.shape[1]
            proxy[f"{prefix}.weight"] = torch.empty(
                (out_features, in_features), device="meta", dtype=torch.bfloat16
            )
        elif k.endswith(".weight") and v.dtype == torch.int8:
            proxy[k] = torch.empty(v.shape, device="meta", dtype=torch.bfloat16)
        elif not k.endswith((".qzeros", ".scales", ".weight_scale", ".weight_zero_point", ".g_idx", ".comfy_quant")):
            proxy[k] = v
    return proxy


def _detect_strip_prefix(keys: list[str]) -> str:
    min_broad_matches = max(5, len(keys) // 2)
    for candidate in ("model.diffusion_model.", "diffusion_model.", "net.", "model."):
        matches = sum(1 for k in keys if k.startswith(candidate))
        threshold = 1 if candidate in ("model.diffusion_model.", "diffusion_model.") else min_broad_matches
        if matches >= threshold:
            return candidate
    return ""


def _check_convrot_metadata(key: str, val: torch.Tensor, model_name: str) -> None:
    try:
        qcfg = json.loads(bytes(val.tolist()).decode("utf-8"))
    except Exception:
        qcfg = {}
    if qcfg.get("convrot", False):
        gs = qcfg.get("convrot_groupsize", 256)
        raise NotImplementedError(
            f"[AutoRoundDiTLoader] {model_name} uses ComfyUI's online Hadamard rotation "
            f"(convrot=True, convrot_groupsize={gs} on {key}). Please load this checkpoint "
            "with ComfyUI's built-in Diffusion Model / UNET loader; AutoRoundDiTLoader's "
            "fused DiT kernels are applied automatically on SeedVR2."
        )


def _instantiate_base_model(proxy_sd: dict, model_name: str):
    model_config = comfy.model_detection.model_config_from_unet(proxy_sd, "")
    if model_config is None:
        unet_cfg = comfy.model_detection.detect_unet_config(proxy_sd, "")
        raise RuntimeError(
            f"[AutoRoundDiTLoader] Architecture not recognized by ComfyUI for {model_name} | "
            f"unet_cfg={unet_cfg} | keys={list(proxy_sd.keys())[:8]}"
        )
    model_config.set_inference_dtype(torch.bfloat16, torch.bfloat16)
    base_model = model_config.get_model(proxy_sd, "")
    return base_model, base_model.diffusion_model


def _build_w4_module(
    name: str,
    in_features: int,
    out_features: int,
    has_bias: bool,
    qw: torch.Tensor,
    sc: torch.Tensor,
    qz: torch.Tensor | None,
    g_idx: torch.Tensor | None,
    bias_t: torch.Tensor | None,
) -> TritonW4A16Linear:
    if qw.dtype != torch.int32:
        raise ValueError(
            f"[AutoRoundDiTLoader] Unexpected qweight dtype for {name}: {qw.dtype} (expected torch.int32)"
        )
    expected_qw_shape = (in_features // 8, out_features)
    if in_features % 8 != 0 or tuple(qw.shape) != expected_qw_shape:
        raise ValueError(
            f"[AutoRoundDiTLoader] Unexpected qweight shape for {name}: "
            f"{tuple(qw.shape)} != {expected_qw_shape} (expected GPTQ/AutoRound packing)"
        )

    if g_idx is not None and g_idx.numel() > 1 and bool(torch.any(g_idx[1:] < g_idx[:-1])):
        raise NotImplementedError(
            f"[AutoRoundDiTLoader] {name} uses permuted g_idx (act_order/desc_act=True), which is not supported."
        )

    if sc.ndim != 2 or sc.shape[1] != out_features:
        raise ValueError(
            f"[AutoRoundDiTLoader] Unexpected scales shape for {name}: "
            f"{tuple(sc.shape)} (expected (num_groups, {out_features}))"
        )
    num_groups = sc.shape[0]
    if num_groups <= 0 or in_features % num_groups != 0:
        raise ValueError(
            f"[AutoRoundDiTLoader] in_features={in_features} is not divisible by num_groups={num_groups} on {name}"
        )
    if out_features % 8 != 0:
        raise ValueError(f"[AutoRoundDiTLoader] out_features={out_features} is not divisible by 8 on {name}")

    group_size = in_features // num_groups
    if group_size < 32 or group_size % 32 != 0:
        raise ValueError(
            f"[AutoRoundDiTLoader] Unsupported group_size={group_size} on {name} (expected multiple of 32 >= 32)"
        )

    if qz is not None:
        expected_qz_shape = (num_groups, out_features // 8)
        if qz.dtype != torch.int32 or tuple(qz.shape) != expected_qz_shape:
            raise ValueError(
                f"[AutoRoundDiTLoader] Unexpected qzeros tensor for {name}: "
                f"dtype={qz.dtype}, shape={tuple(qz.shape)} (expected int32 {expected_qz_shape})"
            )

    qlinear = TritonW4A16Linear(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=has_bias,
        empty_init=True,
    )
    qlinear._layer_name = name
    qlinear.register_buffer("qweight", qw)
    qlinear.register_buffer("scales", sc.to(torch.bfloat16))
    if qz is not None:
        qlinear.register_buffer("qzeros", qz)
    else:
        qlinear.register_buffer(
            "qzeros",
            torch.full((num_groups, out_features // 8), 0x77777777, dtype=torch.int32),
        )
    if bias_t is not None:
        qlinear.register_buffer("bias", bias_t.to(torch.bfloat16))
    return qlinear


def _normalize_w8_scale(name: str, sc: torch.Tensor, out_features: int) -> torch.Tensor:
    sc_1d = sc.reshape(-1).to(torch.float32)
    if sc_1d.numel() == 1:
        sc_1d = sc_1d.repeat(out_features)
    elif sc_1d.numel() != out_features:
        raise ValueError(
            f"[AutoRoundDiTLoader] Unexpected weight_scale shape for {name}: "
            f"{tuple(sc.shape)} (expected 1 or {out_features})"
        )
    return sc_1d.contiguous()


def _load_streaming_safetensors(model_path: str, model_name: str):
    w4_layers = {}
    w8_layers = {}

    with safe_open(model_path, framework="pt", device="cpu") as f:
        raw_keys = list(f.keys())
        strip_prefix = _detect_strip_prefix(raw_keys)
        p_len = len(strip_prefix)

        norm_to_raw: dict[str, str] = {}
        proxy_sd: dict[str, torch.Tensor] = {}

        for rk in raw_keys:
            if strip_prefix and not rk.startswith(strip_prefix):
                continue
            nk = (rk[p_len:] if strip_prefix else rk).replace(".orig_layer.", ".")
            norm_to_raw[nk] = rk

            if nk.endswith(".comfy_quant"):
                _check_convrot_metadata(nk, f.get_tensor(rk), model_name)
                continue

            sl = f.get_slice(rk)
            shape = tuple(sl.get_shape())
            dt_str = sl.get_dtype()
            if nk.endswith(".qweight"):
                prefix = nk[:-8]
                proxy_sd[f"{prefix}.weight"] = torch.empty(
                    (shape[1], shape[0] * 8), device="meta", dtype=torch.bfloat16
                )
            elif nk.endswith(".weight") and dt_str == "I8":
                proxy_sd[nk] = torch.empty(shape, device="meta", dtype=torch.bfloat16)
            elif not nk.endswith((".qzeros", ".scales", ".weight_scale", ".weight_zero_point", ".g_idx")):
                proxy_sd[nk] = torch.empty(shape, device="meta", dtype=_ST_DTYPE_MAP.get(dt_str, torch.bfloat16))

        base_model, diffusion_model = _instantiate_base_model(proxy_sd, model_name)
        del proxy_sd

        consumed_keys: set[str] = set()
        for name, mod in list(diffusion_model.named_modules()):
            if not isinstance(mod, torch.nn.Linear):
                continue
            parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
            parent = diffusion_model.get_submodule(parent_name) if parent_name else diffusion_model
            bias_key = f"{name}.bias"
            has_bias = (mod.bias is not None) or (bias_key in norm_to_raw)

            qw_key = f"{name}.qweight"
            w_key = f"{name}.weight"
            if qw_key in norm_to_raw:
                scales_key = f"{name}.scales"
                if scales_key not in norm_to_raw:
                    raise ValueError(f"[AutoRoundDiTLoader] Missing scales tensor for {name}")
                qw = f.get_tensor(norm_to_raw[qw_key])
                sc = f.get_tensor(norm_to_raw[scales_key])
                qz = f.get_tensor(norm_to_raw[f"{name}.qzeros"]) if f"{name}.qzeros" in norm_to_raw else None
                g_idx = f.get_tensor(norm_to_raw[f"{name}.g_idx"]) if f"{name}.g_idx" in norm_to_raw else None
                bias_t = f.get_tensor(norm_to_raw[bias_key]) if bias_key in norm_to_raw else None

                qlinear = _build_w4_module(
                    name, mod.in_features, mod.out_features, has_bias, qw, sc, qz, g_idx, bias_t
                )
                setattr(parent, attr, AutoRoundLinear(qlinear))
                w4_layers[name] = qlinear
                consumed_keys.update(
                    k for k in (qw_key, scales_key, f"{name}.qzeros", f"{name}.g_idx", bias_key)
                    if k in norm_to_raw
                )
            elif w_key in norm_to_raw and f.get_slice(norm_to_raw[w_key]).get_dtype() == "I8":
                zp_key = f"{name}.weight_zero_point"
                if zp_key in norm_to_raw:
                    zp = f.get_tensor(norm_to_raw[zp_key])
                    if zp.numel() > 0 and bool(torch.any(zp != 0)):
                        raise ValueError(
                            f"[AutoRoundDiTLoader] Asymmetric non-zero weight_zero_point on {name} is not supported by HipW8A8Linear"
                        )
                    consumed_keys.add(zp_key)

                sc_key = f"{name}.weight_scale" if f"{name}.weight_scale" in norm_to_raw else f"{name}.scales"
                if sc_key not in norm_to_raw:
                    raise ValueError(f"[AutoRoundDiTLoader] Missing weight_scale/scales tensor for int8 layer {name}")

                w_i8 = f.get_tensor(norm_to_raw[w_key])
                sc = _normalize_w8_scale(name, f.get_tensor(norm_to_raw[sc_key]), mod.out_features)
                bias_t = f.get_tensor(norm_to_raw[bias_key]) if bias_key in norm_to_raw else None

                qlinear = HipW8A8Linear(
                    in_features=mod.in_features,
                    out_features=mod.out_features,
                    bias=(bias_t is not None),
                    empty_init=True,
                )
                qlinear._layer_name = name
                qlinear.register_buffer("weight", w_i8)
                qlinear.register_buffer("weight_scale", sc)
                if bias_t is not None:
                    qlinear.register_buffer("bias", bias_t.to(torch.bfloat16))
                setattr(parent, attr, AutoRoundLinear(qlinear))
                w8_layers[name] = qlinear
                consumed_keys.update(k for k in (w_key, sc_key, bias_key) if k in norm_to_raw)

        remapped_sd = {
            nk: f.get_tensor(rk)
            for nk, rk in norm_to_raw.items()
            if nk not in consumed_keys and not nk.endswith(".comfy_quant")
        }

    missing, unexpected = diffusion_model.load_state_dict(remapped_sd, strict=False, assign=True)
    quant_prefixes = tuple(f"{n}.qlinear." for n in (*w4_layers, *w8_layers))
    if quant_prefixes:
        missing = [m for m in missing if not m.startswith(quant_prefixes)]
    if missing:
        print(f"[AutoRoundDiTLoader] Missing keys: {missing}")
    if unexpected:
        print(f"[AutoRoundDiTLoader] Unexpected keys ignored: {unexpected}")

    del remapped_sd
    gc.collect()
    return base_model, diffusion_model, w4_layers, w8_layers


def _load_dict_fallback(model_path: str, model_name: str):
    sd = load_file(model_path, device="cpu")
    strip_prefix = _detect_strip_prefix(list(sd.keys()))
    if strip_prefix:
        sd = comfy.utils.state_dict_prefix_replace(sd, {strip_prefix: ""}, filter_keys=True)
    sd = {k.replace(".orig_layer.", "."): v for k, v in sd.items()}

    for k, v in sd.items():
        if k.endswith(".comfy_quant"):
            _check_convrot_metadata(k, v, model_name)

    proxy_sd = build_shape_proxy(sd, bits=4)
    base_model, diffusion_model = _instantiate_base_model(proxy_sd, model_name)

    w4_layers = {}
    w8_layers = {}

    for name, mod in list(diffusion_model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = diffusion_model.get_submodule(parent_name) if parent_name else diffusion_model
        has_bias = (mod.bias is not None) or (f"{name}.bias" in sd)

        if f"{name}.qweight" in sd:
            scales_key = f"{name}.scales"
            if scales_key not in sd:
                raise ValueError(f"[AutoRoundDiTLoader] Missing scales tensor for {name}")
            qlinear = _build_w4_module(
                name,
                mod.in_features,
                mod.out_features,
                has_bias,
                sd[f"{name}.qweight"],
                sd[scales_key],
                sd.get(f"{name}.qzeros"),
                sd.get(f"{name}.g_idx"),
                sd.get(f"{name}.bias"),
            )
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w4_layers[name] = qlinear
        elif f"{name}.weight" in sd and sd[f"{name}.weight"].dtype == torch.int8:
            zp_key = f"{name}.weight_zero_point"
            if zp_key in sd and sd[zp_key].numel() > 0 and bool(torch.any(sd[zp_key] != 0)):
                raise ValueError(
                    f"[AutoRoundDiTLoader] Asymmetric non-zero weight_zero_point on {name} is not supported by HipW8A8Linear"
                )
            qlinear = HipW8A8Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                bias=has_bias,
                empty_init=True,
            )
            qlinear._layer_name = name
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w8_layers[name] = qlinear

    remapped_sd = {}
    for k, v in sd.items():
        prefix, sep, leaf = k.rpartition(".")
        if sep and prefix in w4_layers and leaf in ("qweight", "qzeros", "scales", "bias", "g_idx"):
            continue
        elif sep and prefix in w8_layers and leaf in ("weight", "weight_scale", "scales", "weight_zero_point", "bias"):
            if leaf == "weight_zero_point":
                continue
            target_leaf = "weight_scale" if leaf in ("weight_scale", "scales") else leaf
            val = v.reshape(-1).to(torch.float32) if target_leaf == "weight_scale" else v
            remapped_sd[f"{prefix}.qlinear.{target_leaf}"] = val
        elif leaf == "comfy_quant":
            continue
        else:
            remapped_sd[k] = v

    missing, unexpected = diffusion_model.load_state_dict(remapped_sd, strict=False, assign=True)
    if w4_layers:
        w4_prefixes = tuple(f"{n}.qlinear." for n in w4_layers)
        missing = [m for m in missing if not m.startswith(w4_prefixes)]
    if missing:
        print(f"[AutoRoundDiTLoader] Missing keys: {missing}")
    if unexpected:
        print(f"[AutoRoundDiTLoader] Unexpected keys ignored: {unexpected}")

    del sd, proxy_sd, remapped_sd
    gc.collect()

    for name, qlinear in w8_layers.items():
        if qlinear.weight.is_meta:
            raise ValueError(f"[AutoRoundDiTLoader] Missing int8 weight tensor for {name}")
        if qlinear.weight_scale.is_meta:
            raise ValueError(f"[AutoRoundDiTLoader] Missing weight_scale/scales tensor for int8 layer {name}")
        if qlinear.bias is not None and qlinear.bias.is_meta:
            qlinear.bias = None
        qlinear.weight_scale = _normalize_w8_scale(name, qlinear.weight_scale, qlinear.out_features)
        if qlinear.bias is not None:
            qlinear.bias = qlinear.bias.to(torch.bfloat16)

    return base_model, diffusion_model, w4_layers, w8_layers


def load_autoround_base_model(model_path: str, model_name: str):
    if model_path.endswith(".safetensors") and os.path.isfile(model_path):
        base_model, diffusion_model, w4_layers, w8_layers = _load_streaming_safetensors(model_path, model_name)
    else:
        base_model, diffusion_model, w4_layers, w8_layers = _load_dict_fallback(model_path, model_name)

    base_model.register_state_dict_post_hook(expose_virtual_weight_keys)
    base_model.eval()

    parts = []
    if w4_layers:
        parts.append(f"{len(w4_layers)} W4A16 (Triton hybrid)")
    if w8_layers:
        parts.append(f"{len(w8_layers)} W8A8 (INT8 WMMA)")
    mode_str = " + ".join(parts) if parts else "0 quantized layers"
    print(f"[AutoRoundDiTLoader] Loaded {mode_str} from {model_name}")
    from .backends.fused_ops import patch_fused_blocks
    patch_fused_blocks(diffusion_model)
    return base_model
