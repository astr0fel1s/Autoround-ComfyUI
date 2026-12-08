import gc
import json
import torch
import comfy.model_detection
import comfy.utils
from safetensors.torch import load_file
from .backends import TritonW4A16Linear, HipW8A8Linear
from .patcher import AutoRoundLinear
from .quirks import expose_virtual_weight_keys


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
        elif not k.endswith((".qzeros", ".scales", ".weight_scale", ".g_idx", ".comfy_quant")):
            proxy[k] = v
    return proxy


def load_autoround_base_model(model_path: str, model_name: str):
    sd = load_file(model_path, device="cpu")
    min_broad_matches = max(5, len(sd) // 2)
    for candidate in ("model.diffusion_model.", "diffusion_model.", "net.", "model."):
        matches = sum(1 for k in sd if k.startswith(candidate))
        threshold = 1 if candidate in ("model.diffusion_model.", "diffusion_model.") else min_broad_matches
        if matches >= threshold:
            sd = comfy.utils.state_dict_prefix_replace(sd, {candidate: ""}, filter_keys=True)
            break

    sd = {k.replace(".orig_layer.", "."): v for k, v in sd.items()}

    for k, v in sd.items():
        if k.endswith(".comfy_quant"):
            try:
                qcfg = json.loads(bytes(v.tolist()).decode("utf-8"))
            except Exception:
                qcfg = {}
            if qcfg.get("convrot", False):
                gs = qcfg.get("convrot_groupsize", 256)
                raise NotImplementedError(
                    f"[AutoRoundDiTLoader] {model_name} uses ComfyUI's online Hadamard rotation "
                    f"(convrot=True, convrot_groupsize={gs} on {k}). Please load this checkpoint "
                    "with ComfyUI's built-in Diffusion Model / UNET loader; AutoRoundDiTLoader's "
                    "fused DiT kernels are applied automatically on SeedVR2."
                )

    proxy_sd = build_shape_proxy(sd, bits=4)
    model_config = comfy.model_detection.model_config_from_unet(proxy_sd, "")
    if model_config is None:
        unet_cfg = comfy.model_detection.detect_unet_config(proxy_sd, "")
        raise RuntimeError(
            f"[AutoRoundDiTLoader] Architecture not recognized by ComfyUI for {model_name} | "
            f"unet_cfg={unet_cfg} | keys={list(proxy_sd.keys())[:8]}"
        )

    model_config.set_inference_dtype(torch.bfloat16, torch.bfloat16)
    base_model = model_config.get_model(proxy_sd, "")
    diffusion_model = base_model.diffusion_model

    w4_layers = {}
    w8_layers = {}

    for name, mod in list(diffusion_model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = diffusion_model.get_submodule(parent_name) if parent_name else diffusion_model
        has_bias = (mod.bias is not None) or (f"{name}.bias" in sd)

        if f"{name}.qweight" in sd:
            qw = sd[f"{name}.qweight"]
            if qw.dtype != torch.int32:
                raise ValueError(
                    f"[AutoRoundDiTLoader] Unexpected qweight dtype for {name}: {qw.dtype} (expected torch.int32)"
                )
            expected_qw_shape = (mod.in_features // 8, mod.out_features)
            if mod.in_features % 8 != 0 or tuple(qw.shape) != expected_qw_shape:
                raise ValueError(
                    f"[AutoRoundDiTLoader] Unexpected qweight shape for {name}: "
                    f"{tuple(qw.shape)} != {expected_qw_shape} (expected GPTQ/AutoRound packing)"
                )

            g_idx_key = f"{name}.g_idx"
            if g_idx_key in sd:
                g_idx = sd[g_idx_key]
                if g_idx.numel() > 1 and bool(torch.any(g_idx[1:] < g_idx[:-1])):
                    raise NotImplementedError(
                        f"[AutoRoundDiTLoader] {name} uses permuted g_idx (act_order/desc_act=True), which is not supported."
                    )

            scales_key = f"{name}.scales"
            if scales_key not in sd:
                raise ValueError(f"[AutoRoundDiTLoader] Missing scales tensor for {name}")
            sc = sd[scales_key]
            if sc.ndim != 2 or sc.shape[1] != mod.out_features:
                raise ValueError(
                    f"[AutoRoundDiTLoader] Unexpected scales shape for {name}: "
                    f"{tuple(sc.shape)} (expected (num_groups, {mod.out_features}))"
                )
            num_groups = sc.shape[0]
            if num_groups <= 0 or mod.in_features % num_groups != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] in_features={mod.in_features} is not divisible by num_groups={num_groups} on {name}"
                )

            if mod.out_features % 8 != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] out_features={mod.out_features} is not divisible by 8 on {name}"
                )

            group_size = mod.in_features // num_groups
            if group_size < 32 or group_size % 32 != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] Unsupported group_size={group_size} on {name} (expected multiple of 32 >= 32)"
                )

            qzeros_key = f"{name}.qzeros"
            if qzeros_key in sd:
                qz = sd[qzeros_key]
                expected_qz_shape = (num_groups, mod.out_features // 8)
                if qz.dtype != torch.int32 or tuple(qz.shape) != expected_qz_shape:
                    raise ValueError(
                        f"[AutoRoundDiTLoader] Unexpected qzeros tensor for {name}: "
                        f"dtype={qz.dtype}, shape={tuple(qz.shape)} (expected int32 {expected_qz_shape})"
                    )

            qlinear = TritonW4A16Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                group_size=group_size,
                bias=has_bias,
                empty_init=True,
            )
            qlinear._layer_name = name
            qlinear.register_buffer("qweight", qw)
            qlinear.register_buffer("scales", sc.to(torch.bfloat16))
            if qzeros_key in sd:
                qlinear.register_buffer("qzeros", sd[qzeros_key])
            else:
                qlinear.register_buffer(
                    "qzeros",
                    torch.full((num_groups, mod.out_features // 8), 0x77777777, dtype=torch.int32),
                )
            if f"{name}.bias" in sd:
                qlinear.register_buffer("bias", sd[f"{name}.bias"].to(torch.bfloat16))
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w4_layers[name] = qlinear
        elif f"{name}.weight" in sd and sd[f"{name}.weight"].dtype == torch.int8:
            qlinear = HipW8A8Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                bias=has_bias,
                empty_init=True,
            )
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w8_layers[name] = qlinear

    remapped_sd = {}
    for k, v in sd.items():
        prefix, sep, leaf = k.rpartition(".")
        if sep and prefix in w4_layers and leaf in ("qweight", "qzeros", "scales", "bias", "g_idx"):
            continue
        elif sep and prefix in w8_layers and leaf in ("weight", "weight_scale", "scales", "bias"):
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
        sc = qlinear.weight_scale.reshape(-1).to(torch.float32)
        if sc.numel() == 1:
            sc = sc.repeat(qlinear.out_features)
        elif sc.numel() != qlinear.out_features:
            raise ValueError(
                f"[AutoRoundDiTLoader] Unexpected weight_scale shape for {name}: "
                f"{tuple(qlinear.weight_scale.shape)} (expected 1 or {qlinear.out_features})"
            )
        qlinear.weight_scale = sc
        if qlinear.bias is not None:
            qlinear.bias = qlinear.bias.to(torch.bfloat16)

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
