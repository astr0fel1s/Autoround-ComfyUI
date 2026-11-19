import gc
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
        elif not k.endswith((".qzeros", ".scales", ".weight_scale", ".g_idx")):
            proxy[k] = v
    return proxy


def load_autoround_base_model(model_path: str, model_name: str):
    sd = load_file(model_path, device="cpu")
    for candidate in ("model.diffusion_model.", "diffusion_model.", "net.", "model."):
        if any(k.startswith(candidate) for k in sd):
            sd = comfy.utils.state_dict_prefix_replace(sd, {candidate: ""}, filter_keys=True)
            break

    sd = {k.replace(".orig_layer.", "."): v for k, v in sd.items()}

    proxy_sd = build_shape_proxy(sd, bits=4)
    model_config = comfy.model_detection.model_config_from_unet(proxy_sd, "")
    if model_config is None:
        unet_cfg = comfy.model_detection.detect_unet_config(proxy_sd, "")
        raise RuntimeError(
            f"Architettura non riconosciuta da ComfyUI per {model_name} | "
            f"unet_cfg={unet_cfg} | keys={list(proxy_sd.keys())[:8]}"
        )

    model_config.set_inference_dtype(torch.bfloat16, torch.bfloat16)
    base_model = model_config.get_model(proxy_sd, "")
    diffusion_model = base_model.diffusion_model

    w4_layers = {}
    w8_layers = {}
    missing_qzeros = []

    for name, mod in list(diffusion_model.named_modules()):
        if not isinstance(mod, torch.nn.Linear):
            continue
        parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = diffusion_model.get_submodule(parent_name) if parent_name else diffusion_model
        has_bias = (mod.bias is not None) or (f"{name}.bias" in sd)

        if f"{name}.qweight" in sd:
            qw = sd[f"{name}.qweight"]
            expected_qw_shape = (mod.in_features // 8, mod.out_features)
            if tuple(qw.shape) != expected_qw_shape:
                raise ValueError(
                    f"[AutoRoundDiTLoader] Shape qweight inattesa per {name}: "
                    f"{tuple(qw.shape)} != {expected_qw_shape} (atteso packing GPTQ/AutoRound)"
                )

            g_idx_key = f"{name}.g_idx"
            if g_idx_key in sd:
                g_idx = sd[g_idx_key]
                if g_idx.numel() > 1 and bool(torch.any(g_idx[1:] < g_idx[:-1])):
                    raise NotImplementedError(
                        f"[AutoRoundDiTLoader] {name} usa g_idx permutato (act_order/desc_act=True), non supportato."
                    )

            num_groups = sd[f"{name}.scales"].shape[0]
            if mod.in_features % num_groups != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] in_features={mod.in_features} non divisibile per num_groups={num_groups} su {name}"
                )

            if mod.out_features % 8 != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] out_features={mod.out_features} non divisibile per 8 su {name}"
                )

            group_size = mod.in_features // num_groups
            if group_size < 32 or group_size % 32 != 0:
                raise ValueError(
                    f"[AutoRoundDiTLoader] group_size={group_size} non supportata su {name} (atteso multiplo di 32 >= 32)"
                )

            qlinear = TritonW4A16Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                group_size=group_size,
                bias=has_bias,
            )
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w4_layers[name] = qlinear
            if f"{name}.qzeros" not in sd:
                missing_qzeros.append(name)
        elif f"{name}.weight" in sd and sd[f"{name}.weight"].dtype == torch.int8:
            qlinear = HipW8A8Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                bias=has_bias,
            )
            setattr(parent, attr, AutoRoundLinear(qlinear))
            w8_layers[name] = qlinear

    remapped_sd = {}
    for k, v in sd.items():
        prefix, sep, leaf = k.rpartition(".")
        if sep and prefix in w4_layers and leaf in ("qweight", "qzeros", "scales", "bias"):
            remapped_sd[f"{prefix}.qlinear.{leaf}"] = v
        elif sep and prefix in w8_layers and leaf in ("weight", "weight_scale", "scales", "bias"):
            target_leaf = "weight_scale" if leaf in ("weight_scale", "scales") else leaf
            val = v.reshape(-1).to(torch.float32) if target_leaf == "weight_scale" else v
            remapped_sd[f"{prefix}.qlinear.{target_leaf}"] = val
        elif sep and prefix in w4_layers and leaf == "g_idx":
            continue
        else:
            remapped_sd[k] = v

    missing, unexpected = diffusion_model.load_state_dict(remapped_sd, strict=False, assign=True)
    if missing_qzeros:
        missing = [m for m in missing if not any(m == f"{n}.qlinear.qzeros" for n in missing_qzeros)]
    if missing:
        print(f"[AutoRoundDiTLoader] Chiavi mancanti: {missing}")
    if unexpected:
        print(f"[AutoRoundDiTLoader] Chiavi extra ignorate: {unexpected}")

    del sd, proxy_sd, remapped_sd
    gc.collect()

    for name in missing_qzeros:
        w4_layers[name].qzeros.fill_(0x77777777)

    for qlinear in w4_layers.values():
        qlinear.scales = qlinear.scales.to(torch.bfloat16)
        if qlinear.bias is not None:
            qlinear.bias = qlinear.bias.to(torch.bfloat16)

    for name, qlinear in w8_layers.items():
        sc = qlinear.weight_scale.reshape(-1).to(torch.float32)
        if sc.numel() == 1:
            sc = sc.repeat(qlinear.out_features)
        elif sc.numel() != qlinear.out_features:
            raise ValueError(
                f"[AutoRoundDiTLoader] weight_scale shape inattesa per {name}: "
                f"{tuple(qlinear.weight_scale.shape)} (atteso 1 o {qlinear.out_features})"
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
    mode_str = " + ".join(parts) if parts else "0 layer quantizzati"
    print(f"[AutoRoundDiTLoader] Caricati {mode_str} da {model_name}")
    return base_model
