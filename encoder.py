import gc
import json
import os
import torch
import folder_paths
import comfy.model_management
from .backends import TritonW4A16Linear
from .backends.w8a8_hip import HipW8A8Linear

KREA2_TAP_LAYERS = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35]
KREA2_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
MOSS_TEMPLATE = "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n"

_MODEL_CACHE = {}


def _try_patch_w8a8_module(model, name: str, mod) -> bool:
    if isinstance(mod, HipW8A8Linear):
        return False
    w = getattr(mod, "weight", None)
    sc = getattr(mod, "weight_scale", None)
    if not isinstance(w, torch.Tensor) or not isinstance(sc, torch.Tensor):
        return False
    if w.dtype != torch.int8 or w.ndim != 2:
        return False
    zp = getattr(mod, "weight_zero_point", None)
    if isinstance(zp, torch.Tensor) and zp.numel() > 0 and bool(torch.any(zp != 0)):
        return False

    out_features, in_features = int(w.shape[0]), int(w.shape[1])
    sc_1d = sc.detach()
    if sc_1d.ndim == 2 and sc_1d.shape[1] == 1:
        sc_1d = sc_1d.squeeze(1)
    elif sc_1d.ndim != 1 or sc_1d.shape[0] not in (1, out_features):
        return False

    mod_bias = getattr(mod, "bias", None)
    qlinear = HipW8A8Linear(
        in_features=in_features,
        out_features=out_features,
        bias=(mod_bias is not None),
        empty_init=True,
    )
    qlinear._layer_name = name
    qlinear.register_buffer("weight", w.detach())
    qlinear.register_buffer("weight_scale", sc_1d.to(torch.float32).contiguous())
    if mod_bias is not None:
        qlinear.register_buffer(
            "bias",
            (mod_bias if mod_bias.dtype == torch.bfloat16 else mod_bias.to(torch.bfloat16)).detach(),
        )
    parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, attr, qlinear)
    return True


def _patch_autoround_clip_linears(model) -> int:
    swapped = 0
    verified = False

    for name, mod in list(model.named_modules()):
        if _try_patch_w8a8_module(model, name, mod):
            swapped += 1
            continue
        if getattr(mod, "bits", None) != 4:
            continue
        if not (hasattr(mod, "qweight") and hasattr(mod, "qzeros") and hasattr(mod, "scales")):
            continue

        in_features = getattr(mod, "infeatures", getattr(mod, "in_features", None))
        out_features = getattr(mod, "outfeatures", getattr(mod, "out_features", None))
        group_size = getattr(mod, "group_size", None)
        if not (isinstance(in_features, int) and isinstance(out_features, int) and isinstance(group_size, int)):
            continue
        if in_features % 8 != 0 or out_features % 8 != 0 or group_size < 32 or group_size % 32 != 0 or in_features % group_size != 0:
            continue

        qw = mod.qweight
        qz = mod.qzeros
        sc = mod.scales
        if not qw.is_cuda or qw.dtype != torch.int32 or qz.dtype != torch.int32:
            continue
        if tuple(qw.shape) != (in_features // 8, out_features):
            continue
        if tuple(qz.shape) != (in_features // group_size, out_features // 8):
            continue
        if tuple(sc.shape) != (in_features // group_size, out_features):
            continue

        g_idx = getattr(mod, "g_idx", None)
        if g_idx is not None and g_idx.numel() > 1 and bool(torch.any(g_idx[1:] < g_idx[:-1])):
            continue

        mod_bias = getattr(mod, "bias", None)
        qlinear = TritonW4A16Linear(
            in_features=in_features,
            out_features=out_features,
            group_size=group_size,
            bias=(mod_bias is not None),
            empty_init=True,
        )
        qlinear._layer_name = name
        qlinear.register_buffer("qweight", qw.detach())
        qlinear.register_buffer("qzeros", qz.detach())
        qlinear.register_buffer("scales", (sc if sc.dtype == torch.bfloat16 else sc.to(torch.bfloat16)).detach())
        if mod_bias is not None:
            qlinear.register_buffer(
                "bias",
                (mod_bias if mod_bias.dtype == torch.bfloat16 else mod_bias.to(torch.bfloat16)).detach(),
            )

        if not verified:
            try:
                with torch.inference_mode():
                    probe = torch.randn((1, in_features), device=qw.device, dtype=torch.bfloat16) * 0.1
                    y_ref = mod(probe).to(torch.float32)
                    y_new = qlinear(probe).to(torch.float32)
                    if torch.isnan(y_new).any():
                        raise ValueError("NaN in TritonW4A16Linear probe")
                    rel_err = (y_ref - y_new).abs().max() / (y_ref.abs().max() + 1e-5)
                    if rel_err > 0.05:
                        raise ValueError(f"rel_err={rel_err.item():.4f} > 0.05")
                verified = True
            except Exception as e:
                print(f"[AutoRoundCLIP] Keeping default AutoRound backend (probe failed on {name}: {e})")
                return 0

        parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, qlinear)
        swapped += 1

    if swapped:
        gc.collect()
    return swapped


def _find_autoround_folders():
    folders = []
    for base_dir in folder_paths.get_folder_paths("text_encoders"):
        if not os.path.isdir(base_dir):
            continue
        seen_realpaths = set()
        for root, dirs, files in os.walk(base_dir, followlinks=True):
            real_root = os.path.realpath(root)
            if real_root in seen_realpaths:
                dirs[:] = []
                continue
            seen_realpaths.add(real_root)
            if "config.json" in files:
                folders.append(os.path.relpath(root, base_dir))
                dirs[:] = []
    return sorted(set(folders)) or ["None"]


def _resolve_folder(rel_path):
    if not rel_path or rel_path == "None":
        raise FileNotFoundError(
            "No AutoRound text encoder folder selected. Place a quantized encoder folder (with config.json) in models/text_encoders/."
        )
    for base_dir in folder_paths.get_folder_paths("text_encoders"):
        candidate = os.path.join(base_dir, rel_path)
        if os.path.isfile(os.path.join(candidate, "config.json")):
            return candidate
    raise FileNotFoundError(f"AutoRound text encoder folder not found: {rel_path}")


def _offload_other_cached_encoders(active_path: str | None) -> bool:
    offloaded = False
    for cached_path, (cached_model, _, _) in _MODEL_CACHE.items():
        if cached_path != active_path:
            first_param = next(cached_model.parameters(), None)
            if first_param is not None and first_param.device.type != "cpu":
                cached_model.to("cpu")
                offloaded = True
    if offloaded:
        comfy.model_management.soft_empty_cache()
    return offloaded


def _ensure_on_device(folder_path: str, model, exec_device):
    _offload_other_cached_encoders(folder_path)
    first_param = next(model.parameters(), None)
    if first_param is not None and first_param.device != exec_device:
        model.to(exec_device)


def _find_krea2_prompt_start(id_list: list[int], im_start_id: int, user_header: list[int]) -> int:
    hdr_len = len(user_header)
    n = len(id_list)
    for i, tok_id in enumerate(id_list):
        if tok_id == im_start_id and i + 1 + hdr_len <= n:
            if id_list[i + 1 : i + 1 + hdr_len] == user_header:
                return i + 1 + hdr_len
    return 0


def is_w8a8_compressed_tensors_folder(folder_path: str) -> bool:
    """Return True if ``folder_path/config.json`` describes an INT8 ``compressed-tensors`` checkpoint."""
    cfg_path = os.path.join(folder_path, "config.json")
    if not os.path.isfile(cfg_path):
        return False
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return False
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != "compressed-tensors":
        return False
    groups = qcfg.get("config_groups")
    if not isinstance(groups, dict):
        return False
    for g in groups.values():
        if not isinstance(g, dict):
            continue
        w_cfg = g.get("weights")
        if isinstance(w_cfg, dict) and w_cfg.get("num_bits") == 8 and w_cfg.get("type") == "int":
            return True
    return False


def _iter_safetensor_files(folder_path: str) -> list[str]:
    index_path = os.path.join(folder_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        seen: list[str] = []
        seen_set: set[str] = set()
        for rel in sorted(set(weight_map.values())):
            full = os.path.join(folder_path, rel)
            if full not in seen_set:
                seen.append(full)
                seen_set.add(full)
        if seen:
            return seen
    single = os.path.join(folder_path, "model.safetensors")
    if os.path.isfile(single):
        return [single]
    raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json found in {folder_path}")


def load_w8a8_hf_model(folder_path: str, load_cls, exec_device, trust_remote_code: bool = False):
    """Load an AutoRound ``llm_compressor`` INT8 (W8A8) HF checkpoint into ``HipW8A8Linear`` without ``compressed-tensors``."""
    from accelerate import init_empty_weights
    from safetensors import safe_open
    from transformers import AutoConfig, GenerationConfig

    cfg = AutoConfig.from_pretrained(folder_path, trust_remote_code=trust_remote_code)
    if hasattr(cfg, "quantization_config"):
        delattr(cfg, "quantization_config")
    if hasattr(cfg, "to_dict") and isinstance(getattr(cfg, "quantization_config", None), dict):
        cfg.quantization_config = None

    shard_files = _iter_safetensor_files(folder_path)
    scale_prefixes: set[str] = set()
    int8_weight_prefixes: set[str] = set()
    for sf in shard_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight_scale"):
                    scale_prefixes.add(k[: -len(".weight_scale")])
                elif k.endswith(".weight") and f.get_slice(k).get_dtype() == "I8":
                    int8_weight_prefixes.add(k[: -len(".weight")])
    quant_prefixes = scale_prefixes & int8_weight_prefixes

    with init_empty_weights(include_buffers=False):
        try:
            model = load_cls.from_config(cfg, dtype=torch.bfloat16, trust_remote_code=trust_remote_code)
        except TypeError:
            model = load_cls.from_config(cfg, trust_remote_code=trust_remote_code)

    swapped = 0
    for name, mod in list(model.named_modules()):
        if isinstance(mod, torch.nn.Linear) and name in quant_prefixes:
            qlinear = HipW8A8Linear(
                in_features=mod.in_features,
                out_features=mod.out_features,
                bias=(mod.bias is not None),
                empty_init=True,
            )
            qlinear._layer_name = name
            parent_name, attr = name.rsplit(".", 1) if "." in name else ("", name)
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, attr, qlinear)
            swapped += 1

    for sf in shard_files:
        shard_sd: dict[str, torch.Tensor] = {}
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".weight_zero_point"):
                    prefix = k[: -len(".weight_zero_point")]
                    if prefix in quant_prefixes:
                        zp = f.get_tensor(k)
                        if zp.numel() > 0 and bool(torch.any(zp != 0)):
                            raise ValueError(
                                f"{folder_path}: asymmetric non-zero weight_zero_point on {prefix!r} is not supported by HipW8A8Linear"
                            )
                        continue
                t = f.get_tensor(k)
                if k.endswith(".weight_scale"):
                    prefix = k[: -len(".weight_scale")]
                    if prefix in quant_prefixes:
                        if t.ndim == 2 and t.shape[1] == 1:
                            t = t.squeeze(1)
                        shard_sd[k] = t.to(device=exec_device, dtype=torch.float32).contiguous()
                        continue
                if k.endswith(".weight") and k[: -len(".weight")] in quant_prefixes:
                    shard_sd[k] = t.to(device=exec_device, dtype=torch.int8).contiguous()
                    continue
                if t.is_floating_point():
                    t = t.to(dtype=torch.bfloat16)
                shard_sd[k] = t.to(device=exec_device)
        model.load_state_dict(shard_sd, strict=False, assign=True)
        del shard_sd

    # Move any non-persistent CPU buffers (e.g. RoPE inv_freq) to exec_device
    for mod in model.modules():
        for buf_name, buf in list(mod._buffers.items()):
            if buf is not None and buf.device != exec_device and buf.device.type != "meta":
                mod._buffers[buf_name] = buf.to(device=exec_device)

    if getattr(cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
        model.tie_weights()

    meta_params = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if meta_params:
        raise RuntimeError(
            f"{folder_path}: W8A8 loader left parameters on meta device: {meta_params[:8]}"
        )

    gen_cfg_path = os.path.join(folder_path, "generation_config.json")
    if os.path.isfile(gen_cfg_path):
        try:
            model.generation_config = GenerationConfig.from_pretrained(folder_path)
        except Exception:
            pass

    model.eval()
    print(f"[AutoRoundW8A8] Loaded {swapped} HipW8A8Linear layers from {os.path.basename(folder_path)}")
    return model


def _get_or_load(folder_path):
    try:
        from .backends.qwen35_triton import install_qwen35_triton_hooks
        install_qwen35_triton_hooks()
    except Exception:
        pass

    if folder_path in _MODEL_CACHE:
        return _MODEL_CACHE[folder_path]

    _offload_other_cached_encoders(folder_path)

    from transformers import AutoModel, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    with open(os.path.join(folder_path, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    archs = cfg.get("architectures", [])
    tokenizer = AutoTokenizer.from_pretrained(folder_path)
    exec_device = comfy.model_management.get_torch_device()

    if "Qwen3VLForConditionalGeneration" in archs or "Qwen3_5ForConditionalGeneration" in archs:
        load_cls = AutoModelForImageTextToText
    elif any(a.endswith("ForCausalLM") for a in archs):
        load_cls = AutoModelForCausalLM
    else:
        load_cls = AutoModel

    if is_w8a8_compressed_tensors_folder(folder_path):
        model = load_w8a8_hf_model(folder_path, load_cls, exec_device)
    else:
        import auto_round  # noqa: F401 - registers AutoRound quantization config

        model = load_cls.from_pretrained(
            folder_path,
            device_map={"": exec_device},
            dtype=torch.bfloat16,
        )
        model.eval()
        swapped = _patch_autoround_clip_linears(model)
        if swapped:
            print(f"[AutoRoundCLIP] Swapped {swapped} quantized layers")

    try:
        processor = AutoProcessor.from_pretrained(folder_path)
    except Exception:
        processor = None

    _MODEL_CACHE[folder_path] = (model, tokenizer, processor)
    return model, tokenizer, processor


class AutoRoundCLIPWrapper:
    """Duck-typed ComfyUI CLIP wrapper compatible with standard CLIPTextEncode."""

    def __init__(self, folder_path, encoder_type, offload_to_cpu=False):
        self.folder_path = folder_path
        self.encoder_type = encoder_type
        self.offload_to_cpu = offload_to_cpu

    def clone(self):
        return AutoRoundCLIPWrapper(self.folder_path, self.encoder_type, self.offload_to_cpu)

    def get_ram_usage(self):
        entry = _MODEL_CACHE.get(self.folder_path)
        if entry is None:
            return 0
        model = entry[0]
        total = 0
        for t in (*model.parameters(), *model.buffers()):
            if t.device.type == "cpu":
                total += t.numel() * t.element_size()
        return total

    def tokenize(self, text, return_word_ids=False, **kwargs):
        return {
            "raw_text": text,
            "skip_template": kwargs.get("skip_template", False),
            "thinking": kwargs.get("thinking", False),
            "system_prompt": kwargs.get("system_prompt", ""),
            "image": kwargs.get("image", None),
            "images": kwargs.get("images", None),
        }

    def generate(
        self,
        tokens,
        do_sample=True,
        max_length=256,
        temperature=1.0,
        top_k=50,
        top_p=0.95,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=None,
        # Accepted for ComfyUI TextGenerate interface compatibility
        presence_penalty=0.0,
        mtp=True,
        **kwargs,
    ):
        from PIL import Image
        model, tokenizer, processor = _get_or_load(self.folder_path)
        exec_device = comfy.model_management.get_torch_device()
        _ensure_on_device(self.folder_path, model, exec_device)

        raw_text = tokens["raw_text"] if isinstance(tokens, dict) else str(tokens)
        skip_template = tokens.get("skip_template", False) if isinstance(tokens, dict) else False
        thinking = tokens.get("thinking", False) if isinstance(tokens, dict) else False
        system_prompt = tokens.get("system_prompt", "") if isinstance(tokens, dict) else ""

        # Collect optional ComfyUI [B, H, W, C] or [H, W, C] image tensors if passed to TextGenerate
        pil_images = []
        if isinstance(tokens, dict):
            raw_imgs = tokens.get("images") or ([] if tokens.get("image") is None else [tokens["image"]])
            if torch.is_tensor(raw_imgs):
                raw_imgs = [raw_imgs]
            for img_tensor in raw_imgs:
                if img_tensor is None:
                    continue
                if img_tensor.ndim == 3:
                    img_tensor = img_tensor.unsqueeze(0)
                for frame in img_tensor:
                    arr = (frame.clamp(0, 1) * 255).to(torch.uint8).cpu().numpy()
                    if arr.ndim == 3 and arr.shape[-1] == 1:
                        arr = arr.squeeze(-1)
                    pil_images.append(Image.fromarray(arr))

        if skip_template or raw_text.startswith("<|im_start|>"):
            formatted = raw_text
        else:
            content = [{"type": "image"} for _ in pil_images] + [{"type": "text", "text": raw_text}]
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content if pil_images else raw_text})
            templater = (
                processor
                if (pil_images and processor is not None and hasattr(processor, "apply_chat_template"))
                else tokenizer
            )
            formatted = templater.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=thinking,
            )

        if pil_images and processor is not None:
            model_inputs = processor(text=[formatted], images=pil_images, return_tensors="pt")
        else:
            model_inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)

        model_inputs = {
            k: (v.to(exec_device, dtype=torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point()
                else v.to(exec_device) if torch.is_tensor(v) else v)
            for k, v in model_inputs.items()
        }
        input_len = model_inputs["input_ids"].shape[1]

        gen_kwargs = {
            "max_new_tokens": max_length,
            "do_sample": do_sample,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs.update({
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
            })
            if min_p and min_p > 0.0:
                gen_kwargs["min_p"] = min_p
        elif repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty

        try:
            with torch.inference_mode():
                if seed is not None:
                    devices = [exec_device] if exec_device.type == "cuda" else []
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(seed)
                        if exec_device.type == "cuda":
                            torch.cuda.manual_seed_all(seed)
                        out = model.generate(**model_inputs, **gen_kwargs)
                else:
                    out = model.generate(**model_inputs, **gen_kwargs)
            return out[0, input_len:].tolist()
        finally:
            if self.offload_to_cpu:
                model.to("cpu")
                comfy.model_management.soft_empty_cache()

    def decode(self, token_ids, skip_special_tokens=True):
        _, tokenizer, _ = _get_or_load(self.folder_path)
        return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict=None, show_pbar=True):
        cond, pooled = self.encode_from_tokens(tokens, return_pooled=True)
        meta = {"pooled_output": pooled}
        if add_dict:
            meta.update(add_dict)
        return [[cond, meta]]

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        raw_text = tokens["raw_text"] if isinstance(tokens, dict) else str(tokens)
        model, tokenizer, _ = _get_or_load(self.folder_path)
        exec_device = comfy.model_management.get_torch_device()
        _ensure_on_device(self.folder_path, model, exec_device)

        try:
            with torch.inference_mode():
                if self.encoder_type == "krea2":
                    formatted = raw_text if raw_text.startswith("<|im_start|>") else KREA2_TEMPLATE.format(raw_text)
                    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
                    input_ids = encoded["input_ids"].to(exec_device)
                    attention_mask = encoded["attention_mask"].to(exec_device)

                    backbone = getattr(model, "model", model)
                    lang_model = getattr(backbone, "language_model", backbone)

                    outputs = lang_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        use_cache=False,
                    )

                    if len(outputs.hidden_states) <= max(KREA2_TAP_LAYERS):
                        raise ValueError(
                            f"[AutoRoundCLIP] Krea2 requires at least {max(KREA2_TAP_LAYERS) + 1} hidden_states, "
                            f"but got {len(outputs.hidden_states)}."
                        )
                    tapped = torch.stack([outputs.hidden_states[k] for k in KREA2_TAP_LAYERS], dim=1)

                    id_list = input_ids[0].tolist()
                    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
                    if im_start_id is None or im_start_id == tokenizer.unk_token_id:
                        im_start_id = 151644
                    user_header = tokenizer.encode("user\n", add_special_tokens=False) or [872, 198]
                    template_end = _find_krea2_prompt_start(id_list, im_start_id, user_header)
                    if tapped.shape[2] <= template_end:
                        template_end = 0

                    tapped = tapped[:, :, template_end:, :]
                    b, n, seq, h = tapped.shape
                    cond = tapped.permute(0, 2, 1, 3).reshape(b, seq, n * h)

                elif self.encoder_type == "moss_image":
                    formatted = raw_text if raw_text.startswith("<|im_start|>") else MOSS_TEMPLATE.format(raw_text.strip())
                    encoded = tokenizer(formatted, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=4096,)
                    input_ids = encoded["input_ids"].to(exec_device)
                    attention_mask = encoded["attention_mask"].to(exec_device)

                    backbone = getattr(model, "model", model)
                    lang_model = getattr(backbone, "language_model", backbone)
                    outputs = lang_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    cond = outputs.last_hidden_state

                else:
                    raise ValueError(f"Unsupported encoder_type: {self.encoder_type}")

                cond = cond.to(device=comfy.model_management.intermediate_device(), dtype=torch.bfloat16)
        finally:
            if self.offload_to_cpu:
                model.to("cpu")
                comfy.model_management.soft_empty_cache()

        if return_dict:
            return {"cond": cond, "pooled_output": None}
        if return_pooled:
            return cond, None
        return cond


class AutoRoundCLIPLoader:
    DESCRIPTION = "Loads AutoRound-quantized Qwen3 / Qwen3-VL text encoders for Krea2 and MOSS Image."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_folder": (
                    _find_autoround_folders(),
                    {"tooltip": "AutoRound-quantized Qwen3/Qwen3-VL folder inside models/text_encoders/."},
                ),
                "type": (
                    ["krea2", "moss_image"],
                    {"tooltip": "Target text encoder integration: krea2 (Qwen3) or moss_image (Qwen3-VL)."},
                ),
                "offload_to_cpu": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Move the quantized text encoder to CPU RAM between runs to save VRAM.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "loaders/AutoRound"

    def load_clip(self, model_folder, type, offload_to_cpu=False):
        full_path = _resolve_folder(model_folder)
        return (AutoRoundCLIPWrapper(full_path, type, offload_to_cpu),)


NODE_CLASS_MAPPINGS = {
    "AutoRoundCLIPLoader": AutoRoundCLIPLoader,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundCLIPLoader": "Load AutoRound CLIP (Krea2 / MOSS)",
}
