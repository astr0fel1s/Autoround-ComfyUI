"""SAMTok-v2 VLM loader, fast latent-to-RGB decoder, target parser, and mask post-processing."""

from __future__ import annotations

import copy
import json
import math
import os
import time
from typing import Any, Optional

import comfy.model_management
import comfy.utils
import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .codec import SAMTokCodec, answer_part, text_to_codes

PRESET_SAMTOK_MODELS = [
    "MSALabPKU/SAMTok-v2-2B",
    "MSALabPKU/SAMTok-v2-0.8B",
    "MSALabPKU/SAMTok-v2-4B",
]
PRESET_TOKENIZER_MODELS = [
    "MSALabPKU/SAMTok-v2-Tokenizer",
]

_VLM_CACHE: dict[str, tuple[Any, Any]] = {}
_CODEC_CACHE: dict[str, SAMTokCodec] = {}

_PREVIEW_PALETTE = (
    (1.00, 0.55, 0.08),
    (0.96, 0.24, 0.62),
    (0.30, 0.96, 0.38),
    (0.98, 0.88, 0.16),
    (0.70, 0.42, 1.00),
    (0.15, 0.82, 0.98),
)


def _scan_model_folders() -> tuple[list[str], list[str]]:
    """Return ``(vlm_folders, tokenizer_folders)`` from ``models/samtok`` and ``models/text_encoders``."""
    vlm_folders: list[str] = []
    tok_folders: list[str] = []

    search_roots: list[str] = []
    models_dir = getattr(folder_paths, "models_dir", None)
    if models_dir:
        samtok_dir = os.path.join(models_dir, "samtok")
        if os.path.isdir(samtok_dir):
            search_roots.append(samtok_dir)
    for base_dir in folder_paths.get_folder_paths("text_encoders"):
        if os.path.isdir(base_dir):
            search_roots.append(base_dir)

    seen_realpaths: set[str] = set()
    for base_dir in search_roots:
        for root, dirs, files in os.walk(base_dir, followlinks=True):
            real_root = os.path.realpath(root)
            if real_root in seen_realpaths:
                dirs[:] = []
                continue
            seen_realpaths.add(real_root)
            if "config.json" not in files:
                continue
            dirs[:] = []
            cfg_path = os.path.join(root, "config.json")
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:
                continue
            model_type = str(cfg.get("model_type", "")).lower()
            if model_type == "region_tokenizer":
                tok_folders.append(root)
            elif "samtok" in os.path.basename(root).lower() or any(
                "Qwen3_5" in a or "Qwen3VL" in a for a in cfg.get("architectures", [])
            ):
                vlm_folders.append(root)

    return sorted(set(vlm_folders)), sorted(set(tok_folders))


def get_samtok_model_choices() -> list[str]:
    local_vlms, _ = _scan_model_folders()
    return PRESET_SAMTOK_MODELS + [p for p in local_vlms if p not in PRESET_SAMTOK_MODELS]


def get_tokenizer_model_choices() -> list[str]:
    _, local_toks = _scan_model_folders()
    return PRESET_TOKENIZER_MODELS + [p for p in local_toks if p not in PRESET_TOKENIZER_MODELS]


def offload_samtok_models() -> None:
    offloaded = False
    for model, _ in _VLM_CACHE.values():
        p = next(model.parameters(), None)
        if p is not None and p.device.type != "cpu":
            model.to("cpu")
            offloaded = True
    for codec in _CODEC_CACHE.values():
        p = next(codec.parameters(), None)
        if p is not None and p.device.type != "cpu":
            codec.to("cpu")
            offloaded = True
    if offloaded:
        comfy.model_management.soft_empty_cache()


def get_or_load_samtok_vlm(model_id_or_path: str, exec_device: torch.device):
    try:
        from ..backends.qwen35_triton import install_qwen35_triton_hooks
        install_qwen35_triton_hooks()
    except Exception:
        pass

    if model_id_or_path not in _VLM_CACHE:
        try:
            from ..encoder import _offload_other_cached_encoders
            _offload_other_cached_encoders(None)
        except Exception:
            pass

        from transformers import AutoModelForImageTextToText, AutoProcessor
        from ..encoder import (
            _patch_autoround_clip_linears,
            is_w8a8_compressed_tensors_folder,
            load_w8a8_hf_model,
        )

        is_local = os.path.isdir(model_id_or_path)
        processor = AutoProcessor.from_pretrained(model_id_or_path, trust_remote_code=True)
        if is_local and is_w8a8_compressed_tensors_folder(model_id_or_path):
            model = load_w8a8_hf_model(
                model_id_or_path,
                AutoModelForImageTextToText,
                exec_device,
                trust_remote_code=True,
            )
        else:
            has_quant = False
            if is_local:
                cfg_path = os.path.join(model_id_or_path, "config.json")
                if os.path.isfile(cfg_path):
                    with open(cfg_path, "r", encoding="utf-8") as f:
                        has_quant = "quantization_config" in json.load(f)
            if has_quant:
                try:
                    import auto_round  # noqa: F401
                except ImportError:
                    pass

            model = AutoModelForImageTextToText.from_pretrained(
                model_id_or_path,
                dtype=torch.bfloat16,
                device_map={"": exec_device},
                trust_remote_code=True,
            )
            model.eval()
            if has_quant:
                try:
                    _patch_autoround_clip_linears(model)
                except Exception:
                    pass
        _VLM_CACHE[model_id_or_path] = (model, processor)
    else:
        model, processor = _VLM_CACHE[model_id_or_path]
        p = next(model.parameters(), None)
        if p is not None and p.device != exec_device:
            model.to(exec_device)

    return _VLM_CACHE[model_id_or_path]


def get_or_load_samtok_codec(tokenizer_id_or_path: str, exec_device: torch.device) -> SAMTokCodec:
    if tokenizer_id_or_path not in _CODEC_CACHE:
        codec = SAMTokCodec.from_pretrained(tokenizer_id_or_path)
        codec.to(exec_device)
        _CODEC_CACHE[tokenizer_id_or_path] = codec
    else:
        codec = _CODEC_CACHE[tokenizer_id_or_path]
        if codec.device != exec_device:
            codec.to(exec_device)
    return codec


def parse_target_spec(spec: str) -> list[dict[str, Any]]:
    """Parse multiline ``target [:: prompt [:: strength]]`` lines."""
    parsed: list[dict[str, Any]] = []
    for raw_line in spec.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("::")]
        target = parts[0]
        if not target:
            continue
        prompt = parts[1] if len(parts) >= 2 else ""
        strength: Optional[float] = None
        if len(parts) >= 3 and parts[2]:
            try:
                strength = float(parts[2])
            except ValueError:
                strength = None
        parsed.append({"target": target, "prompt": prompt, "strength": strength})
    return parsed


def _tensor_to_pil_list(rgb: torch.Tensor) -> list[Image.Image]:
    """Convert ``(B, H, W, 3)`` float tensor in ``[0, 1]`` to PIL RGB images."""
    if rgb.ndim == 5:
        rgb = rgb[:, 0]
    arr = (rgb.detach().float().clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)
    return [Image.fromarray(arr[i], mode="RGB") for i in range(arr.shape[0])]


def _decode_with_taesd_path(samples: torch.Tensor, taesd_path: str, latent_channels: int) -> torch.Tensor:
    from comfy.taesd.taesd import TAESD

    dev = comfy.model_management.get_torch_device()
    taesd = TAESD(None, taesd_path, latent_channels=latent_channels).to(dev)
    with torch.no_grad():
        x_in = samples.to(device=dev, dtype=torch.float32)
        if x_in.ndim == 5:
            x_in = x_in[:, :, 0]
        decoded = taesd.decoder(x_in)
    # TAESD decoder outputs in [0, 1] or [-1, 1] depending on variant; ComfyUI TAESDPreviewerImpl uses clamp(0, 1)
    return decoded.permute(0, 2, 3, 1).clamp(0.0, 1.0).cpu()


def decode_latent_to_pil(
    latent: Optional[dict] = None,
    image: Optional[torch.Tensor] = None,
    vae: Any = None,
    model: Any = None,
    taesd_name: str = "auto",
) -> tuple[list[Image.Image], tuple[int, int]]:
    """Decode ``image`` or ``latent`` into PIL RGB image(s) and return ``(pil_list, (H_pix, W_pix))``."""
    if image is not None:
        pils = _tensor_to_pil_list(image)
        return pils, (pils[0].height, pils[0].width)

    if latent is None or "samples" not in latent:
        raise ValueError("AutoRoundSAMTokRegions requires either `image` or `latent`.")

    samples = latent["samples"]
    lat_h, lat_w = int(samples.shape[-2]), int(samples.shape[-1])
    latent_channels = int(samples.shape[1])

    if vae is not None:
        with torch.no_grad():
            decoded = vae.decode(samples)
        if decoded.ndim == 5:
            decoded = decoded[:, 0]
        pils = _tensor_to_pil_list(decoded)
        return pils, (pils[0].height, pils[0].width)

    # Determine pixel dimensions from model.latent_format if available, else 8x
    scale_factor = 8
    latent_format = None
    if model is not None:
        latent_format = getattr(getattr(model, "model", None), "latent_format", None)
        if latent_format is not None:
            scale_factor = int(getattr(latent_format, "spacial_compression_ratio", 8) or 8)
    target_hw = (lat_h * scale_factor, lat_w * scale_factor)

    if taesd_name and taesd_name not in ("auto", "None"):
        tae_path = folder_paths.get_full_path("vae_approx", taesd_name)
        if tae_path:
            rgb = _decode_with_taesd_path(samples, tae_path, latent_channels)
            pils = _tensor_to_pil_list(rgb)
            return pils, (pils[0].height, pils[0].width)

    if latent_format is not None:
        import latent_preview

        dev = comfy.model_management.get_torch_device()
        previewer = None
        taesd_name_auto = getattr(latent_format, "taesd_decoder_name", None)
        if taesd_name_auto:
            cand = next(
                (fn for fn in folder_paths.get_filename_list("vae_approx") if fn.startswith(taesd_name_auto)),
                None,
            )
            if cand:
                tae_path = folder_paths.get_full_path("vae_approx", cand)
                if tae_path:
                    rgb = _decode_with_taesd_path(samples, tae_path, latent_channels)
                    pils = _tensor_to_pil_list(rgb)
                    return pils, (pils[0].height, pils[0].width)

        if getattr(latent_format, "latent_rgb_factors", None) is not None:
            previewer = latent_preview.Latent2RGBPreviewer(
                latent_format.latent_rgb_factors,
                getattr(latent_format, "latent_rgb_factors_bias", None),
                getattr(latent_format, "latent_rgb_factors_reshape", None),
            )
        if previewer is not None:
            s_for_prev = samples[:, :, 0] if samples.ndim == 5 else samples
            pils: list[Image.Image] = []
            for b in range(s_for_prev.shape[0]):
                pil = previewer.decode_latent_to_preview(s_for_prev[b : b + 1].to(dev))
                if pil.size != (target_hw[1], target_hw[0]):
                    pil = pil.resize((target_hw[1], target_hw[0]), Image.Resampling.BICUBIC)
                pils.append(pil.convert("RGB"))
            return pils, target_hw

    raise ValueError(
        "AutoRoundSAMTokRegions needs either `vae` (e.g. a TAESD/TAEF1/TAEW2_1 loaded via VAELoader), "
        "`model` (for Latent2RGB/vae_approx fallback), `taesd_name`, or `image`."
    )


def _gaussian_blur_mask_2d(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    sigma = max(0.5, radius / 2.0)
    k = max(3, int(math.ceil(radius * 2)) | 1)
    half = k // 2
    coords = torch.arange(-half, half + 1, device=mask.device, dtype=torch.float32)
    kernel_1d = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kh = kernel_1d.view(1, 1, 1, k)
    kv = kernel_1d.view(1, 1, k, 1)
    x = mask.unsqueeze(0).unsqueeze(0).float()
    x = F.conv2d(F.pad(x, (half, half, 0, 0), mode="replicate"), kh)
    x = F.conv2d(F.pad(x, (0, 0, half, half), mode="replicate"), kv)
    return x.squeeze(0).squeeze(0).clamp(0.0, 1.0)


def postprocess_mask(
    logits: torch.Tensor,
    threshold: float = 0.0,
    dilate_px: int = 0,
    feather_px: int = 0,
) -> torch.Tensor:
    """Convert raw logits ``(H, W)`` into a float32 ``[0, 1]`` mask with optional dilation & feathering."""
    m = (logits.float() > threshold).float()
    if dilate_px > 0:
        k = 2 * int(dilate_px) + 1
        m = F.max_pool2d(m.unsqueeze(0).unsqueeze(0), kernel_size=k, stride=1, padding=int(dilate_px)).squeeze(0).squeeze(0)
    if feather_px > 0:
        m = _gaussian_blur_mask_2d(m, int(feather_px))
    return m.clamp(0.0, 1.0)


def format_segmentation_prompt(phrase: str, protocol: str = "std") -> str:
    if protocol == "multi":
        return f"Segment all matching regions, or say none: {phrase}"
    if protocol == "v2":
        return f"Segment all matching COCO instances, or say none: {phrase}"
    if protocol == "res":
        return f"Please segment {phrase} in this image."
    return f"Please segment: {phrase}"


def _build_preview_overlay(image_pil: Image.Image, masks: list[torch.Tensor]) -> torch.Tensor:
    base = torch.from_numpy(np.asarray(image_pil.convert("RGB"), dtype=np.float32) / 255.0)
    if not masks:
        return base.unsqueeze(0)
    overlay = base.clone()
    for idx, m in enumerate(masks):
        m_cpu = m.detach().float().cpu()
        if m_cpu.max().item() <= 1e-4:
            continue
        color = torch.tensor(_PREVIEW_PALETTE[idx % len(_PREVIEW_PALETTE)], dtype=torch.float32).view(1, 1, 3)
        alpha = (m_cpu * 0.35).unsqueeze(-1)
        overlay = overlay * (1.0 - alpha) + color * alpha

        # Draw a crisp 2-3px border outline so masked regions stand out over any background color
        binary = (m_cpu > 0.25).float().unsqueeze(0).unsqueeze(0)
        dilated = F.max_pool2d(binary, kernel_size=5, stride=1, padding=2)
        eroded = -F.max_pool2d(-binary, kernel_size=5, stride=1, padding=2)
        border = (dilated - eroded).clamp(0.0, 1.0).squeeze(0).squeeze(0).unsqueeze(-1)
        overlay = overlay * (1.0 - border * 0.92) + color * (border * 0.92)
    return overlay.clamp(0.0, 1.0).unsqueeze(0)


def _resize_for_vlm(image_pil: Image.Image, max_side: int) -> Image.Image:
    if max_side <= 0:
        return image_pil
    w, h = image_pil.size
    cur_max = max(w, h)
    if cur_max <= max_side:
        return image_pil
    scale = float(max_side) / float(cur_max)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return image_pil.resize((new_w, new_h), Image.Resampling.BICUBIC)


def _common_prefix_len(id_tensors: list[torch.Tensor]) -> int:
    if len(id_tensors) < 2:
        return 0
    min_len = min(int(t.shape[0]) for t in id_tensors)
    ref = id_tensors[0][:min_len]
    common = min_len
    for t in id_tensors[1:]:
        mismatch = (t[:common] != ref[:common]).nonzero(as_tuple=False)
        if mismatch.numel() > 0:
            common = int(mismatch[0].item())
        if common == 0:
            break
    return common


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    try:
        return obj[key]
    except (TypeError, KeyError):
        return getattr(obj, key, default)


def _clone_past_key_values(cache: Any) -> Any:
    return copy.deepcopy(cache)


def apply_exclusive_carveout(masks: list[Optional[torch.Tensor]]) -> list[Optional[torch.Tensor]]:
    """Carve smaller/more-specific masks out of larger overlapping masks smoothly."""
    indexed = [(i, m) for i, m in enumerate(masks) if m is not None]
    if len(indexed) < 2:
        return list(masks)

    out: list[Optional[torch.Tensor]] = list(masks)
    # Smaller area first; break ties by later target index winning
    indexed.sort(key=lambda item: (float(item[1].sum().item()), -item[0]))
    claimed = torch.zeros_like(indexed[0][1], dtype=torch.float32)
    for idx, m in indexed:
        m_f = m.float()
        carved = (m_f * (1.0 - claimed)).clamp(0.0, 1.0)
        out[idx] = carved if carved.max().item() > 1e-4 else None
        claimed = torch.maximum(claimed, m_f.clamp(0.0, 1.0))
    return out


@torch.no_grad()
def segment_targets(
    vlm,
    processor,
    codec: SAMTokCodec,
    image_pil: Image.Image,
    targets: list[dict[str, Any]],
    *,
    prompt_protocol: str = "std",
    enable_thinking: bool = True,
    max_new_tokens: int = 512,
    threshold: float = 0.0,
    dilate_px: int = 0,
    feather_px: int = 0,
    vlm_max_side: int = 512,
    exclusive_regions: bool = True,
) -> tuple[list[Optional[torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Run SAMTok-v2 VLM + codec on ``image_pil`` for all ``targets``.

    Returns ``(per_target_masks, union_mask (1, H, W), preview (1, H, W, 3))``.
    Absent targets yield ``None`` in ``per_target_masks``.
    """
    h, w = image_pil.height, image_pil.width
    if not targets:
        empty = torch.zeros((1, h, w), dtype=torch.float32)
        return [], empty, _build_preview_overlay(image_pil, [])

    t_start = time.perf_counter()
    vlm_image = _resize_for_vlm(image_pil, int(vlm_max_side))
    vlm_device = next(vlm.parameters()).device
    target_spans: list[tuple[int, int]] = []
    all_codes: list[list[int]] = []
    gen_tokens = (
        max(int(max_new_tokens), 512)
        if (enable_thinking or prompt_protocol in ("v2", "multi"))
        else min(int(max_new_tokens), 128)
    )

    encoded_inputs: list[Any] = []
    for item in targets:
        question = format_segmentation_prompt(item["target"], protocol=prompt_protocol)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": vlm_image},
                    {"type": "text", "text": question},
                ],
            }
        ]
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                enable_thinking=enable_thinking,
            )
        except TypeError:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
        encoded_inputs.append(inputs)

    prefix_cache = None
    saved_rope_deltas = None
    used_prefix_cache = False
    if len(encoded_inputs) > 1:
        prefix_len = _common_prefix_len([_get_field(inp, "input_ids")[0] for inp in encoded_inputs])
        if prefix_len > 16 and callable(vlm):
            inp0 = encoded_inputs[0]
            prefix_kwargs: dict[str, Any] = {
                "input_ids": _get_field(inp0, "input_ids")[:, :prefix_len].to(vlm_device),
                "attention_mask": torch.ones((1, prefix_len), dtype=torch.long, device=vlm_device),
                "use_cache": True,
            }
            for mm_key in ("pixel_values", "image_grid_thw", "mm_token_type_ids"):
                val = _get_field(inp0, mm_key)
                if val is not None:
                    if mm_key == "mm_token_type_ids":
                        val = val[:, :prefix_len]
                    prefix_kwargs[mm_key] = val.to(vlm_device)
            try:
                prefill_out = vlm(**prefix_kwargs)
                prefix_cache = getattr(prefill_out, "past_key_values", None)
                backbone = getattr(vlm, "model", None)
                rd = getattr(backbone, "rope_deltas", None) if backbone is not None else None
                saved_rope_deltas = rd.detach().clone() if isinstance(rd, torch.Tensor) else None
                used_prefix_cache = prefix_cache is not None
            except Exception:
                prefix_cache = None
                saved_rope_deltas = None
                used_prefix_cache = False

    gen_snippets: list[str] = []
    for inputs in encoded_inputs:
        input_ids_t = _get_field(inputs, "input_ids")
        prompt_len = int(input_ids_t.shape[1])
        if prefix_cache is not None:
            try:
                backbone = getattr(vlm, "model", None)
                if backbone is not None and saved_rope_deltas is not None:
                    backbone.rope_deltas = saved_rope_deltas.clone()
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids_t.to(vlm_device),
                    "past_key_values": _clone_past_key_values(prefix_cache),
                    "max_new_tokens": gen_tokens,
                    "do_sample": False,
                }
                attn_m = _get_field(inputs, "attention_mask")
                if attn_m is not None:
                    gen_kwargs["attention_mask"] = attn_m.to(vlm_device)
                output_ids = vlm.generate(**gen_kwargs)
            except Exception:
                inputs_dev = inputs.to(vlm_device)
                output_ids = vlm.generate(**inputs_dev, max_new_tokens=gen_tokens, do_sample=False)
        else:
            inputs_dev = inputs.to(vlm_device)
            output_ids = vlm.generate(**inputs_dev, max_new_tokens=gen_tokens, do_sample=False)

        gen_ids = output_ids[0, prompt_len:]
        gen_text = processor.decode(gen_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        gen_snippets.append(" ".join(gen_text.split())[:140])
        codes = text_to_codes(
            answer_part(gen_text),
            codebook_size=codec.codebook_size,
            codebook_depth=codec.codebook_depth,
        )
        start = len(all_codes)
        all_codes.extend(codes)
        target_spans.append((start, len(all_codes)))

    t_vlm = time.perf_counter() - t_start
    if not all_codes:
        print(f"[SAMTok-v2] VLM: {t_vlm:.2f}s (vlm={vlm_image.width}x{vlm_image.height}, prefix_cache={used_prefix_cache}), SAM2: 0.00s")
        for item, snip in zip(targets, gen_snippets):
            print(f"[SAMTok-v2] {item['target']!r}: 0 mask(s) | {snip}")
        empty = torch.zeros((1, h, w), dtype=torch.float32)
        return [None] * len(targets), empty, _build_preview_overlay(image_pil, [])

    t_sam_start = time.perf_counter()
    all_logits = codec.decode_codes(image_pil, all_codes, output_size=(h, w)).cpu()
    t_sam = time.perf_counter() - t_sam_start
    print(
        f"[SAMTok-v2] VLM: {t_vlm:.2f}s (vlm={vlm_image.width}x{vlm_image.height}, prefix_cache={used_prefix_cache}), "
        f"SAM2: {t_sam:.2f}s ({len(all_codes)} mask(s))"
    )

    per_target_masks: list[Optional[torch.Tensor]] = []
    found_masks: list[torch.Tensor] = []
    for item, (start, end), snip in zip(targets, target_spans, gen_snippets):
        n_masks = max(0, end - start)
        if n_masks == 0:
            print(f"[SAMTok-v2] {item['target']!r}: 0 mask(s) | {snip}")
            per_target_masks.append(None)
            continue
        merged_logits = all_logits[start:end].max(dim=0).values
        m = postprocess_mask(
            merged_logits,
            threshold=threshold,
            dilate_px=dilate_px,
            feather_px=feather_px,
        )
        area_pct = float((m > 0.25).float().mean().item()) * 100.0
        print(f"[SAMTok-v2] {item['target']!r}: {n_masks} mask(s), {area_pct:.1f}% area | {snip}")
        if m.max().item() <= 1e-4:
            per_target_masks.append(None)
        else:
            per_target_masks.append(m)
            found_masks.append(m)

    if found_masks:
        union_mask = torch.stack(found_masks, dim=0).max(dim=0).values.unsqueeze(0)
    else:
        union_mask = torch.zeros((1, h, w), dtype=torch.float32)

    if exclusive_regions:
        per_target_masks = apply_exclusive_carveout(per_target_masks)
        preview_masks = [m for m in per_target_masks if m is not None]
    else:
        preview_masks = found_masks

    preview = _build_preview_overlay(image_pil, preview_masks)
    return per_target_masks, union_mask, preview
