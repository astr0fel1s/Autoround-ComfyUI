"""SAMTok-v2 semantic masking and regional attention nodes for AutoRoundDiTLoader."""

from __future__ import annotations

import logging

import comfy.model_management
import torch

from .regional_xattn import AutoRoundRegionalXAttn
from .vlm import (
    decode_latent_to_pil,
    get_or_load_samtok_codec,
    get_or_load_samtok_vlm,
    get_samtok_model_choices,
    get_tokenizer_model_choices,
    offload_samtok_models,
    parse_target_spec,
    segment_targets,
)


def _encode_regional_prompt(clip, prompt_text: str):
    tokens = clip.tokenize(prompt_text)
    out = clip.encode_from_tokens_scheduled(tokens)
    if isinstance(out, list) and len(out) > 0:
        return out[0]
    raise RuntimeError(f"CLIP encode returned unexpected value for prompt: {prompt_text!r}")


class AutoRoundSAMTokRegions:
    DESCRIPTION = (
        "Segments Pass-1 latents (via TAESD/VAE/Latent2RGB) or images with SAMTok-v2 into "
        "regional CONDITIONING, union MASK, and overlay preview in a single pass."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "samtok_model": (
                    get_samtok_model_choices(),
                    {
                        "default": "MSALabPKU/SAMTok-v2-2B",
                        "tooltip": "SAMTok-v2 VLM checkpoint (2B is the sweet spot for segmentation accuracy vs VRAM).",
                    },
                ),
                "tokenizer_model": (
                    get_tokenizer_model_choices(),
                    {
                        "default": "MSALabPKU/SAMTok-v2-Tokenizer",
                        "tooltip": "SAMTok-v2-Tokenizer codec checkpoint.",
                    },
                ),
                "targets": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": (
                            "hands :: clean detailed hands and fingers\n"
                            "face :: sharp detailed eyes and facial features"
                        ),
                        "tooltip": "One region per line: `target` or `target :: regional prompt` or `target :: prompt :: strength`.",
                    },
                ),
                "default_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05},
                ),
                "dilate_px": (
                    "INT",
                    {"default": 4, "min": 0, "max": 64, "step": 1},
                ),
                "feather_px": (
                    "INT",
                    {"default": 8, "min": 0, "max": 64, "step": 1},
                ),
                "offload_to_cpu": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Offload SAMTok-v2 VLM and codec to CPU after masking."},
                ),
            },
            "optional": {
                "latent": ("LATENT",),
                "vae": ("VAE",),
                "model": ("MODEL",),
                "image": ("IMAGE",),
                "clip": ("CLIP",),
                "prompt_protocol": (
                    ["std", "multi", "v2", "res"],
                    {
                        "default": "std",
                        "tooltip": "std (`Please segment: ...`) for single/specific regions; multi (`Segment all matching regions, or say none: ...`) for absent-target rejection without COCO whole-person bias; v2 for COCO GRES; res for `Please segment ... in this image.`.",
                    },
                ),
                "enable_thinking": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Enable `<think>\\n` reasoning before outputting mask tokens (better for tricky/small targets; disable for fastest direct mask tokens).",
                    },
                ),
                "threshold": ("FLOAT", {"default": 0.0, "min": -6.0, "max": 6.0, "step": 0.1}),
                "vlm_max_side": (
                    "INT",
                    {
                        "default": 512,
                        "min": 256,
                        "max": 1536,
                        "step": 64,
                        "tooltip": "Caps the VLM image size for fast prefill while SAM 2.1 still decodes masks at full resolution (512 is 8-12x faster).",
                    },
                ),
                "exclusive_regions": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Carve smaller/more-specific masks (e.g. hairpin, cube) out of larger overlapping masks (e.g. face, hands) so regional prompts don't compete.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "MASK", "IMAGE")
    RETURN_NAMES = ("regional_cond", "union_mask", "preview")
    FUNCTION = "run"
    CATEGORY = "AutoRound/SAMTok"

    def run(
        self,
        samtok_model: str,
        tokenizer_model: str,
        targets: str,
        default_strength: float = 1.0,
        dilate_px: int = 4,
        feather_px: int = 8,
        offload_to_cpu: bool = True,
        latent=None,
        vae=None,
        model=None,
        image=None,
        clip=None,
        prompt_protocol: str = "std",
        enable_thinking: bool = True,
        threshold: float = 0.0,
        vlm_max_side: int = 512,
        exclusive_regions: bool = True,
    ):
        pils, (h, w) = decode_latent_to_pil(latent=latent, image=image, vae=vae, model=model)
        image_pil = pils[0]
        parsed_targets = parse_target_spec(targets)

        exec_device = comfy.model_management.get_torch_device()
        vlm, processor = get_or_load_samtok_vlm(samtok_model, exec_device)
        codec = get_or_load_samtok_codec(tokenizer_model, exec_device)
        try:
            per_target_masks, union_mask, preview = segment_targets(
                vlm,
                processor,
                codec,
                image_pil,
                parsed_targets,
                prompt_protocol=prompt_protocol,
                enable_thinking=enable_thinking,
                threshold=threshold,
                dilate_px=dilate_px,
                feather_px=feather_px,
                vlm_max_side=vlm_max_side,
                exclusive_regions=exclusive_regions,
            )
        finally:
            if offload_to_cpu:
                offload_samtok_models()

        if clip is None and any(mask_t is not None for mask_t in per_target_masks):
            logging.getLogger(__name__).warning(
                "[AutoRoundDiTLoader][SAMTok] clip is not connected; returning empty regional_cond "
                "(preview and union_mask are still returned)."
            )

        regional_cond = []
        for item, mask_t in zip(parsed_targets, per_target_masks):
            if mask_t is None or clip is None:
                continue
            prompt_text = item["prompt"] or item["target"]
            cond_tensor, cond_meta = _encode_regional_prompt(clip, prompt_text)
            meta = dict(cond_meta) if isinstance(cond_meta, dict) else {}
            meta["mask"] = mask_t.unsqueeze(0)
            meta["mask_strength"] = float(item["strength"] if item["strength"] is not None else default_strength)
            regional_cond.append([cond_tensor, meta])

        return (regional_cond, union_mask, preview)


NODE_CLASS_MAPPINGS = {
    "AutoRoundSAMTokRegions": AutoRoundSAMTokRegions,
    "AutoRoundRegionalXAttn": AutoRoundRegionalXAttn,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundSAMTokRegions": "AutoRound SAMTok-v2 Regions",
    "AutoRoundRegionalXAttn": "AutoRound Regional XAttn",
}

__all__ = [
    "AutoRoundSAMTokRegions",
    "AutoRoundRegionalXAttn",
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
]
