"""Zero-dependency SAMTok-v2 mask decoder built on ``transformers.Sam2Model``.

Decodes discrete SAMTok-v2 object tokens (``<|mt_start|><|mt_XXXX|><|mt_YYYY|><|mt_end|>``)
back into pixel-space mask logits using the ``MSALabPKU/SAMTok-v2-Tokenizer`` weights
without requiring external ``sam2``, ``timm``, or ``hydra`` packages.
"""

from __future__ import annotations

import json
import os
import re
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from transformers import Sam2Config, Sam2Model

MT_START = "<|mt_start|>"
MT_END = "<|mt_end|>"
_CODE_RE = re.compile(r"<\|mt_(\d{4})\|>")
_SPAN_RE = re.compile(re.escape(MT_START) + r"((?:<\|mt_\d{4}\|>)*)" + re.escape(MT_END))

CODEC_RESOLUTION = 1024
_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)

_IGNORED_PREFIXES = (
    "concate.",
    "model.absent_",
    "model.modality_embed.",
    "model.text_encoder.",
    "model.text_proj.",
    "model.sam2_model.sam_mask_encoder.",
    "model.sam2_model.memory_attention.",
    "model.sam2_model.memory_encoder.",
    "model.sam2_model.mask_downsample.",
    "model.sam2_model.maskmem_",
    "model.sam2_model.no_mem_pos_enc",
    "model.sam2_model.no_obj_",
    "model.sam2_model.obj_ptr_",
)

_MASK_DOWNSCALE_MAP = {
    "0": "conv1",
    "1": "layer_norm1",
    "3": "conv2",
    "4": "layer_norm2",
    "6": "conv3",
}

_UPSCALING_MAP = {
    "0": "upscale_conv1",
    "1": "upscale_layer_norm",
    "3": "upscale_conv2",
}

_THREE_LAYER_MLP_MAP = {
    "0": "proj_in",
    "1": "layers.0",
    "2": "proj_out",
}


def answer_part(text: str) -> str:
    """Return the final answer substring after any ``</think>`` block and before EOS markers."""
    text = text.split("<|im_end|>")[0].split("<|endoftext|>")[0]
    return text.rsplit("</think>", 1)[-1]


def text_to_codes(
    text: str,
    codebook_size: int = 2048,
    codebook_depth: int = 2,
) -> list[list[int]]:
    """Parse well-formed ``<|mt_start|>...<|mt_end|>`` spans into ``[[c0, c1], ...]`` indices."""
    masks: list[list[int]] = []
    for span in _SPAN_RE.finditer(text):
        ids = [int(i) for i in _CODE_RE.findall(span.group(1))]
        if len(ids) != codebook_depth or any(i // codebook_size != d for d, i in enumerate(ids)):
            continue
        masks.append([i % codebook_size for i in ids])
    return masks


def build_sam2_hiera_large_config() -> Sam2Config:
    """Build the exact ``facebook/sam2.1-hiera-large`` ``Sam2Config`` used by SAMTok-v2-Tokenizer."""
    return Sam2Config(
        vision_config={
            "model_type": "sam2_vision_model",
            "backbone_channel_list": [1152, 576, 288, 144],
            "backbone_feature_sizes": [[256, 256], [128, 128], [64, 64]],
            "fpn_hidden_size": 256,
            "fpn_kernel_size": 1,
            "fpn_stride": 1,
            "fpn_padding": 0,
            "fpn_top_down_levels": [2, 3],
            "num_feature_levels": 3,
            "hidden_act": "gelu",
            "layer_norm_eps": 1e-6,
            "backbone_config": {
                "model_type": "sam2_hiera_det_model",
                "hidden_size": 144,
                "num_attention_heads": 1,
                "num_channels": 3,
                "image_size": [1024, 1024],
                "embed_dim_per_stage": [144, 288, 576, 1152],
                "blocks_per_stage": [2, 6, 36, 4],
                "global_attention_blocks": [23, 33, 43],
                "num_attention_heads_per_stage": [2, 4, 8, 16],
                "window_size_per_stage": [8, 4, 16, 8],
                "window_positional_embedding_background_size": [7, 7],
                "patch_kernel_size": [7, 7],
                "patch_stride": [4, 4],
                "patch_padding": [3, 3],
                "query_stride": [2, 2],
                "num_query_pool_stages": 3,
                "mlp_ratio": 4.0,
                "hidden_act": "gelu",
                "layer_norm_eps": 1e-6,
            },
        },
        prompt_encoder_config={
            "hidden_act": "gelu",
            "hidden_size": 256,
            "image_size": 1024,
            "layer_norm_eps": 1e-6,
            "mask_input_channels": 16,
            "num_point_embeddings": 4,
            "patch_size": 16,
            "scale": 1,
        },
        mask_decoder_config={
            "attention_downsample_rate": 2,
            "dynamic_multimask_stability_delta": 0.05,
            "dynamic_multimask_stability_thresh": 0.98,
            "dynamic_multimask_via_stability": True,
            "hidden_act": "gelu",
            "hidden_size": 256,
            "iou_head_depth": 3,
            "iou_head_hidden_dim": 256,
            "mlp_dim": 2048,
            "num_attention_heads": 8,
            "num_hidden_layers": 2,
            "num_multimask_outputs": 3,
        },
    )


def _map_sam2_decoder_transformer_key(sub: str) -> Optional[str]:
    if sub.startswith("norm_final_attn."):
        return "mask_decoder.transformer.layer_norm_final_attn." + sub[len("norm_final_attn."):]
    if sub.startswith("final_attn_token_to_image."):
        rest = sub[len("final_attn_token_to_image."):]
        if rest.startswith("out_proj."):
            rest = "o_proj." + rest[len("out_proj."):]
        return "mask_decoder.transformer.final_attn_token_to_image." + rest
    if sub.startswith("layers."):
        parts = sub.split(".")
        # layers.{l}.{comp}.{...}
        layer_idx = parts[1]
        comp = parts[2]
        tail = ".".join(parts[3:])
        if comp in ("norm1", "norm2", "norm3", "norm4"):
            return f"mask_decoder.transformer.layers.{layer_idx}.layer_{comp}.{tail}"
        if comp == "mlp" and len(parts) >= 5 and parts[3] == "layers":
            mapped = "proj_in" if parts[4] == "0" else "proj_out"
            return f"mask_decoder.transformer.layers.{layer_idx}.mlp.{mapped}.{'.'.join(parts[5:])}"
        if comp in ("self_attn", "cross_attn_token_to_image", "cross_attn_image_to_token"):
            if tail.startswith("out_proj."):
                tail = "o_proj." + tail[len("out_proj."):]
            return f"mask_decoder.transformer.layers.{layer_idx}.{comp}.{tail}"
    return None


def convert_samtok_tokenizer_state_dict(
    raw_sd: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split a ``SAMTok-v2-Tokenizer`` state dict into ``(sam2_sd, codec_head_sd)``."""
    sam2_sd: dict[str, torch.Tensor] = {}
    codec_head_sd: dict[str, torch.Tensor] = {}
    point_embeds: dict[int, torch.Tensor] = {}

    for k, v in raw_sd.items():
        if k.startswith("quantizer.codebooks."):
            # quantizer.codebooks.{d}.weight (skip cluster_size_ema / embed_ema)
            parts = k.split(".")
            if len(parts) == 4 and parts[3] == "weight":
                codec_head_sd[f"codebooks.{parts[2]}.weight"] = v
            continue

        if k.startswith("deconcate."):
            codec_head_sd[k] = v
            continue

        if k.startswith(_IGNORED_PREFIXES):
            continue

        if k == "model.sam2_model.no_mem_embed":
            sam2_sd["no_memory_embedding"] = v
            continue

        if k.startswith("model.sam2_model.image_encoder.trunk."):
            sub = k[len("model.sam2_model.image_encoder.trunk."):]
            if sub.startswith("patch_embed.proj."):
                sam2_sd["vision_encoder.backbone.patch_embed.projection." + sub[len("patch_embed.proj."):]] = v
            elif sub in ("pos_embed", "pos_embed_window"):
                sam2_sd["vision_encoder.backbone." + sub] = v
            elif sub.startswith("blocks."):
                parts = sub.split(".")
                blk_idx, comp = parts[1], parts[2]
                tail = ".".join(parts[3:])
                if comp in ("norm1", "norm2"):
                    sam2_sd[f"vision_encoder.backbone.blocks.{blk_idx}.layer_{comp}.{tail}"] = v
                elif comp == "mlp" and len(parts) >= 5 and parts[3] == "layers":
                    mapped = "proj_in" if parts[4] == "0" else "proj_out"
                    sam2_sd[f"vision_encoder.backbone.blocks.{blk_idx}.mlp.{mapped}.{'.'.join(parts[5:])}"] = v
                else:
                    sam2_sd[f"vision_encoder.backbone.{sub}"] = v
            continue

        if k.startswith("model.sam2_model.image_encoder.neck.convs."):
            sub = k[len("model.sam2_model.image_encoder.neck.convs."):]
            parts = sub.split(".")
            # {idx}.conv.{weight|bias}
            if len(parts) == 3 and parts[1] == "conv":
                sam2_sd[f"vision_encoder.neck.convs.{parts[0]}.{parts[2]}"] = v
            continue

        if k.startswith("model.sam2_model.sam_prompt_encoder."):
            sub = k[len("model.sam2_model.sam_prompt_encoder."):]
            if sub == "pe_layer.positional_encoding_gaussian_matrix":
                sam2_sd["shared_image_embedding.positional_embedding"] = v
                sam2_sd["prompt_encoder.shared_embedding.positional_embedding"] = v
            elif sub in ("no_mask_embed.weight", "not_a_point_embed.weight"):
                sam2_sd["prompt_encoder." + sub] = v
            elif sub.startswith("point_embeddings."):
                parts = sub.split(".")
                if len(parts) == 3 and parts[2] == "weight":
                    point_embeds[int(parts[1])] = v
            elif sub.startswith("mask_downscaling."):
                parts = sub.split(".")
                if len(parts) == 3 and parts[1] in _MASK_DOWNSCALE_MAP:
                    sam2_sd[f"prompt_encoder.mask_embed.{_MASK_DOWNSCALE_MAP[parts[1]]}.{parts[2]}"] = v
            continue

        if k.startswith("model.sam2_model.sam_mask_decoder."):
            sub = k[len("model.sam2_model.sam_mask_decoder."):]
            if sub.startswith(("conv_s0.", "conv_s1.", "iou_token.", "mask_tokens.", "obj_score_token.")):
                sam2_sd["mask_decoder." + sub] = v
            elif sub.startswith("output_upscaling."):
                parts = sub.split(".")
                if len(parts) == 3 and parts[1] in _UPSCALING_MAP:
                    sam2_sd[f"mask_decoder.{_UPSCALING_MAP[parts[1]]}.{parts[2]}"] = v
            elif sub.startswith(("iou_prediction_head.layers.", "pred_obj_score_head.layers.")):
                parts = sub.split(".")
                head_name, layer_i, param = parts[0], parts[2], parts[3]
                if layer_i in _THREE_LAYER_MLP_MAP:
                    sam2_sd[f"mask_decoder.{head_name}.{_THREE_LAYER_MLP_MAP[layer_i]}.{param}"] = v
            elif sub.startswith("output_hypernetworks_mlps."):
                parts = sub.split(".")
                # output_hypernetworks_mlps.{j}.layers.{i}.{weight|bias}
                if len(parts) == 5 and parts[2] == "layers" and parts[3] in _THREE_LAYER_MLP_MAP:
                    sam2_sd[
                        f"mask_decoder.output_hypernetworks_mlps.{parts[1]}.{_THREE_LAYER_MLP_MAP[parts[3]]}.{parts[4]}"
                    ] = v
            elif sub.startswith("transformer."):
                mapped = _map_sam2_decoder_transformer_key(sub[len("transformer."):])
                if mapped is not None:
                    sam2_sd[mapped] = v
            continue

    if len(point_embeds) == 4:
        sam2_sd["prompt_encoder.point_embed.weight"] = torch.cat(
            [point_embeds[i] for i in range(4)], dim=0
        )

    return sam2_sd, codec_head_sd


class SAMTokCodec(nn.Module):
    """SAMTok-v2 region-token mask decoder backed by ``transformers.Sam2Model``."""

    def __init__(
        self,
        sam2_config: Optional[Sam2Config] = None,
        codebook_size: int = 2048,
        codebook_depth: int = 2,
        latent_dim: int = 256,
        num_region_tokens: int = 2,
    ):
        super().__init__()
        self.codebook_size = int(codebook_size)
        self.codebook_depth = int(codebook_depth)
        self.latent_dim = int(latent_dim)
        self.num_region_tokens = int(num_region_tokens)

        self.sam2 = Sam2Model(sam2_config or build_sam2_hiera_large_config())
        self.codebooks = nn.ModuleList(
            nn.Embedding(self.codebook_size + 1, self.latent_dim, padding_idx=self.codebook_size)
            for _ in range(self.codebook_depth)
        )
        width = 256 * self.num_region_tokens
        self.deconcate = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, width),
            nn.GELU(),
            nn.Linear(width, width),
        )

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @classmethod
    def from_pretrained(cls, path_or_repo: str) -> "SAMTokCodec":
        if os.path.isdir(path_or_repo):
            cfg_path = os.path.join(path_or_repo, "config.json")
            weights_path = os.path.join(path_or_repo, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download

            cfg_path = hf_hub_download(repo_id=path_or_repo, filename="config.json")
            weights_path = hf_hub_download(repo_id=path_or_repo, filename="model.safetensors")

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        codec = cls(
            sam2_config=build_sam2_hiera_large_config(),
            codebook_size=cfg.get("codebook_size", 2048),
            codebook_depth=cfg.get("codebook_depth", 2),
            latent_dim=cfg.get("latent_dim", 256),
            num_region_tokens=cfg.get("num_region_tokens", 2),
        )
        raw_sd = load_file(weights_path, device="cpu")
        sam2_sd, codec_head_sd = convert_samtok_tokenizer_state_dict(raw_sd)

        missing, unexpected = codec.sam2.load_state_dict(sam2_sd, strict=False)
        if missing or unexpected:
            raise ValueError(
                f"{path_or_repo}: SAM2 state_dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}"
            )
        head_missing, head_unexpected = codec.load_state_dict(
            {**{f"sam2.{k}": v for k, v in sam2_sd.items()}, **codec_head_sd},
            strict=True,
        )
        if head_missing or head_unexpected:
            raise ValueError(
                f"{path_or_repo}: Codec head mismatch: missing={head_missing[:5]}, unexpected={head_unexpected[:5]}"
            )
        codec.eval()
        return codec

    @staticmethod
    def preprocess_pil(image_pil: Image.Image, device: torch.device) -> torch.Tensor:
        arr = np.asarray(
            image_pil.convert("RGB").resize((CODEC_RESOLUTION, CODEC_RESOLUTION), Image.Resampling.BICUBIC),
            dtype=np.float32,
        )
        t = torch.from_numpy(arr / 255.0).permute(2, 0, 1).unsqueeze(0).to(device=device)
        mean = torch.tensor(_IMAGE_MEAN, dtype=t.dtype, device=device).view(1, 3, 1, 1)
        std = torch.tensor(_IMAGE_STD, dtype=t.dtype, device=device).view(1, 3, 1, 1)
        return (t - mean) / std

    @torch.no_grad()
    def decode_codes(
        self,
        image_pil: Image.Image,
        codes: torch.Tensor | Sequence[Sequence[int]],
        output_size: Optional[tuple[int, int]] = None,
        chunk_size: int = 16,
    ) -> torch.Tensor:
        """Decode ``(N, codebook_depth)`` token indices into float32 mask logits ``(N, H, W)``."""
        dev = self.device
        size = output_size or (image_pil.height, image_pil.width)
        if isinstance(codes, torch.Tensor):
            codes_t = codes.to(device=dev, dtype=torch.long)
        else:
            if len(codes) == 0:
                return torch.empty((0, size[0], size[1]), device=dev, dtype=torch.float32)
            codes_t = torch.tensor(codes, device=dev, dtype=torch.long)

        if codes_t.numel() == 0:
            return torch.empty((0, size[0], size[1]), device=dev, dtype=torch.float32)

        pixel_values = self.preprocess_pil(image_pil, dev)
        use_bf16 = dev.type == "cuda"
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                image_embeddings = self.sam2.get_image_embeddings(pixel_values)
        else:
            image_embeddings = self.sam2.get_image_embeddings(pixel_values)

        image_pe = self.sam2.get_image_wide_positional_embeddings().to(device=dev)
        low_res_feats = image_embeddings[-1]
        high_res_feats = image_embeddings[:-1]
        feat_h, feat_w = low_res_feats.shape[-2:]
        no_mask = self.sam2.prompt_encoder.no_mask_embed.weight.view(1, -1, 1, 1).expand(1, -1, feat_h, feat_w)
        not_a_pt = self.sam2.prompt_encoder.not_a_point_embed.weight.view(1, 1, 1, -1)

        out_chunks: list[torch.Tensor] = []
        for start in range(0, codes_t.shape[0], chunk_size):
            chunk = codes_t[start : start + chunk_size]
            n = chunk.shape[0]
            emb = sum(self.codebooks[d](chunk[:, d]).float() for d in range(self.codebook_depth))
            region_embeds = self.deconcate(emb).view(1, n, self.num_region_tokens, -1)
            sparse = torch.cat([not_a_pt.expand(1, n, 1, -1), region_embeds.to(not_a_pt.dtype)], dim=2)

            if use_bf16:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    low_res_multimasks, iou_scores, _, _ = self.sam2.mask_decoder(
                        image_embeddings=low_res_feats,
                        image_positional_embeddings=image_pe,
                        sparse_prompt_embeddings=sparse,
                        dense_prompt_embeddings=no_mask,
                        multimask_output=True,
                        high_resolution_features=high_res_feats,
                    )
            else:
                low_res_multimasks, iou_scores, _, _ = self.sam2.mask_decoder(
                    image_embeddings=low_res_feats,
                    image_positional_embeddings=image_pe,
                    sparse_prompt_embeddings=sparse,
                    dense_prompt_embeddings=no_mask,
                    multimask_output=True,
                    high_resolution_features=high_res_feats,
                )

            best_idx = iou_scores[0].argmax(dim=-1)
            best_masks = low_res_multimasks[0, torch.arange(n, device=dev), best_idx]
            resized = F.interpolate(
                best_masks.unsqueeze(1).float(),
                size=size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)
            out_chunks.append(resized)

        return torch.cat(out_chunks, dim=0)
