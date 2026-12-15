from .anima import apply_anima_spatial_cache
from .moss import apply_moss_spatial_cache
from .krea2 import apply_krea2_spatial_cache

_CACHE_BACKENDS = (apply_anima_spatial_cache, apply_moss_spatial_cache, apply_krea2_spatial_cache)


class AutoRoundSpatialCache:
    DESCRIPTION = "Accelerates Anima, MOSS Image, and Krea2 DiT inference by skipping low-velocity spatial image tokens in middle blocks and forecasting skipped tokens with damped 1st-order Spatial TaylorSeer."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.10,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "Accumulated normalized token velocity required before a spatial token is recomputed. Higher = more skipping (faster); lower = higher fidelity. Sweet spot: 0.70-1.10.",
                    },
                ),
                "min_ratio": (
                    "FLOAT",
                    {
                        "default": 0.30,
                        "min": 0.10,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Minimum fraction of spatial tokens always computed per cached step (aligned to 32). Sweet spot: 0.25-0.40.",
                    },
                ),
                "max_ratio": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.10,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Maximum fraction of spatial tokens computed on a cached step before falling back to a full pass. Sweet spot: 0.75-0.90.",
                    },
                ),
                "warmup_steps": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Number of initial full-token steps before caching begins. Keep >= 2 so TaylorSeer has a true velocity estimate on the first sparse step.",
                    },
                ),
                "skip_first_blocks": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Number of early transformer blocks always run at full resolution to preserve global composition. Sweet spot: 2-3.",
                    },
                ),
                "skip_last_blocks": (
                    "INT",
                    {
                        "default": 2,
                        "min": 0,
                        "max": 12,
                        "step": 1,
                        "tooltip": "Number of final transformer blocks always run at full resolution to preserve sharp output detail. Sweet spot: 2-3.",
                    },
                ),
                "final_step_full": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Force the final denoising step to run on all tokens for clean finishing detail (recommended).",
                    },
                ),
            },
            "optional": {
                "taylor_scale": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "1st-order TaylorSeer extrapolation strength for skipped ('cold') tokens. Sweet spot: 0.4-0.6. Set 0.0 for zero-order hold with zero extra VRAM.",
                    },
                ),
                "taylor_decay": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Per-step velocity damping for tokens that remain cold across consecutive steps (keeps extrapolation bounded). Sweet spot: 0.4-0.6.",
                    },
                ),
                "priority_mask": (
                    "MASK",
                    {
                        "tooltip": "Optional semantic focus mask (e.g. from AutoRound SAMTok-v2 Regions): tokens inside this mask are never skipped on cached steps.",
                    },
                ),
                "anchor_stride": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 16,
                        "step": 1,
                        "tooltip": "Rotating 2D anchor grid stride (0 = off; 4 = force 1/16th rotating background anchors every step to preserve global lighting coherence).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "AutoRound"

    def patch(
        self,
        model,
        threshold,
        min_ratio,
        max_ratio,
        warmup_steps,
        skip_first_blocks,
        skip_last_blocks,
        final_step_full,
        taylor_scale=0.5,
        taylor_decay=0.5,
        priority_mask=None,
        anchor_stride=4,
    ):
        m = model.clone()
        for backend_fn in _CACHE_BACKENDS:
            if backend_fn(
                m,
                threshold=threshold,
                min_ratio=min_ratio,
                max_ratio=max_ratio,
                warmup_steps=warmup_steps,
                skip_first_blocks=skip_first_blocks,
                skip_last_blocks=skip_last_blocks,
                final_step_full=final_step_full,
                taylor_scale=taylor_scale,
                taylor_decay=taylor_decay,
                priority_mask=priority_mask,
                anchor_stride=anchor_stride,
            ):
                return (m,)
        dm_name = type(m.model.diffusion_model).__name__
        print(f"[AutoRoundSpatialCache] Architecture not supported or caching disabled ({dm_name}); bypassing.")
        return (model,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundSpatialCache": AutoRoundSpatialCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundSpatialCache": "AutoRound Spatial Cache (Anima / MOSS / Krea2)",
}
