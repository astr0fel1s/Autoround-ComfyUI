from .anima import apply_anima_spatial_cache


class AutoRoundSpatialCache:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "threshold": ("FLOAT", {"default": 0.85, "min": 0.10, "max": 3.0, "step": 0.05}),
                "min_ratio": ("FLOAT", {"default": 0.30, "min": 0.10, "max": 1.0, "step": 0.05}),
                "max_ratio": ("FLOAT", {"default": 0.85, "min": 0.10, "max": 1.0, "step": 0.05}),
                "warmup_steps": ("INT", {"default": 2, "min": 1, "max": 16, "step": 1}),
                "skip_first_blocks": ("INT", {"default": 2, "min": 0, "max": 12, "step": 1}),
                "skip_last_blocks": ("INT", {"default": 2, "min": 0, "max": 12, "step": 1}),
                "final_step_full": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "taylor_scale": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "taylor_decay": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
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
    ):
        m = model.clone()
        if not apply_anima_spatial_cache(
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
        ):
            dm_name = type(m.model.diffusion_model).__name__
            print(f"[AutoRoundSpatialCache] Architecture not supported or caching disabled ({dm_name}); bypassing.")
            return (model,)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundSpatialCache": AutoRoundSpatialCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundSpatialCache": "AutoRound Spatial Cache (Anima)",
}
