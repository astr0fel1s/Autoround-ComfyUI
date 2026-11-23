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
            }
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
    ):
        m = model.clone()
        apply_anima_spatial_cache(
            m,
            threshold=threshold,
            min_ratio=min_ratio,
            max_ratio=max_ratio,
            warmup_steps=warmup_steps,
            skip_first_blocks=skip_first_blocks,
            skip_last_blocks=skip_last_blocks,
            final_step_full=final_step_full,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundSpatialCache": AutoRoundSpatialCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundSpatialCache": "AutoRound Spatial Cache (Anima)",
}
