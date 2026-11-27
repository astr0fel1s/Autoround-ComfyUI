from .anima import apply_anima_nag
from .krea2 import apply_krea2_nag
from .moss import apply_moss_nag

_NAG_BACKENDS = (
    apply_anima_nag,
    apply_krea2_nag,
    apply_moss_nag,
)


class AutoRoundNAG:
    DESCRIPTION = "Normalized Attention Guidance (NAG): applies negative text guidance inside cross/joint attention at CFG=1 for Anima, Krea2, and MOSS Image without a second full uncond pass."
    """Applies Normalized Attention Guidance (neg_txt-only) at CFG=1 on supported DiTs."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "nag_negative": ("CONDITIONING",),
                "nag_scale": (
                    "FLOAT",
                    {
                        "default": 3.5,
                        "min": 1.0,
                        "max": 20.0,
                        "step": 0.1,
                        "tooltip": "Guidance extrapolation scale (1.0 disables NAG). Sweet spot: 2.5-5.0.",
                    },
                ),
                "nag_tau": (
                    "FLOAT",
                    {
                        "default": 2.5,
                        "min": 1.0,
                        "max": 10.0,
                        "step": 0.1,
                        "tooltip": "L1 norm clamping ratio relative to positive attention output (prevents overshoot). Sweet spot: 2.0-3.5.",
                    },
                ),
                "nag_alpha": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend factor between clamped NAG output (1.0) and positive output (0.0). Sweet spot: 0.20-0.50.",
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Sampling start percentage where NAG becomes active.",
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Sampling end percentage where NAG stops.",
                    },
                ),
            },
            "optional": {
                "cfg_zero_star": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Project negative branch onto positive branch (CFG-Zero*) before NAG extrapolation.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "AutoRound"

    def apply(self, model, nag_negative, nag_scale, nag_tau, nag_alpha, start_percent, end_percent, cfg_zero_star=False):
        if nag_scale <= 1.0 or nag_alpha <= 0.0 or start_percent >= end_percent or not nag_negative:
            return (model,)

        m = model.clone()
        for backend_fn in _NAG_BACKENDS:
            if backend_fn(m, nag_negative, nag_scale, nag_tau, nag_alpha, start_percent, end_percent, cfg_zero_star=cfg_zero_star):
                return (m,)

        dm_name = type(m.model.diffusion_model).__name__
        print(f"[AutoRoundNAG] Architecture not supported yet ({dm_name}); bypassing.")
        return (model,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundNAG": AutoRoundNAG,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundNAG": "AutoRound NAG (CFG=1 Negative)",
}
