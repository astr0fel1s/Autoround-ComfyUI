import torch
import torch.nn.functional as F
import comfy.patcher_extension


def _gaussian_blur_2d(x: torch.Tensor) -> torch.Tensor:
    """Separable 5-tap binomial Gaussian blur over spatial H, W dims in fp32."""
    if x.ndim not in (4, 5):
        return x
    h, w = x.shape[-2], x.shape[-1]
    if h <= 1 and w <= 1:
        return x
    orig_shape = x.shape
    x_f = x.float().reshape(-1, 1, h, w)
    k1d = x_f.new_tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
    if h >= 2:
        mode_h = "reflect" if h >= 3 else "replicate"
        x_f = F.pad(x_f, (0, 0, 2, 2), mode=mode_h)
        x_f = F.conv2d(x_f, k1d.view(1, 1, 5, 1))
    if w >= 2:
        mode_w = "reflect" if w >= 3 else "replicate"
        x_f = F.pad(x_f, (2, 2, 0, 0), mode=mode_w)
        x_f = F.conv2d(x_f, k1d.view(1, 1, 1, 5))
    return x_f.reshape(orig_shape)


def apply_higs(
    model_patcher,
    w_higs: float = 0.35,
    ema_alpha: float = 0.75,
    eta: float = 0.50,
    start_percent: float = 0.0,
    end_percent: float = 0.85,
    w_low_mult: float = 1.0,
    w_high_mult: float = 1.0,
    max_norm_ratio: float = 0.0,
) -> None:
    ms = model_patcher.get_model_object("model_sampling")
    sigma_max = max(float(ms.sigma_max), 1e-6)
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))

    state = {
        "ema": None,
        "last_sigma": None,
    }

    def _post_cfg(args):
        denoised = args["denoised"]
        sigma = args["sigma"]
        cur_sigma = float(sigma.reshape(-1)[0].item())

        # Reset automatically on new Pass / resolution change / higher sigma
        is_new_run = (
            state["ema"] is None
            or state["ema"].shape != denoised.shape
            or state["ema"].device != denoised.device
            or (state["last_sigma"] is not None and cur_sigma > state["last_sigma"] + 1e-6)
        )
        if is_new_run:
            state["ema"] = denoised.detach().float().clone()
            state["last_sigma"] = cur_sigma
            return denoised

        prev_ema = state["ema"]
        out = denoised

        # Apply guidance inside [end_sigma, start_sigma]
        if w_higs != 0.0 and (end_sigma - 1e-5 <= cur_sigma <= start_sigma + 1e-5):
            d_f32 = denoised.float()
            delta = d_f32 - prev_ema

            # Orthogonal projection (downweights parallel color/brightness boost via eta)
            if eta < 1.0:
                d_flat = delta.flatten(1)
                x_flat = d_f32.flatten(1)
                denom = (x_flat * x_flat).sum(dim=1, keepdim=True).clamp(min=1e-8)
                proj = ((d_flat * x_flat).sum(dim=1, keepdim=True) / denom) * x_flat
                delta_par = proj.view_as(delta)
                delta = delta + (eta - 1.0) * delta_par

            if w_low_mult != 1.0 or w_high_mult != 1.0:
                delta_low = _gaussian_blur_2d(delta)
                delta_high = delta - delta_low
                delta = w_low_mult * delta_low + w_high_mult * delta_high

            update = w_higs * delta
            if max_norm_ratio > 0.0:
                u_norm = torch.linalg.vector_norm(update.flatten(1), dim=1, keepdim=True)
                d_norm = torch.linalg.vector_norm(d_f32.flatten(1), dim=1, keepdim=True)
                limit = max_norm_ratio * d_norm
                scale = (limit / u_norm.clamp(min=1e-8)).clamp(max=1.0)
                update = update * scale.view(-1, *([1] * (update.ndim - 1)))

            out = (d_f32 + update).to(denoised.dtype)

        # Advance EMA with step-size-invariant decay when sigma moves forward
        if cur_sigma < state["last_sigma"] - 1e-6:
            dt_norm = (state["last_sigma"] - cur_sigma) / sigma_max
            alpha_eff = 1.0 - (1.0 - ema_alpha) ** (dt_norm / 0.125)
            state["ema"] = alpha_eff * denoised.detach().float() + (1.0 - alpha_eff) * prev_ema
            state["last_sigma"] = cur_sigma

        return out

    def _clear_state(*_args):
        state["ema"] = None
        state["last_sigma"] = None

    # disable_cfg1_optimization=False keeps cfg=1.0 fast (no uncond pass!)
    model_patcher.set_model_sampler_post_cfg_function(_post_cfg, disable_cfg1_optimization=False)
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_higs", _clear_state
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_higs", _clear_state
    )


class AutoRoundHiGS:
    DESCRIPTION = "History-Guided Sampling (Ortho-HiGS): steers each step away from a step-size-invariant EMA of past predictions for sharper detail and LoRA/style adherence, with optional frequency band scaling and APG norm clamping."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "w_higs": (
                    "FLOAT",
                    {
                        "default": 0.35,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "Detail crispness and LoRA/style adherence (steers away from past-step EMA). Sweet spot: 0.20–0.45 for 4–8 steps, 0.50–1.0 for 20+ steps. Values too high can cause ringing or over-sharpening."
                    },
                ),
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.50,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Controls how much global contrast, brightness, and saturation punch rides along (0 = pure detail, 1 = unfiltered). Try 0.35–0.50; high eta paired with high w_higs can oversaturate or burn highlights."
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where HiGS starts applying.",
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where HiGS stops. Stopping around 0.80-0.85 keeps final textures clean.",
                    },
                ),
            },
            "optional": {
                "w_low_mult": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "Low-frequency (global lighting/structure) multiplier on the HiGS update (1.0 = neutral). Lower (0.3-0.8) to avoid color/contrast shifts while boosting fine detail.",
                    },
                ),
                "w_high_mult": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 3.0,
                        "step": 0.05,
                        "tooltip": "High-frequency (edges/fine textures) multiplier on the HiGS update (1.0 = neutral). Try 1.1-1.5 for extra crispness; pair with max_norm_ratio if artifacts appear.",
                    },
                ),
                "max_norm_ratio": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "tooltip": "APG-style L2 norm clamp on the HiGS update relative to the denoised latent (0.0 = off). Try 0.15-0.35 when pushing w_higs or w_high_mult high to prevent blown-out norms.",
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
        w_higs,
        eta,
        start_percent,
        end_percent,
        w_low_mult=1.0,
        w_high_mult=1.0,
        max_norm_ratio=0.0,
    ):
        if w_higs == 0.0 or start_percent >= end_percent or (w_low_mult == 0.0 and w_high_mult == 0.0):
            return (model,)
        m = model.clone()
        apply_higs(
            m,
            w_higs=w_higs,
            ema_alpha=0.75,
            eta=eta,
            start_percent=start_percent,
            end_percent=end_percent,
            w_low_mult=w_low_mult,
            w_high_mult=w_high_mult,
            max_norm_ratio=max_norm_ratio,
        )
        return (m,)

NODE_CLASS_MAPPINGS = {
    "AutoRoundHiGS": AutoRoundHiGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundHiGS": "AutoRound HiGS (History-Guided Sampling)",
}
