import torch


def apply_higs(
    model_patcher,
    w_higs: float = 0.35,
    ema_alpha: float = 0.75,
    eta: float = 0.50,
    start_percent: float = 0.0,
    end_percent: float = 0.85,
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
                delta = (delta - delta_par) + eta * delta_par

            out = (d_f32 + w_higs * delta).to(denoised.dtype)

        # Advance EMA with step-size-invariant decay when sigma moves forward
        if cur_sigma < state["last_sigma"] - 1e-6:
            dt_norm = (state["last_sigma"] - cur_sigma) / sigma_max
            alpha_eff = 1.0 - (1.0 - ema_alpha) ** (dt_norm / 0.125)
            state["ema"] = alpha_eff * denoised.detach().float() + (1.0 - alpha_eff) * prev_ema
            state["last_sigma"] = cur_sigma

        return out

    # disable_cfg1_optimization=False keeps cfg=1.0 fast (no uncond pass!)
    model_patcher.set_model_sampler_post_cfg_function(_post_cfg, disable_cfg1_optimization=False)


class AutoRoundHiGS:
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
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "end_percent": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    CATEGORY = "AutoRound"

    def patch(self, model, w_higs, eta, start_percent, end_percent):
        m = model.clone()
        apply_higs(
            m,
            w_higs=w_higs,
            ema_alpha=0.75,
            eta=eta,
            start_percent=start_percent,
            end_percent=end_percent,
        )
        return (m,)

NODE_CLASS_MAPPINGS = {
    "AutoRoundHiGS": AutoRoundHiGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundHiGS": "AutoRound HiGS (History-Guided Sampling)",
}
