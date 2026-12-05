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


def _normalize_spatial_energy(energy: torch.Tensor, blur_passes: int = 2) -> torch.Tensor:
    """Smooth spatial energy and normalize per-sample to [0, 1] via 95th percentile."""
    e = energy.float()
    for _ in range(max(1, int(blur_passes))):
        e = _gaussian_blur_2d(e)

    b = e.shape[0]
    flat = e.reshape(b, -1)
    lo = flat.amin(dim=1, keepdim=True)
    n_elem = flat.shape[1]
    if n_elem > 1:
        if n_elem <= 1_000_000:
            hi = torch.quantile(flat, 0.95, dim=1, keepdim=True)
        else:
            k = max(1, min(n_elem, int(0.95 * (n_elem - 1)) + 1))
            hi = flat.kthvalue(k, dim=1, keepdim=True).values
    else:
        hi = flat.amax(dim=1, keepdim=True)

    span = hi - lo
    view_shape = (b, 1) + (1,) * (e.ndim - 2)
    lo_v = lo.view(view_shape)
    span_v = span.clamp(min=1e-8).view(view_shape)
    m = ((e - lo_v) / span_v).clamp(0.0, 1.0)
    valid = (span > 1e-8).to(e.dtype).view(view_shape)
    return m * valid


def compute_fovea_mask(
    denoised: torch.Tensor,
    prev_denoised: torch.Tensor | None = None,
    blur_passes: int = 2,
    spatial_weight: float = 0.25,
) -> torch.Tensor:
    """Build smooth hybrid spatial focus mask M in [0, 1] from raw denoised latents (4D/5D)."""
    d_f32 = denoised.float()
    sw = max(0.0, min(1.0, float(spatial_weight)))

    m_spatial = None
    if sw > 0.0:
        d_hp = d_f32 - _gaussian_blur_2d(d_f32)
        m_spatial = _normalize_spatial_energy(d_hp.abs().mean(dim=1, keepdim=True), blur_passes=blur_passes)

    if prev_denoised is None:
        if m_spatial is None:
            return torch.zeros((d_f32.shape[0], 1) + d_f32.shape[2:], device=d_f32.device, dtype=torch.float32)
        # Damp step-0 spatial mask so noisy initial latents are never over-boosted
        m = min(sw, 0.35) * m_spatial
        return m * m * (3.0 - 2.0 * m)

    vel = (d_f32 - prev_denoised.float()).pow(2).mean(dim=1, keepdim=True).sqrt()
    m_vel = _normalize_spatial_energy(vel, blur_passes=blur_passes)
    m = m_vel if m_spatial is None else ((1.0 - sw) * m_vel + sw * m_spatial)
    return m * m * (3.0 - 2.0 * m)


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
    fovea_strength: float = 0.0,
    fovea_spatial_weight: float = 0.25,
    fovea_blur_passes: int = 2,
) -> None:
    ms = model_patcher.get_model_object("model_sampling")
    sigma_max = max(float(ms.sigma_max), 1e-6)
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))

    state = {
        "ema": None,
        "last_sigma": None,
        "prev_denoised": None,
        "fovea_ema": None,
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
            raw_f32 = denoised.detach().float().clone()
            state["ema"] = raw_f32
            state["prev_denoised"] = raw_f32
            state["last_sigma"] = cur_sigma
            state["fovea_ema"] = (
                compute_fovea_mask(
                    denoised,
                    None,
                    blur_passes=fovea_blur_passes,
                    spatial_weight=fovea_spatial_weight,
                )
                if fovea_strength > 0.0
                else None
            )
            return denoised

        prev_ema = state["ema"]
        out = denoised

        if fovea_strength > 0.0 and cur_sigma < state["last_sigma"] - 1e-6 and cur_sigma >= end_sigma - 1e-5:
            m_cur = compute_fovea_mask(
                denoised,
                state["prev_denoised"],
                blur_passes=fovea_blur_passes,
                spatial_weight=fovea_spatial_weight,
            )
            state["fovea_ema"] = m_cur if state["fovea_ema"] is None else (0.65 * m_cur + 0.35 * state["fovea_ema"])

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

            fovea_active = fovea_strength > 0.0 and state["fovea_ema"] is not None
            if w_low_mult != 1.0 or w_high_mult != 1.0 or fovea_active:
                delta_low = _gaussian_blur_2d(delta)
                delta_high = delta - delta_low
                if fovea_active:
                    fs = max(0.0, min(1.0, float(fovea_strength)))
                    fovea_gain = (1.0 - 0.75 * fs) + fs * state["fovea_ema"]
                    delta_high = delta_high * fovea_gain
                delta = w_low_mult * delta_low + w_high_mult * delta_high

            update = w_higs * delta
            if max_norm_ratio > 0.0:
                u_norm = torch.linalg.vector_norm(update.flatten(1), dim=1, keepdim=True)
                d_norm = torch.linalg.vector_norm(d_f32.flatten(1), dim=1, keepdim=True)
                limit = max_norm_ratio * d_norm
                scale = (limit / u_norm.clamp(min=1e-8)).clamp(max=1.0)
                update = update * scale.view(-1, *([1] * (update.ndim - 1)))

            out = (d_f32 + update).to(denoised.dtype)

        # Advance EMA and raw prev_denoised with step-size-invariant decay when sigma moves forward
        if cur_sigma < state["last_sigma"] - 1e-6:
            dt_norm = (state["last_sigma"] - cur_sigma) / sigma_max
            alpha_eff = 1.0 - (1.0 - ema_alpha) ** (dt_norm / 0.125)
            raw_f32 = denoised.detach().float()
            state["ema"] = alpha_eff * raw_f32 + (1.0 - alpha_eff) * prev_ema
            state["prev_denoised"] = raw_f32
            state["last_sigma"] = cur_sigma

        return out

    def _clear_state(*_args):
        state["ema"] = None
        state["last_sigma"] = None
        state["prev_denoised"] = None
        state["fovea_ema"] = None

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
                "fovea_strength": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Foveated HiGS: weights high-frequency detail guidance toward active focal regions while keeping smooth backgrounds calmer (0.0 = uniform HiGS).",
                    },
                ),
                "fovea_spatial_weight": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend of local spatial detail energy vs step-to-step velocity in the Foveated HiGS mask.",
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
        fovea_strength=0.0,
        fovea_spatial_weight=0.25,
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
            fovea_strength=fovea_strength,
            fovea_spatial_weight=fovea_spatial_weight,
        )
        return (m,)

NODE_CLASS_MAPPINGS = {
    "AutoRoundHiGS": AutoRoundHiGS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundHiGS": "AutoRound HiGS (History-Guided Sampling)",
}
