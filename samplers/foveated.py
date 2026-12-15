import math
import torch
from tqdm.auto import trange
import comfy.samplers
import comfy.k_diffusion.sampling as k_sampling
from comfy_api.latest import IO

from .dmd2 import _get_sigma_max, _is_flow_model

try:
    from ..guidance.higs import AttnSaliencyScope, _gaussian_blur_2d, compute_fovea_mask
except ImportError:
    from guidance.higs import AttnSaliencyScope, _gaussian_blur_2d, compute_fovea_mask

_compute_fovea_mask = compute_fovea_mask


@torch.no_grad()
def sample_foveated_flow(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    noise_sampler=None,
    eta: float = 0.15,
    fovea_detail: float = 0.20,
    fovea_eta: float = 0.45,
    multistep_order: float = 0.20,
    fovea_blur_passes: int = 2,
    fovea_spatial_weight: float = 0.25,
    fovea_attn_weight: float = 0.0,
    fovea_mask: torch.Tensor | None = None,
    fovea_mask_weight: float = 0.0,
):
    extra_args = {} if extra_args is None else extra_args
    if noise_sampler is None:
        seed = extra_args.get("seed", None)
        try:
            noise_sampler = k_sampling.default_noise_sampler(x, seed=seed)
        except TypeError:
            noise_sampler = k_sampling.default_noise_sampler(x)

    is_flow = _is_flow_model(model)
    s_in = x.new_ones([x.shape[0]])
    sigma_max = _get_sigma_max(model, sigmas)

    prev_denoised = None
    prev_sigma = None
    fovea_ema = None
    saliency_scope = AttnSaliencyScope.from_model(model) if fovea_attn_weight > 0.0 else None

    try:
        if saliency_scope is not None:
            saliency_scope.attach()

        for i in trange(len(sigmas) - 1, disable=disable):
            sigma_cur = sigmas[i]
            sigma_next = sigmas[i + 1]

            if sigma_cur <= 0:
                continue

            if saliency_scope is not None:
                saliency_scope.begin_step()

            denoised = model(x, sigma_cur * s_in, **extra_args)
            attn_sal = saliency_scope.pop_saliency(denoised.shape) if saliency_scope is not None else None

            if callback is not None:
                callback({
                    "x": x,
                    "i": i,
                    "sigma": sigma_cur,
                    "sigma_hat": sigma_cur,
                    "denoised": denoised,
                })

            cur_sigma_f = float(sigma_cur.item())
            s_norm = cur_sigma_f / sigma_max

            if (
                prev_denoised is not None
                or fovea_spatial_weight > 0.0
                or (fovea_attn_weight > 0.0 and attn_sal is not None)
                or (fovea_mask is not None and fovea_mask_weight > 0.0)
            ):
                m_cur = compute_fovea_mask(
                    denoised,
                    prev_denoised,
                    blur_passes=fovea_blur_passes,
                    spatial_weight=fovea_spatial_weight,
                    attn_saliency=attn_sal,
                    attn_weight=fovea_attn_weight,
                    semantic_mask=fovea_mask,
                    semantic_weight=fovea_mask_weight,
                )
                fovea_ema = m_cur if fovea_ema is None else (0.65 * m_cur + 0.35 * fovea_ema)

            # Foveated high-frequency detail boost in mid-to-late steps (0.04 <= s_norm <= 0.78)
            denoised_eff = denoised
            if fovea_detail > 0.0 and fovea_ema is not None and (0.04 <= s_norm <= 0.78):
                d_f32 = denoised.float()
                d_high = d_f32 - _gaussian_blur_2d(d_f32)
                env = math.sin(math.pi * (s_norm - 0.04) / 0.74)
                boost = (fovea_detail * env) * fovea_ema * d_high
                # APG-style per-sample L2 norm clamp (max 12% of denoised norm)
                b_norm = torch.linalg.vector_norm(boost.flatten(1), dim=1, keepdim=True)
                d_norm = torch.linalg.vector_norm(d_f32.flatten(1), dim=1, keepdim=True)
                limit = 0.12 * d_norm
                scale = (limit / b_norm.clamp(min=1e-8)).clamp(max=1.0)
                boost = boost * scale.view(-1, *([1] * (boost.ndim - 1)))
                denoised_eff = (d_f32 + boost).to(denoised.dtype)

            if sigma_next <= 0:
                x = denoised_eff
                prev_denoised = denoised.detach()
                prev_sigma = cur_sigma_f
                continue

            # Damped 2nd-order multistep correction on step prediction
            if multistep_order > 0.0 and prev_denoised is not None and prev_sigma is not None:
                r = max(0.0, min(1.0, (cur_sigma_f - float(sigma_next.item())) / max(prev_sigma - cur_sigma_f, 1e-6)))
                d_step = (
                    denoised_eff.float() + (0.5 * multistep_order * r) * (denoised_eff.float() - prev_denoised.float())
                ).to(denoised.dtype)
            else:
                d_step = denoised_eff

            if is_flow:
                eps_hat = (x - (1.0 - sigma_cur) * d_step) / sigma_cur
            else:
                eps_hat = (x - d_step) / sigma_cur

            next_norm = float(sigma_next.item()) / sigma_max
            if (len(sigmas) >= 4 and i >= len(sigmas) - 3 and next_norm <= 0.35) or next_norm <= 0.10:
                base_eta = 0.0
            else:
                base_eta = eta * min(1.0, (next_norm - 0.10) / 0.25)

            if base_eta <= 0.0:
                eps_mix = eps_hat
            elif fovea_eta > 0.0 and fovea_ema is not None:
                eta_map = (base_eta * ((1.0 - 0.5 * fovea_eta) + fovea_eta * fovea_ema)).clamp(0.0, 0.95).to(eps_hat.dtype)
                noise = noise_sampler(sigma_cur, sigma_next)
                eps_mix = torch.sqrt((1.0 - eta_map * eta_map).clamp(min=0.0)) * eps_hat + eta_map * noise
            elif base_eta >= 1.0:
                eps_mix = noise_sampler(sigma_cur, sigma_next)
            else:
                eps_mix = (
                    math.sqrt(max(0.0, 1.0 - base_eta * base_eta)) * eps_hat
                    + base_eta * noise_sampler(sigma_cur, sigma_next)
                )

            if is_flow:
                x = (1.0 - sigma_next) * d_step + sigma_next * eps_mix
            else:
                x = d_step + sigma_next * eps_mix

            # Keep raw denoised for next step's velocity/multistep history
            prev_denoised = denoised.detach()
            prev_sigma = cur_sigma_f
    finally:
        if saliency_scope is not None:
            saliency_scope.detach()

    return x


def _make_foveated_preset(eta: float, fovea_detail: float, fovea_eta: float, multistep_order: float):
    @torch.no_grad()
    def _fn(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
        return sample_foveated_flow(
            model,
            x,
            sigmas,
            extra_args=extra_args,
            callback=callback,
            disable=disable,
            noise_sampler=noise_sampler,
            eta=eta,
            fovea_detail=fovea_detail,
            fovea_eta=fovea_eta,
            multistep_order=multistep_order,
        )
    return _fn


_NODE_PRESETS = {
    "ode": (0.00, 0.25, 0.00, 0.25),
    "balanced": (0.15, 0.20, 0.45, 0.20),
    "detail": (0.10, 0.35, 0.55, 0.25),
}

_FOVEATED_PRESETS = {
    "foveated_flow": _NODE_PRESETS["balanced"],
    "foveated_flow_detail": _NODE_PRESETS["detail"],
    "foveated_flow_ode": _NODE_PRESETS["ode"],
}


def register_foveated_samplers():
    ksampler_names = getattr(comfy.samplers, "KSAMPLER_NAMES", None)
    for name, (eta, f_det, f_eta, m_ord) in _FOVEATED_PRESETS.items():
        setattr(k_sampling, f"sample_{name}", _make_foveated_preset(eta, f_det, f_eta, m_ord))
        if name not in comfy.samplers.KSampler.SAMPLERS:
            comfy.samplers.KSampler.SAMPLERS.append(name)
        if isinstance(ksampler_names, list) and name not in ksampler_names:
            ksampler_names.append(name)


class SamplerFoveatedFlow(IO.ComfyNode):
    """V3 Foveated Flow Sampler node with dynamic preset/custom knobs."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SamplerFoveatedFlow",
            display_name="Foveated Flow Sampler",
            category="sampling/custom_sampling/samplers",
            description=(
                "Foveated Flow Sampler (FLSampler-inspired, 1 NFE/step): tracks latent velocity to "
                "focus high-frequency detail and consistency noise on active focal regions (faces, hair, linework) "
                "with damped 2nd-order multistep correction."
            ),
            inputs=[
                IO.DynamicCombo.Input(
                    "preset",
                    options=[
                        IO.DynamicCombo.Option("ode", []),
                        IO.DynamicCombo.Option("balanced", []),
                        IO.DynamicCombo.Option("detail", []),
                        IO.DynamicCombo.Option(
                            "custom",
                            [
                                IO.Float.Input(
                                    "eta",
                                    default=0.10,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Base consistency re-noising weight (0.0 = deterministic ODE).",
                                ),
                                IO.Float.Input(
                                    "fovea_detail",
                                    default=0.25,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="High-frequency detail boost inside active fovea regions (APG norm-clamped).",
                                ),
                                IO.Float.Input(
                                    "fovea_eta",
                                    default=0.45,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Spatially biases consistency noise toward focal zones while keeping smooth backgrounds calmer.",
                                ),
                                IO.Float.Input(
                                    "multistep_order",
                                    default=0.25,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Damped 2nd-order multistep correction strength (0.0 = pure 1st-order Euler).",
                                ),
                                IO.Int.Input(
                                    "fovea_blur_passes",
                                    default=2,
                                    min=1,
                                    max=6,
                                    step=1,
                                    tooltip="Spatial smoothing passes on the latent-velocity fovea mask.",
                                ),
                                IO.Float.Input(
                                    "fovea_spatial_weight",
                                    default=0.25,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Blend weight of local spatial detail energy vs step-to-step velocity in the fovea mask (0.0 = pure velocity, 0.25 = recommended hybrid).",
                                ),
                                IO.Float.Input(
                                    "fovea_attn_weight",
                                    default=0.0,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Optional 0-NFE mid-block attention-saliency blend for Anima/MOSS/Krea2 (0.0 = off; try 0.20-0.30).",
                                ),
                            ],
                        ),
                    ],
                    tooltip=(
                        "Presets: ode (eta=0, detail=0.25, multistep=0.25), "
                        "balanced (eta=0.15, detail=0.20, fovea_eta=0.45, multistep=0.20), "
                        "detail (eta=0.10, detail=0.35, fovea_eta=0.55, multistep=0.25), "
                        "or custom for manual knobs."
                    ),
                ),
                IO.Mask.Input(
                    "fovea_mask",
                    optional=True,
                    tooltip="Optional semantic focus mask (e.g. from AutoRound SAMTok-v2 Regions) blended into the fovea mask.",
                ),
                IO.Float.Input(
                    "fovea_mask_weight",
                    default=0.50,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    optional=True,
                    tooltip="Blend weight of semantic fovea_mask vs dynamic fovea mask (0.0 = ignore mask, 1.0 = pure mask).",
                ),
            ],
            outputs=[IO.Sampler.Output()],
        )

    @classmethod
    def execute(cls, preset, fovea_mask=None, fovea_mask_weight: float = 0.50) -> IO.NodeOutput:
        preset_name = preset.get("preset", "ode") if isinstance(preset, dict) else str(preset)
        if preset_name in _NODE_PRESETS:
            eta, fovea_detail, fovea_eta, multistep_order = _NODE_PRESETS[preset_name]
            fovea_blur_passes = 2
            fovea_spatial_weight = 0.25
            fovea_attn_weight = 0.0
        else:
            cfg = preset if isinstance(preset, dict) else {}
            eta = float(cfg.get("eta", 0.10))
            fovea_detail = float(cfg.get("fovea_detail", 0.25))
            fovea_eta = float(cfg.get("fovea_eta", 0.45))
            multistep_order = float(cfg.get("multistep_order", 0.25))
            fovea_blur_passes = int(cfg.get("fovea_blur_passes", 2))
            fovea_spatial_weight = float(cfg.get("fovea_spatial_weight", 0.25))
            fovea_attn_weight = float(cfg.get("fovea_attn_weight", 0.0))

        return IO.NodeOutput(
            comfy.samplers.KSAMPLER(
                sample_foveated_flow,
                extra_options={
                    "eta": eta,
                    "fovea_detail": fovea_detail,
                    "fovea_eta": fovea_eta,
                    "multistep_order": multistep_order,
                    "fovea_blur_passes": fovea_blur_passes,
                    "fovea_spatial_weight": fovea_spatial_weight,
                    "fovea_attn_weight": fovea_attn_weight,
                    "fovea_mask": fovea_mask,
                    "fovea_mask_weight": float(fovea_mask_weight) if fovea_mask is not None else 0.0,
                },
            )
        )


NODE_CLASS_MAPPINGS = {
    "SamplerFoveatedFlow": SamplerFoveatedFlow,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SamplerFoveatedFlow": "Foveated Flow Sampler",
}
