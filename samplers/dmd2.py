import math
import torch
from tqdm.auto import trange
import comfy.model_sampling
import comfy.samplers
import comfy.k_diffusion.sampling as k_sampling


def _get_model_sampling(model):
    cur = model
    for _ in range(6):
        ms = getattr(cur, "model_sampling", None)
        if ms is not None:
            return ms
        nxt = getattr(cur, "inner_model", None) or getattr(cur, "model", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return None


def _is_flow_model(model) -> bool:
    return isinstance(_get_model_sampling(model), comfy.model_sampling.CONST)


def _get_sigma_max(model, sigmas) -> float:
    sig0 = float(sigmas[0].item()) if len(sigmas) > 0 else 0.0
    ms = _get_model_sampling(model)
    ms_max = getattr(ms, "sigma_max", None) if ms is not None else None
    if ms_max is not None:
        try:
            ms_max_f = float(ms_max.item() if isinstance(ms_max, torch.Tensor) else ms_max)
            if ms_max_f > 0.0:
                return max(ms_max_f, sig0, 1e-6)
        except (TypeError, ValueError):
            pass
    return max(sig0, 1e-6) if len(sigmas) > 0 else 1.0


@torch.no_grad()
def sample_dmd2_flow(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    noise_sampler=None,
    eta: float = 0.45,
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

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]

        if sigma_cur <= 0:
            continue

        denoised = model(x, sigma_cur * s_in, **extra_args)

        if callback is not None:
            callback({
                "x": x,
                "i": i,
                "sigma": sigma_cur,
                "sigma_hat": sigma_cur,
                "denoised": denoised,
            })

        if sigma_next <= 0:
            x = denoised
            continue

        if is_flow:
            eps_hat = (x - (1.0 - sigma_cur) * denoised) / sigma_cur
        else:
            eps_hat = (x - denoised) / sigma_cur

        # Sigma-aware taper: keep stochastic cleanup on mid-sigmas, lock deterministic Euler on final hop
        next_norm = float(sigma_next.item()) / sigma_max
        if (len(sigmas) >= 4 and i >= len(sigmas) - 3 and next_norm <= 0.35) or next_norm <= 0.10:
            step_eta = 0.0
        else:
            step_eta = eta * min(1.0, (next_norm - 0.10) / 0.25)

        if step_eta <= 0.0:
            eps_mix = eps_hat
        elif step_eta >= 1.0:
            eps_mix = noise_sampler(sigma_cur, sigma_next)
        else:
            eps_mix = (
                math.sqrt(max(0.0, 1.0 - step_eta * step_eta)) * eps_hat
                + step_eta * noise_sampler(sigma_cur, sigma_next)
            )

        if is_flow:
            x = (1.0 - sigma_next) * denoised + sigma_next * eps_mix
        else:
            x = denoised + sigma_next * eps_mix

    return x


def _make_dmd2_preset(eta_val: float):
    @torch.no_grad()
    def _fn(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
        return sample_dmd2_flow(
            model,
            x,
            sigmas,
            extra_args=extra_args,
            callback=callback,
            disable=disable,
            noise_sampler=noise_sampler,
            eta=eta_val,
        )
    return _fn


_PRESETS = {
    "dmd2_flow_low": 0.25,   # mostly Euler (~97% ODE), tight pass-1 adherence
    "dmd2_flow": 0.45,       # sweet-spot hybrid (Euler adherence + LCM smoothness)
    "dmd2_flow_high": 0.75,  # mostly fresh consistency noise, strong latent cleanup
    "dmd2_flow_lcm": 1.00,   # exact flow-matching DMD2/LCM (1-t)*x0 + t*noise
}


def register_dmd2_samplers():
    ksampler_names = getattr(comfy.samplers, "KSAMPLER_NAMES", None)
    for name, eta_val in _PRESETS.items():
        setattr(k_sampling, f"sample_{name}", _make_dmd2_preset(eta_val))
        if name not in comfy.samplers.KSampler.SAMPLERS:
            comfy.samplers.KSampler.SAMPLERS.append(name)
        if isinstance(ksampler_names, list) and name not in ksampler_names:
            ksampler_names.append(name)


class SamplerDMD2Flow:
    DESCRIPTION = "Hybrid Euler/LCM consistency sampler for distilled flow-matching and epsilon models (also registered as dmd2_flow_* presets in KSampler)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "eta": (
                    "FLOAT",
                    {
                        "default": 0.45,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Ancestral/consistency noise injection (0.0 = deterministic Euler, 1.0 = full LCM re-noising). Sweet spot: 0.35-0.55 for 4-8 step distilled models.",
                    },
                ),
            }
        }

    RETURN_TYPES = ("SAMPLER",)
    CATEGORY = "sampling/custom_sampling/samplers"
    FUNCTION = "get_sampler"

    def get_sampler(self, eta: float):
        return (comfy.samplers.KSAMPLER(sample_dmd2_flow, extra_options={"eta": eta}),)

NODE_CLASS_MAPPINGS = {
    "SamplerDMD2Flow": SamplerDMD2Flow,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SamplerDMD2Flow": "DMD2 Flow Sampler",
}
