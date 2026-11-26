import math
import torch
from tqdm.auto import trange
import comfy.model_sampling
import comfy.samplers
import comfy.k_diffusion.sampling as k_sampling


def _is_flow_model(model) -> bool:
    cur = model
    for _ in range(4):
        ms = getattr(cur, "model_sampling", None)
        if ms is not None:
            return isinstance(ms, comfy.model_sampling.CONST)
        cur = getattr(cur, "inner_model", None)
        if cur is None:
            break
    return False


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

    for i in trange(len(sigmas) - 1, disable=disable):
        sigma_cur = sigmas[i]
        sigma_next = sigmas[i + 1]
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

        if eta <= 0.0:
            eps_mix = eps_hat
        elif eta >= 1.0:
            eps_mix = noise_sampler(sigma_cur, sigma_next)
        else:
            eps_mix = (
                math.sqrt(max(0.0, 1.0 - eta * eta)) * eps_hat
                + eta * noise_sampler(sigma_cur, sigma_next)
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
    "dmd2_flow_low": 0.25,   # mostly Euler, gentle bislerp cleanup
    "dmd2_flow": 0.45,       # sweet-spot hybrid (Euler adherence + LCM smoothness)
    "dmd2_flow_high": 0.75,  # mostly fresh consistency noise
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
