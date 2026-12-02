import torch
import comfy.patcher_extension
from .higs import _gaussian_blur_2d


def _extract_sigma(timestep) -> float:
    if isinstance(timestep, torch.Tensor):
        return float(timestep.reshape(-1)[0].item())
    if hasattr(timestep, "__len__"):
        return float(timestep[0])
    return float(timestep)


def apply_cfg_cache(
    model_patcher,
    cache_interval: int = 2,
    warmup_steps: int = 2,
    start_percent: float = 0.0,
    end_percent: float = 0.75,
    extrapolate_scale: float = 0.25,
    high_freq_boost: float = 1.05,
) -> None:
    """Register FasterCache uncond-delta caching + Guidance Interval on a ModelPatcher."""
    ms = model_patcher.get_model_object("model_sampling")
    start_sigma = float(ms.percent_to_sigma(start_percent))
    end_sigma = float(ms.percent_to_sigma(end_percent))

    state = {
        "last_shape": None,
        "last_device": None,
        "last_sigma": None,
        "active_step": -1,
        "steps_since_refresh": 0,
        "delta_prev": None,
        "delta_prev2": None,
        "last_delta_est": None,
        "sigma_prev": None,
        "sigma_prev2": None,
    }

    def _clear_state(*_args):
        state["last_shape"] = None
        state["last_device"] = None
        state["last_sigma"] = None
        state["active_step"] = -1
        state["steps_since_refresh"] = 0
        state["delta_prev"] = None
        state["delta_prev2"] = None
        state["last_delta_est"] = None
        state["sigma_prev"] = None
        state["sigma_prev2"] = None

    def _calc_cond_batch_wrapper(executor, model, conds, x_in, timestep, model_options):
        if conds is None or len(conds) != 2 or conds[0] is None or conds[1] is None:
            return executor(model, conds, x_in, timestep, model_options)

        cur_sigma = _extract_sigma(timestep)
        x_shape = tuple(x_in.shape)
        x_device = x_in.device

        if (
            state["last_shape"] != x_shape
            or state["last_device"] != x_device
            or state["last_sigma"] is None
            or cur_sigma > state["last_sigma"] + 1e-6
        ):
            _clear_state()
            state["last_shape"] = x_shape
            state["last_device"] = x_device

        is_same_sigma = (
            state["last_sigma"] is not None and abs(cur_sigma - state["last_sigma"]) <= 1e-6
        )
        state["last_sigma"] = cur_sigma

        in_interval = (end_sigma - 1e-5) <= cur_sigma <= (start_sigma + 1e-5)
        if not in_interval:
            # Guidance Interval: skip uncond pass and drop to effective CFG=1.0
            out = executor(model, [conds[0], None], x_in, timestep, model_options)
            out[1] = out[0]
            return out

        if not is_same_sigma:
            state["active_step"] += 1

        need_refresh = (
            cache_interval <= 1
            or state["delta_prev"] is None
            or state["active_step"] < warmup_steps
            or (not is_same_sigma and state["steps_since_refresh"] >= cache_interval)
        )

        if need_refresh:
            out = executor(model, conds, x_in, timestep, model_options)
            delta = (out[0] - out[1]).detach().float()
            state["last_delta_est"] = None
            if not is_same_sigma:
                state["delta_prev2"] = state["delta_prev"]
                state["sigma_prev2"] = state["sigma_prev"]
                state["delta_prev"] = delta
                state["sigma_prev"] = cur_sigma
                state["steps_since_refresh"] = 1
            else:
                state["delta_prev"] = delta
                state["sigma_prev"] = cur_sigma
            return out

        out = executor(model, [conds[0], None], x_in, timestep, model_options)
        if is_same_sigma and state["last_delta_est"] is not None:
            delta_est = state["last_delta_est"]
        else:
            delta_est = state["delta_prev"]

            if (
                extrapolate_scale > 0.0
                and not is_same_sigma
                and state["delta_prev2"] is not None
                and state["sigma_prev"] is not None
                and state["sigma_prev2"] is not None
            ):
                prev_dt = state["sigma_prev2"] - state["sigma_prev"]
                if prev_dt > 1e-6:
                    dt_ratio = max(0.0, min(1.5, (state["sigma_prev"] - cur_sigma) / prev_dt))
                    delta_est = delta_est + (extrapolate_scale * dt_ratio) * (
                        state["delta_prev"] - state["delta_prev2"]
                    )

            if high_freq_boost != 1.0:
                delta_low = _gaussian_blur_2d(delta_est)
                delta_est = delta_low + high_freq_boost * (delta_est - delta_low)

            state["last_delta_est"] = delta_est

        out[1] = out[0] - delta_est.to(dtype=out[0].dtype, device=out[0].device)
        if not is_same_sigma:
            state["steps_since_refresh"] += 1
        return out

    _calc_cond_batch_wrapper._state = state

    model_patcher.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.CALC_COND_BATCH,
        "autoround_cfg_cache",
        _calc_cond_batch_wrapper,
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_CLEANUP, "autoround_cfg_cache", _clear_state
    )
    model_patcher.add_callback_with_key(
        comfy.patcher_extension.CallbacksMP.ON_DETACH, "autoround_cfg_cache", _clear_state
    )


class AutoRoundCFGCache:
    DESCRIPTION = (
        "FasterCache + Guidance Interval for true CFG > 1: skips redundant unconditional DiT "
        "passes by caching/extrapolating (cond - uncond) with optional high-frequency boost, "
        "and drops smoothly to CFG=1 outside [start_percent, end_percent]."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "cache_interval": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Run full cond+uncond every N steps inside the guidance interval (1 = no caching, 2 = skip every other uncond pass).",
                    },
                ),
                "warmup_steps": (
                    "INT",
                    {
                        "default": 2,
                        "min": 1,
                        "max": 10,
                        "step": 1,
                        "tooltip": "Initial steps inside the guidance interval to compute full cond+uncond before caching starts.",
                    },
                ),
                "start_percent": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where CFG starts applying (before this, drops to CFG=1).",
                    },
                ),
                "end_percent": (
                    "FLOAT",
                    {
                        "default": 0.75,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Sampling progress (0.0-1.0) where CFG stops (after this, drops to CFG=1 for fast final refinement).",
                    },
                ),
            },
            "optional": {
                "extrapolate_scale": (
                    "FLOAT",
                    {
                        "default": 0.25,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Linear extrapolation weight along recent (cond - uncond) trajectory on cached steps (0.0 = pure hold).",
                    },
                ),
                "high_freq_boost": (
                    "FLOAT",
                    {
                        "default": 1.05,
                        "min": 0.5,
                        "max": 1.5,
                        "step": 0.05,
                        "tooltip": "Multiplier on high-frequency spatial components of cached CFG delta to preserve fine detail.",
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
        cache_interval=2,
        warmup_steps=2,
        start_percent=0.0,
        end_percent=0.75,
        extrapolate_scale=0.25,
        high_freq_boost=1.05,
    ):
        if cache_interval <= 1 and start_percent <= 0.0 and end_percent >= 1.0:
            return (model,)
        m = model.clone()
        apply_cfg_cache(
            m,
            cache_interval=cache_interval,
            warmup_steps=warmup_steps,
            start_percent=start_percent,
            end_percent=end_percent,
            extrapolate_scale=extrapolate_scale,
            high_freq_boost=high_freq_boost,
        )
        return (m,)


NODE_CLASS_MAPPINGS = {
    "AutoRoundCFGCache": AutoRoundCFGCache,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AutoRoundCFGCache": "AutoRound CFG Cache (FasterCache + Interval)",
}
