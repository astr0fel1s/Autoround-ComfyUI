import torch
import comfy.model_sampling
import comfy.samplers
from comfy_api.latest import IO


def _smooth_remap_floor(vals: list[float], floor_val: float, top_val: float) -> list[float]:
    """Smoothly remap strictly decreasing [top_val, ..., vals[-1]] so vals[-1] == floor_val."""
    if len(vals) <= 2 or vals[-1] >= floor_val or top_val <= vals[-1] + 1e-8:
        return vals
    old_min = vals[-1]
    span_old = top_val - old_min
    span_new = top_val - floor_val
    out = [vals[0]]
    for v in vals[1:]:
        u = (v - old_min) / span_old
        out.append(floor_val + u * span_new)
    return out


def distilled_detail_scheduler(
    model_sampling,
    steps: int,
    detail_bias: float = 0.70,
    min_sigma_floor: float = 0.075,
    shift_override: float = 0.0,
) -> torch.Tensor:
    """Detail-biased sigma schedule for 4-8 step distilled flow & epsilon models."""
    if steps <= 0:
        return torch.FloatTensor([])

    sigma_max = float(getattr(model_sampling, "sigma_max", 1.0))
    if steps == 1:
        return torch.FloatTensor([sigma_max, 0.0])

    detail_bias = max(0.0, min(1.0, float(detail_bias)))
    min_sigma_floor = max(0.0, min(0.95, float(min_sigma_floor)))
    power = 1.0 + 0.65 * detail_bias
    is_flow = isinstance(model_sampling, comfy.model_sampling.CONST)

    if is_flow:
        s_model = float(getattr(model_sampling, "shift", 1.0))
        s_eff = (
            float(shift_override)
            if shift_override > 0.0
            else (1.0 + (1.0 - detail_bias) * max(0.0, s_model - 1.0))
        )
        norm_sigs = []
        for i in range(steps):
            t_i = (1.0 - i / steps) ** power
            if s_eff > 1.0:
                sig_i = (s_eff * t_i) / (1.0 + (s_eff - 1.0) * t_i)
            else:
                sig_i = t_i
            norm_sigs.append(sig_i)

        if 0.0 < min_sigma_floor < 0.95 and norm_sigs[-1] < min_sigma_floor:
            norm_sigs = _smooth_remap_floor(norm_sigs, min_sigma_floor, norm_sigs[0])

        sigs = [s * sigma_max for s in norm_sigs] + [0.0]
        return torch.FloatTensor(sigs)

    raw_sigs = []
    for i in range(steps):
        t_i = (1.0 - i / steps) ** power
        pct = max(0.0, min(1.0, 1.0 - t_i))
        raw_sigs.append(float(model_sampling.percent_to_sigma(pct)))

    floor_abs = min_sigma_floor * sigma_max
    if 0.0 < min_sigma_floor < 0.95 and raw_sigs[-1] < floor_abs:
        raw_sigs = _smooth_remap_floor(raw_sigs, floor_abs, raw_sigs[0])

    return torch.FloatTensor(raw_sigs + [0.0])


_SCHEDULER_PRESETS = {
    "distilled_detail": (0.70, 0.075),
    "distilled_balanced": (0.45, 0.085),
    "distilled_turbo": (0.55, 0.14),
}

_NODE_PRESETS = {
    "8-step detail": (0.70, 0.075),
    "8-step balanced": (0.45, 0.085),
    "4-step turbo": (0.55, 0.14),
}


def _make_scheduler_fn(bias: float, floor: float):
    def _fn(model_sampling, steps: int) -> torch.Tensor:
        return distilled_detail_scheduler(
            model_sampling,
            steps,
            detail_bias=bias,
            min_sigma_floor=floor,
        )
    return _fn


def register_detail_schedulers():
    handlers = getattr(comfy.samplers, "SCHEDULER_HANDLERS", None)
    names = getattr(comfy.samplers, "SCHEDULER_NAMES", None)
    ksampler_scheds = getattr(comfy.samplers.KSampler, "SCHEDULERS", None)
    handler_cls = getattr(comfy.samplers, "SchedulerHandler", None)

    for name, (bias, floor) in _SCHEDULER_PRESETS.items():
        fn = _make_scheduler_fn(bias, floor)
        if isinstance(handlers, dict) and handler_cls is not None:
            handlers[name] = handler_cls(fn, use_ms=True)
        if isinstance(names, list) and name not in names:
            names.append(name)
        if isinstance(ksampler_scheds, list) and name not in ksampler_scheds:
            ksampler_scheds.append(name)


class DistilledDetailScheduler(IO.ComfyNode):
    """V3 detail-biased sigma scheduler node with dynamic preset/custom knobs."""

    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="DistilledDetailScheduler",
            display_name="AutoRound Distilled Detail Scheduler",
            category="AutoRound/Sampling",
            description=(
                "Detail-biased sigma scheduler for 4-8 step distilled models: allocates more steps "
                "in the mid-to-low detail band (sigma ~0.55->0.08) with a non-wasted final step floor."
            ),
            inputs=[
                IO.Model.Input("model"),
                IO.DynamicCombo.Input(
                    "preset",
                    options=[
                        IO.DynamicCombo.Option("8-step detail", []),
                        IO.DynamicCombo.Option("8-step balanced", []),
                        IO.DynamicCombo.Option("4-step turbo", []),
                        IO.DynamicCombo.Option(
                            "custom",
                            [
                                IO.Float.Input(
                                    "detail_bias",
                                    default=0.70,
                                    min=0.0,
                                    max=1.0,
                                    step=0.05,
                                    tooltip="Concentrates step budget in the mid-to-low detail band and relaxes excess high-sigma shift.",
                                ),
                                IO.Float.Input(
                                    "min_sigma_floor",
                                    default=0.075,
                                    min=0.0,
                                    max=0.5,
                                    step=0.005,
                                    tooltip="Normalized floor on the penultimate sigma so the final step does real texture refinement instead of ~0.01.",
                                ),
                                IO.Float.Input(
                                    "shift_override",
                                    default=0.0,
                                    min=0.0,
                                    max=10.0,
                                    step=0.1,
                                    tooltip="Override flow shift (> 0.0 overrides automatic model shift relaxation).",
                                ),
                            ],
                        ),
                    ],
                    tooltip=(
                        "Preset schedules: 8-step detail (bias=0.70, floor=0.075), "
                        "8-step balanced (bias=0.45, floor=0.085), 4-step turbo (bias=0.55, floor=0.14), "
                        "or custom for manual knobs."
                    ),
                ),
                IO.Int.Input("steps", default=8, min=1, max=1000),
                IO.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01),
            ],
            outputs=[IO.Sigmas.Output()],
        )

    @classmethod
    def execute(cls, model, preset, steps: int, denoise: float) -> IO.NodeOutput:
        if denoise <= 0.0:
            return IO.NodeOutput(torch.FloatTensor([]))

        total_steps = steps if denoise >= 1.0 else max(1, int(steps / denoise))
        preset_name = preset.get("preset", "8-step detail") if isinstance(preset, dict) else str(preset)
        if preset_name in _NODE_PRESETS:
            eff_bias, eff_floor = _NODE_PRESETS[preset_name]
            eff_shift = 0.0
        else:
            cfg = preset if isinstance(preset, dict) else {}
            eff_bias = float(cfg.get("detail_bias", 0.70))
            eff_floor = float(cfg.get("min_sigma_floor", 0.075))
            eff_shift = float(cfg.get("shift_override", 0.0))

        ms = model.get_model_object("model_sampling")
        sigmas = distilled_detail_scheduler(
            ms,
            total_steps,
            detail_bias=eff_bias,
            min_sigma_floor=eff_floor,
            shift_override=eff_shift,
        ).cpu()
        if denoise < 1.0:
            sigmas = sigmas[-(steps + 1):]
        return IO.NodeOutput(sigmas)


NODE_CLASS_MAPPINGS = {
    "DistilledDetailScheduler": DistilledDetailScheduler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "DistilledDetailScheduler": "AutoRound Distilled Detail Scheduler",
}
