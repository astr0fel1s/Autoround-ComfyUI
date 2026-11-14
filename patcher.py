import torch
import comfy.model_patcher
import comfy.ops
import comfy.utils

_QKV_BRANCH_MAP = {
    ".qkv.weight": ("q", "k", "v"),
    ".to_qkv.weight": ("to_q", "to_k", "to_v"),
    ".qkv_proj.weight": ("q_proj", "k_proj", "v_proj"),
}
_WARNED_UNSUPPORTED_LORA_MODES = set()


class AutoRoundLinear(torch.nn.Module):
    """Wrapper per layer quantizzati AutoRound (W4A16/W8A8) con delta LoRA al volo."""

    def __init__(self, qlinear: torch.nn.Module):
        super().__init__()
        self.qlinear = qlinear
        self.patches = []
        self._merged_lora = None

    @property
    def in_features(self) -> int:
        return self.qlinear.in_features

    @property
    def out_features(self) -> int:
        return self.qlinear.out_features

    @property
    def weight(self) -> torch.Tensor:
        w = self.qlinear.dequantize_weight()
        for lora_up, lora_down, alpha, strength in self.patches:
            if strength == 0:
                continue
            rank = lora_down.shape[0]
            scale = (alpha / rank) * strength
            w = w + (lora_up.to(w.dtype) @ lora_down.to(w.dtype)) * scale
        return w

    @property
    def bias(self):
        return getattr(self.qlinear, "bias", None)

    def merge_patches(self):
        downs = []
        ups = []
        for lora_up, lora_down, alpha, strength in self.patches:
            if strength == 0:
                continue
            scale = (alpha / lora_down.shape[0]) * strength
            downs.append(lora_down.to(torch.bfloat16))
            ups.append(lora_up.to(torch.bfloat16) * scale)

        if not downs:
            self._merged_lora = None
            return

        down_cat = torch.cat(downs, dim=0)  # (total_rank, in_features)
        up_cat = torch.cat(ups, dim=1)      # (out_features, total_rank)
        self._merged_lora = (down_cat.t().contiguous(), up_cat.t().contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.qlinear(x)
        if self._merged_lora is not None:
            down_t, up_t = self._merged_lora
            orig_shape = x.shape
            x_2d = x.reshape(-1, self.in_features)
            x_bf = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
            if down_t.device != x_bf.device:
                down_t = down_t.to(x_bf.device)
                up_t = up_t.to(x_bf.device)
                self._merged_lora = (down_t, up_t)
            # (M, in_features) @ (in_features, total_rank) @ (total_rank, out_features) -> (M, out_features)
            delta = (x_bf @ down_t) @ up_t
            delta = delta.reshape(*orig_shape[:-1], self.out_features)
            out = out + (delta if delta.dtype == out.dtype else delta.to(out.dtype))
        return out


class _CaptureWeight(torch.Tensor):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is torch.nn.functional.linear:
            return args[0]
        if func is torch.Tensor.to:
            return args[0]
        return super().__torch_function__(func, types, args, kwargs or {})


class _ActProxyLinear:
    def __init__(self):
        self.weight = torch.Tensor._make_subclass(_CaptureWeight, torch.empty((1, 1), dtype=torch.bfloat16))
        self.bias = None

    def __call__(self, x, *args, **kwargs):
        return x


_ACT_PROXY = _ActProxyLinear()
_orig_linear_input_act = getattr(comfy.ops, "linear_input_act", None)
if _orig_linear_input_act is not None and not getattr(_orig_linear_input_act, "_autoround_patched", False):
    def _autoround_linear_input_act(linear, input, act="none", *args, **kwargs):
        if isinstance(linear, AutoRoundLinear):
            if act in ("none", None):
                return linear(input)
            activated = _orig_linear_input_act(_ACT_PROXY, input, act, *args, **kwargs)
            return linear(activated)
        return _orig_linear_input_act(linear, input, act, *args, **kwargs)

    _autoround_linear_input_act._autoround_patched = True
    comfy.ops.linear_input_act = _autoround_linear_input_act


class AutoRoundModelPatcher(comfy.model_patcher.ModelPatcher):
    """Instrada le LoRA di ComfyUI (incluse proj.qkv fuse) nei moduli AutoRoundLinear."""

    def patch_model(self, device_to=None, lowvram_model_memory=0, load_weights=True, force_patch_weights=False):
        target_dev = device_to or self.load_device
        self._clear_autoround_patches()
        self._apply_autoround_loras(target_dev)

        saved_patches = {}
        for k in list(self.patches.keys()):
            if self._is_autoround_key(k):
                saved_patches[k] = self.patches.pop(k)
        try:
            res = super().patch_model(
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                load_weights=load_weights,
                force_patch_weights=force_patch_weights,
            )
            if target_dev is not None and lowvram_model_memory == 0:
                self.model.to(target_dev)
            return res
        finally:
            self.patches.update(saved_patches)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        self._clear_autoround_patches()
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

    def _get_ar_module(self, key):
        if not key.endswith(".weight"):
            return None
        mod_path = key[:-7]
        try:
            mod = comfy.utils.get_attr(self.model, mod_path)
            return mod if isinstance(mod, AutoRoundLinear) else None
        except AttributeError:
            return None

    def _get_qkv_modules(self, key):
        for suffix, branches in _QKV_BRANCH_MAP.items():
            if key.endswith(suffix):
                base = key[:-len(suffix)]
                try:
                    mods = [comfy.utils.get_attr(self.model, f"{base}.{b}") for b in branches]
                    return mods if all(isinstance(m, AutoRoundLinear) for m in mods) else None
                except AttributeError:
                    return None
        return None

    def _is_autoround_key(self, key):
        return self._get_ar_module(key) is not None or self._get_qkv_modules(key) is not None

    def _clear_autoround_patches(self):
        for mod in self.model.modules():
            if isinstance(mod, AutoRoundLinear):
                mod.patches.clear()
                mod._merged_lora = None

    def _apply_autoround_loras(self, device):
        for key, patch_list in self.patches.items():
            ar_mod = self._get_ar_module(key)
            qkv_mods = None if ar_mod is not None else self._get_qkv_modules(key)
            if ar_mod is None and qkv_mods is None:
                continue

            for strength_patch, patch_data, strength_model, _, _ in patch_list:
                strength = strength_patch * strength_model
                if strength == 0:
                    continue

                weights = getattr(patch_data, "weights", None)
                if weights is None and isinstance(patch_data, tuple) and len(patch_data) >= 2 and patch_data[0] == "lora":
                    weights = patch_data[1]
                if weights is None:
                    continue

                if len(weights) > 3 and weights[3] is not None and "locon" not in _WARNED_UNSUPPORTED_LORA_MODES:
                    _WARNED_UNSUPPORTED_LORA_MODES.add("locon")
                    print("[AutoRoundDiTLoader] Attenzione: componente LoCon 'mid' ignorata sui layer quantizzati.")
                if len(weights) > 4 and weights[4] is not None and "dora" not in _WARNED_UNSUPPORTED_LORA_MODES:
                    _WARNED_UNSUPPORTED_LORA_MODES.add("dora")
                    print("[AutoRoundDiTLoader] Attenzione: DoRA scale ignorata sui layer quantizzati.")

                up, down, alpha = weights[0], weights[1], weights[2]
                alpha = alpha if alpha is not None else down.shape[0]
                up_dev, down_dev = up.to(device), down.to(device)

                if ar_mod is not None:
                    ar_mod.patches.append((up_dev, down_dev, alpha, strength))
                else:
                    splits = [m.qlinear.out_features for m in qkv_mods]
                    if sum(splits) == up_dev.shape[0]:
                        for m, up_part in zip(qkv_mods, torch.split(up_dev, splits, dim=0)):
                            m.patches.append((up_part, down_dev, alpha, strength))

        for mod in self.model.modules():
            if isinstance(mod, AutoRoundLinear):
                mod.merge_patches()
