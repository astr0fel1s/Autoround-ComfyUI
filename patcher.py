import torch
import comfy.lora
import comfy.model_management
import comfy.model_patcher
import comfy.ops
import comfy.utils
from .backends.w8a8_hip import _apply_residual_torch, can_use_int8_lora_down, int8_lora_down
from .backends import w4a16_triton as _w4_triton
from .backends import w8a8_hip as _w8_hip
from .quirks import QKV_SPECS

_QKV_BRANCH_MAP = {f".{fused}.{leaf}": branches for fused, branches in QKV_SPECS for leaf in ("weight", "bias")}


def _squeeze_1x1(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is not None and t.ndim == 4 and t.shape[2:] == (1, 1):
        return t.squeeze(-1).squeeze(-1)
    return t


def _re_quantize_qlinear(qlinear: torch.nn.Module, w_fp32: torch.Tensor):
    """Re-quantize w_fp32 (out_features, in_features) into AutoRound layer buffers."""
    dev = qlinear.weight.device if hasattr(qlinear, "weight") else qlinear.qweight.device
    w_dev = w_fp32.to(dtype=torch.float32)
    calc_dev = w_dev.device
    N, K = w_dev.shape

    if hasattr(qlinear, "qweight"):  # TritonW4A16Linear
        g = qlinear.group_size
        w_g = w_dev.t().reshape(K // g, g, N)
        w_min = w_g.amin(dim=1)
        w_max = w_g.amax(dim=1)
        scale = ((w_max - w_min) / 15.0).clamp(min=1e-8)
        zp = torch.clamp(torch.round(-w_min / scale), 0, 15).to(torch.int32)
        q_val = torch.clamp(torch.round(w_g / scale[:, None, :]) + zp[:, None, :], 0, 15).to(torch.int32)

        shifts = torch.arange(0, 32, 4, device=calc_dev, dtype=torch.int64)
        qw_packed = (q_val.to(torch.int64).reshape(K // 8, 8, N) << shifts.view(1, 8, 1)).sum(dim=1).to(torch.int32)
        zp_stored = (zp - 1) & 0xF
        qz_packed = (zp_stored.to(torch.int64).reshape(K // g, N // 8, 8) << shifts.view(1, 1, 8)).sum(dim=2).to(torch.int32)

        qlinear.qweight.copy_(qw_packed)
        qlinear.qzeros.copy_(qz_packed)
        qlinear.scales.copy_(scale.to(qlinear.scales.dtype))
        if hasattr(qlinear, "invalidate_caches"):
            qlinear.invalidate_caches()
    else:  # HipW8A8Linear
        if qlinear.weight_scale.numel() == 1:
            max_abs = w_dev.abs().amax().clamp(min=1e-8)
            sc = (max_abs / 127.0).to(torch.float32)
            q_i8 = torch.clamp(torch.round(w_dev / sc), -127, 127).to(torch.int8)
            qlinear.weight.copy_(q_i8)
            qlinear.weight_scale.copy_(sc.view_as(qlinear.weight_scale).to(qlinear.weight_scale.dtype))
        else:
            max_abs = w_dev.abs().amax(dim=1).clamp(min=1e-8)
            sc = (max_abs / 127.0).to(torch.float32)
            q_i8 = torch.clamp(torch.round(w_dev / sc[:, None]), -127, 127).to(torch.int8)
            qlinear.weight.copy_(q_i8)
            qlinear.weight_scale.copy_(sc.view_as(qlinear.weight_scale).to(qlinear.weight_scale.dtype))


def _apply_comfy_patch_to_weight(w_fp32: torch.Tensor, patch_entry, key: str) -> torch.Tensor:
    return comfy.lora.calculate_weight(
        [patch_entry], w_fp32, key, intermediate_dtype=torch.float32
    )


class AutoRoundLinear(torch.nn.Module):
    """Wrapper for AutoRound quantized layers (W4A16/W8A8) with LoRA / LoCon / DoRA / LoKr / LoHa / LyCORIS support."""

    def __init__(self, qlinear: torch.nn.Module):
        super().__init__()
        self.qlinear = qlinear
        self.patches = []
        self.lokr_patches = []
        self.dora_scales = []
        self.dense_patches = []
        self._merged_lora = None
        self._dora_scale = None
        self._orig_quant_state = None
        self._orig_bias = None

    @property
    def in_features(self) -> int:
        return self.qlinear.in_features

    @property
    def out_features(self) -> int:
        return self.qlinear.out_features

    @property
    def weight(self) -> torch.Tensor:
        w = self.qlinear.dequantize_weight()
        if self._merged_lora is not None:
            down_t, up_t = self._merged_lora
            w = w + (up_t.t().to(device=w.device, dtype=w.dtype) @ down_t.t().to(device=w.device, dtype=w.dtype))
        else:
            for lora_up, lora_down, alpha, strength in self.patches:
                if strength == 0:
                    continue
                scale = (float(alpha) / lora_down.shape[0]) * float(strength)
                w = w + (lora_up.to(device=w.device, dtype=w.dtype) @ lora_down.to(device=w.device, dtype=w.dtype)) * scale
        for w1, w2, w2_a, w2_b, scale in self.lokr_patches:
            w2_full = (
                w2.to(device=w.device, dtype=w.dtype)
                if w2 is not None
                else (w2_a.to(device=w.device, dtype=w.dtype) @ w2_b.to(device=w.device, dtype=w.dtype))
            )
            w = w + torch.kron(w1.to(device=w.device, dtype=w.dtype), w2_full) * scale
        if self._dora_scale is not None:
            w = w * self._dora_scale.to(device=w.device, dtype=w.dtype).view(-1, 1)
        return w

    @property
    def bias(self):
        return getattr(self.qlinear, "bias", None)

    @bias.setter
    def bias(self, value):
        self.qlinear.bias = value

    def _backup_bias(self):
        if self._orig_bias is None:
            self._orig_bias = self.qlinear.bias.detach().cpu().clone()

    def restore_bias(self):
        if self._orig_bias is None:
            return
        self.qlinear.bias.copy_(self._orig_bias.to(self.qlinear.bias.device))
        self._orig_bias = None

    def move_adapters_to(self, device):
        device = torch.device(device)
        non_blocking = device.type == "cuda"

        def mv(t):
            if t is None or t.device == device:
                return t
            return t.to(device, non_blocking=non_blocking)

        self.patches = [(mv(up), mv(down), alpha, strength) for up, down, alpha, strength in self.patches]
        self.lokr_patches = [(mv(w1), mv(w2), mv(w2_a), mv(w2_b), scale) for w1, w2, w2_a, w2_b, scale in self.lokr_patches]
        self.dora_scales = [(mv(t[0]), t[1]) if isinstance(t, tuple) else mv(t) for t in self.dora_scales]
        if self._merged_lora is not None:
            self._merged_lora = tuple(mv(t) for t in self._merged_lora)
        self._dora_scale = mv(self._dora_scale)

    def _backup_quant_state(self):
        if self._orig_quant_state is not None:
            return
        if hasattr(self.qlinear, "qweight"):
            self._orig_quant_state = {
                "qweight": self.qlinear.qweight.detach().cpu().clone(),
                "qzeros": self.qlinear.qzeros.detach().cpu().clone(),
                "scales": self.qlinear.scales.detach().cpu().clone(),
            }
        else:
            self._orig_quant_state = {
                "weight": self.qlinear.weight.detach().cpu().clone(),
                "weight_scale": self.qlinear.weight_scale.detach().cpu().clone(),
            }

    def restore_quant_state(self):
        if self._orig_quant_state is None:
            return
        for k, cpu_t in self._orig_quant_state.items():
            buf = getattr(self.qlinear, k)
            buf.copy_(cpu_t.to(buf.device))
        if hasattr(self.qlinear, "invalidate_caches"):
            self.qlinear.invalidate_caches()
        self._orig_quant_state = None

    def merge_patches(self, device=None):
        downs = []
        ups = []
        for lora_up, lora_down, alpha, strength in self.patches:
            if strength == 0:
                continue
            scale = (float(alpha) / lora_down.shape[0]) * float(strength)
            downs.append(lora_down.to(torch.bfloat16))
            ups.append((lora_up.to(torch.float32) * scale).to(torch.bfloat16))

        if not downs:
            self._merged_lora = None
        else:
            down_cat = torch.cat(downs, dim=0)
            up_cat = torch.cat(ups, dim=1)
            self._merged_lora = (down_cat.t().contiguous(), up_cat.t().contiguous())

        if len(self.dora_scales) == 1:
            dora_entry = self.dora_scales[0]
            if isinstance(dora_entry, tuple):
                dora_sc, dora_strength = dora_entry
                use_base_norm = True
            else:
                dora_sc, dora_strength = dora_entry, 1.0
                use_base_norm = False
            ref_dev = device or (
                self._merged_lora[0].device if self._merged_lora
                else (self.qlinear.weight.device if hasattr(self.qlinear, "weight") else self.qlinear.qweight.device)
            )
            w_tot = self.qlinear.dequantize_weight().to(device=ref_dev, dtype=torch.float32)
            if use_base_norm:
                w_norm = w_tot.norm(dim=1) + torch.finfo(torch.float32).eps
                d = dora_sc.to(device=ref_dev, dtype=torch.float32).reshape(-1) / w_norm
                if dora_strength != 1.0 and len(self.patches) == 1 and not self.lokr_patches:
                    alpha_row = (1.0 - dora_strength) + dora_strength * d
                    row_mult = (dora_strength * d) / alpha_row
                    lora_up, lora_down, alpha, _ = self.patches[0]
                    base_scale = float(alpha) / lora_down.shape[0]
                    up_eff = (lora_up.to(device=ref_dev, dtype=torch.float32) * (base_scale * row_mult[:, None])).to(torch.bfloat16)
                    down_eff = lora_down.to(device=ref_dev, dtype=torch.bfloat16)
                    self._merged_lora = (down_eff.t().contiguous(), up_eff.t().contiguous())
                    self._dora_scale = alpha_row.to(torch.bfloat16)
                else:
                    self._dora_scale = d.to(torch.bfloat16)
            else:
                if self._merged_lora is not None:
                    down_t, up_t = self._merged_lora
                    w_tot = w_tot + (up_t.t().to(ref_dev, torch.float32) @ down_t.t().to(ref_dev, torch.float32))
                for w1, w2, w2_a, w2_b, scale in self.lokr_patches:
                    w2_full = (
                        w2.to(ref_dev, torch.float32)
                        if w2 is not None
                        else (w2_a.to(ref_dev, torch.float32) @ w2_b.to(ref_dev, torch.float32))
                    )
                    w_tot = w_tot + torch.kron(w1.to(ref_dev, torch.float32), w2_full) * scale
                w_norm = w_tot.norm(dim=1).clamp(min=1e-8)
                self._dora_scale = (dora_sc.to(device=ref_dev, dtype=torch.float32).reshape(-1) / w_norm).to(torch.bfloat16)
        else:
            self._dora_scale = None

    def _apply_dora_post(self, out: torch.Tensor) -> torch.Tensor:
        if self._dora_scale is not None:
            sc_src = self._dora_scale.to(out.device) if self._dora_scale.device != out.device else self._dora_scale
            sc = sc_src.to(dtype=out.dtype)
            bias = getattr(self.qlinear, "bias", None)
            if bias is not None:
                b = bias.to(device=out.device, dtype=out.dtype)
                out.sub_(b).mul_(sc).add_(b)
            else:
                out.mul_(sc)
        return out

    def needs_bf16_input(self) -> bool:
        return (self._merged_lora is not None) or bool(self.lokr_patches)

    def needs_prequant_bf16(self, M: int, is_cuda: bool = True) -> bool:
        if _w4_triton._PROFILE_ACT_OUTLIERS and hasattr(self.qlinear, "qweight"):
            return True
        if self.lokr_patches:
            return True
        if self._merged_lora is not None:
            return not can_use_int8_lora_down(M, self._merged_lora[0].shape[1], is_cuda)
        return False

    def can_use_prequant(self, M: int, is_cuda: bool = True) -> bool:
        fn = getattr(self.qlinear, "can_use_prequant", None)
        return bool(fn(M, is_cuda)) if fn is not None else False

    def get_m_pad(self, M: int) -> int | None:
        fn = getattr(self.qlinear, "get_m_pad", None)
        return fn(M) if fn is not None else None

    def _lora_down(self, x_int8, x_sc, x_bf, down_t):
        if x_int8 is not None and x_sc is not None and x_int8.is_cuda:
            M, R = x_sc.shape[0], down_t.shape[1]
            if (x_bf is None and _w8_hip._INT8_LORA_DOWN) or (can_use_int8_lora_down(M, R) and M >= 2048 and R <= 32):
                return int8_lora_down(x_int8, x_sc, down_t)
        if x_bf is None:
            if x_int8 is None or x_sc is None:
                return None
            x_bf = x_int8[:x_sc.shape[0]].to(torch.bfloat16) * x_sc.to(torch.bfloat16).view(-1, 1)
        elif x_bf.dtype != torch.bfloat16:
            x_bf = x_bf.to(torch.bfloat16)
        return x_bf @ down_t

    def _apply_runtime_adapters(
        self,
        out: torch.Tensor,
        x_2d: torch.Tensor | None,
        x_int8: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (x_2d is not None or (x_int8 is not None and x_sc is not None)) and self.needs_bf16_input() and out.numel() > 0:
            x_bf = None if x_2d is None else (x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16))
            dev = out.device
            can_inplace_out = out.is_contiguous()
            out_2d = out.reshape(-1, self.out_features)

            if self._merged_lora is not None:
                down_t, up_t = self._merged_lora
                if down_t.device != dev:
                    down_t = down_t.to(dev)
                    up_t = up_t.to(dev)
                h = self._lora_down(x_int8, x_sc, x_bf, down_t)
                if h is not None:
                    if can_inplace_out and out_2d.dtype == torch.bfloat16 and up_t.dtype == torch.bfloat16:
                        out_2d.addmm_(h, up_t)
                    else:
                        d_lora = h @ up_t
                        if can_inplace_out:
                            out_2d.add_(d_lora.to(out_2d.dtype) if d_lora.dtype != out_2d.dtype else d_lora)
                        else:
                            out = out + d_lora.to(out.dtype).reshape_as(out)
                            can_inplace_out = out.is_contiguous()
                            out_2d = out.reshape(-1, self.out_features)

            if x_bf is not None:
                for w1, w2, w2_a, w2_b, scale in self.lokr_patches:
                    if w1.device != x_bf.device:
                        w1 = w1.to(x_bf.device)
                        w2 = w2.to(x_bf.device) if w2 is not None else None
                        w2_a = w2_a.to(x_bf.device) if w2_a is not None else None
                        w2_b = w2_b.to(x_bf.device) if w2_b is not None else None
                    _, q1 = w1.shape
                    q2 = self.in_features // q1
                    x_3d = x_bf.reshape(x_bf.shape[0], q1, q2)
                    if w2 is not None:
                        h = x_3d @ w2.t()
                    else:
                        h = (x_3d @ w2_b.t()) @ w2_a.t()
                    d_lokr = torch.einsum("rq,mqp->mrp", w1, h).reshape(x_bf.shape[0], self.out_features) * scale
                    if can_inplace_out:
                        out_2d.add_(d_lokr.to(out_2d.dtype) if d_lokr.dtype != out_2d.dtype else d_lokr)
                    else:
                        out = out + d_lokr.to(out.dtype).reshape_as(out)
                        can_inplace_out = out.is_contiguous()
                        out_2d = out.reshape(-1, self.out_features)

        return self._apply_dora_post(out)

    def _prepare_epilogue_args(
        self,
        x_2d: torch.Tensor | None,
        dev: torch.device,
        x_int8: torch.Tensor | None = None,
        x_sc: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None:
        if self._merged_lora is not None:
            down_t, up_t = self._merged_lora
            if down_t.device != dev:
                down_t = down_t.to(dev, non_blocking=True)
                up_t = up_t.to(dev, non_blocking=True)
            if not up_t.is_contiguous():
                up_t = up_t.contiguous()
            lora_h = self._lora_down(x_int8, x_sc, x_2d, down_t)
            if lora_h is None:
                return None
            lora_h = lora_h.contiguous()
        else:
            lora_h = up_t = None

        dora_sc = self._dora_scale
        if dora_sc is not None:
            if dora_sc.device != dev:
                dora_sc = dora_sc.to(dev, non_blocking=True)
            dora_sc = dora_sc.reshape(-1)
            if not dora_sc.is_contiguous():
                dora_sc = dora_sc.contiguous()
        return lora_h, up_t, dora_sc

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        x_bf16: torch.Tensor | None,
        orig_shape,
        out_dtype: torch.dtype,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> torch.Tensor:
        M = x_sc.shape[0]
        has_res = residual is not None and residual_scale is not None
        if (
            M > 0
            and not self.lokr_patches
            and (self._merged_lora is not None or self._dora_scale is not None or has_res)
            and hasattr(self.qlinear, "can_fuse_epilogue")
        ):
            R = self._merged_lora[0].shape[1] if self._merged_lora is not None else 0
            if self.qlinear.can_fuse_epilogue(M, R, x_int8.is_cuda):
                ep = self._prepare_epilogue_args(x_bf16, x_int8.device, x_int8=x_int8, x_sc=x_sc)
                if ep is not None:
                    lora_h, up_t, dora_sc = ep
                    ep_kw = (
                        {"x_bf16_for_profile": x_bf16}
                        if (_w4_triton._PROFILE_ACT_OUTLIERS and x_bf16 is not None and hasattr(self.qlinear, "qweight"))
                        else {}
                    )
                    out, applied = self.qlinear.forward_prequant_with_epilogue(
                        x_int8, x_sc, orig_shape, out_dtype,
                        lora_h=lora_h, lora_up_t=up_t, dora_scale=dora_sc,
                        residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
                        **ep_kw,
                    )
                    if applied:
                        return out
                    out = self._apply_runtime_adapters(out, x_bf16, x_int8=x_int8, x_sc=x_sc)
                    return _apply_residual_torch(out, residual, residual_scale, residual_inplace) if has_res else out

        pq_kw = (
            {"x_bf16_for_profile": x_bf16}
            if (_w4_triton._PROFILE_ACT_OUTLIERS and x_bf16 is not None and hasattr(self.qlinear, "qweight"))
            else {}
        )
        out = self.qlinear.forward_prequant(x_int8, x_sc, orig_shape, out_dtype, **pq_kw)
        out = self._apply_runtime_adapters(out, x_bf16, x_int8=x_int8, x_sc=x_sc)
        return _apply_residual_torch(out, residual, residual_scale, residual_inplace) if has_res else out

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> torch.Tensor:
        has_res = residual is not None and residual_scale is not None
        if (
            x.numel() > 0
            and not self.lokr_patches
            and (self._merged_lora is not None or self._dora_scale is not None or has_res)
            and hasattr(self.qlinear, "can_fuse_epilogue")
        ):
            M = x.numel() // self.in_features
            R = self._merged_lora[0].shape[1] if self._merged_lora is not None else 0
            if self.qlinear.can_fuse_epilogue(M, R, x.is_cuda):
                x_2d = x.reshape(M, self.in_features)
                ep = self._prepare_epilogue_args(x_2d, x.device)
                if ep is not None:
                    lora_h, up_t, dora_sc = ep
                    out, applied = self.qlinear.forward_with_epilogue(
                        x, lora_h=lora_h, lora_up_t=up_t, dora_scale=dora_sc,
                        residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
                    )
                    if applied:
                        return out
                    out = self._apply_runtime_adapters(out, x_2d)
                    return _apply_residual_torch(out, residual, residual_scale, residual_inplace) if has_res else out

        out = self.qlinear(x)
        x_2d = x.reshape(-1, self.in_features) if (self.needs_bf16_input() and out.numel() > 0) else None
        out = self._apply_runtime_adapters(out, x_2d)
        return _apply_residual_torch(out, residual, residual_scale, residual_inplace) if has_res else out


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
    def _autoround_linear_input_act(
        linear, input, act="none", act_weight=None, act_eps=0.0, residual=None, residual_scale=None, *args, **kwargs
    ):
        residual_inplace = kwargs.pop("_residual_inplace", False)
        if isinstance(linear, AutoRoundLinear):
            if act == "situ":
                M = input.numel() // input.shape[-1] if input.numel() > 0 else 0
                if M > 0 and linear.can_use_prequant(M, input.is_cuda):
                    from .backends.fused_ops import situ_quant_int8
                    x_2d = input.reshape(M, input.shape[-1])
                    if not x_2d.is_contiguous():
                        x_2d = x_2d.contiguous()
                    out_dtype = (
                        input.dtype
                        if input.dtype in (torch.bfloat16, torch.float16, torch.float32)
                        else torch.bfloat16
                    )
                    x_int8, x_sc, x_bf16 = situ_quant_int8(
                        x_2d,
                        return_bf16=linear.needs_prequant_bf16(M, input.is_cuda),
                        M_pad=linear.get_m_pad(M),
                    )
                    return linear.forward_prequant(
                        x_int8, x_sc, x_bf16, input.shape[:-1], out_dtype,
                        residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
                    )
                activated = _orig_linear_input_act(_ACT_PROXY, input, act, act_weight, act_eps)
                return linear(
                    activated,
                    residual=residual,
                    residual_scale=residual_scale,
                    residual_inplace=residual_inplace,
                )
            if act == "gelu_tanh":
                M = input.numel() // input.shape[-1] if input.numel() > 0 else 0
                if M > 0 and linear.can_use_prequant(M, input.is_cuda):
                    from .backends.fused_ops import gelu_quant_int8
                    x_2d = input.reshape(M, input.shape[-1])
                    if not x_2d.is_contiguous():
                        x_2d = x_2d.contiguous()
                    out_dtype = (
                        input.dtype
                        if input.dtype in (torch.bfloat16, torch.float16, torch.float32)
                        else torch.bfloat16
                    )
                    x_int8, x_sc, x_bf16 = gelu_quant_int8(
                        x_2d,
                        return_bf16=linear.needs_prequant_bf16(M, input.is_cuda),
                        M_pad=linear.get_m_pad(M),
                        approximate="tanh",
                    )
                    return linear.forward_prequant(
                        x_int8, x_sc, x_bf16, input.shape[:-1], out_dtype,
                        residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
                    )
            if act in ("none", None):
                return linear(
                    input,
                    residual=residual,
                    residual_scale=residual_scale,
                    residual_inplace=residual_inplace,
                )
            activated = _orig_linear_input_act(_ACT_PROXY, input, act, act_weight, act_eps)
            return linear(
                activated,
                residual=residual,
                residual_scale=residual_scale,
                residual_inplace=residual_inplace,
            )
        return _orig_linear_input_act(linear, input, act, act_weight, act_eps, residual, residual_scale, *args, **kwargs)

    _autoround_linear_input_act._autoround_patched = True
    comfy.ops.linear_input_act = _autoround_linear_input_act


class AutoRoundModelPatcher(comfy.model_patcher.ModelPatcher):
    """Routes ComfyUI LoRA / LoCon / DoRA / LoKr / LoHa / LyCORIS patches into AutoRoundLinear modules."""

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False):
        target_dev = device_to or self.load_device

        saved_patches = {}
        for k in list(self.patches.keys()):
            if self._is_autoround_key(k):
                saved_patches[k] = self.patches.pop(k)
        patches_sig = (self.patches_uuid, tuple((k, len(v)) for k, v in saved_patches.items()))
        need_repatch = force_patch_weights or getattr(self.model, "_autoround_patches_sig", None) != patches_sig
        if need_repatch:
            self._clear_autoround_patches()
        try:
            res = super().load(
                device_to=device_to,
                lowvram_model_memory=lowvram_model_memory,
                force_patch_weights=force_patch_weights,
                full_load=full_load,
            )
            if not full_load and device_to is not None and lowvram_model_memory > 0:
                for mod in self.model.modules():
                    if isinstance(mod, AutoRoundLinear):
                        mod_dev = next(mod.qlinear.buffers()).device
                        target = torch.device(device_to)
                        if mod_dev.type == target.type and target.index in (None, mod_dev.index):
                            continue
                        mod_mem = comfy.model_management.module_size(mod)
                        if self.model.model_loaded_weight_memory + mod_mem < lowvram_model_memory:
                            mod.to(device_to)
                            self.model.model_loaded_weight_memory += mod_mem
                        else:
                            self.model.model_lowvram = True
            if need_repatch:
                self._apply_autoround_loras(saved_patches, target_dev)
                self.model._autoround_patches_sig = patches_sig
            else:
                for mod in self.model.modules():
                    if isinstance(mod, AutoRoundLinear):
                        mod.move_adapters_to(target_dev)
            return res
        finally:
            self.patches.update(saved_patches)

    def unpatch_model(self, device_to=None, unpatch_weights=True):
        if unpatch_weights:
            self._clear_autoround_patches()
        elif device_to is not None:
            for mod in self.model.modules():
                if isinstance(mod, AutoRoundLinear):
                    mod.move_adapters_to(device_to)
        from .backends.fused_ops import clear_fused_caches
        clear_fused_caches(getattr(self.model, "diffusion_model", None))
        return super().unpatch_model(device_to=device_to, unpatch_weights=unpatch_weights)

    def cleanup(self):
        from .backends.fused_ops import clear_fused_caches
        clear_fused_caches(getattr(self.model, "diffusion_model", None))
        return super().cleanup()

    def _get_ar_module(self, key):
        leaf = key.rpartition(".")[2]
        if leaf not in ("weight", "bias"):
            return None
        try:
            mod = comfy.utils.get_attr(self.model, key[:-len(leaf) - 1])
        except AttributeError:
            return None
        if not isinstance(mod, AutoRoundLinear) or (leaf == "bias" and mod.bias is None):
            return None
        return mod

    def _get_qkv_modules(self, key):
        for suffix, branches in _QKV_BRANCH_MAP.items():
            if key.endswith(suffix):
                base = key[:-len(suffix)]
                try:
                    mods = [comfy.utils.get_attr(self.model, f"{base}.{b}") for b in branches]
                    if not all(isinstance(m, AutoRoundLinear) for m in mods):
                        return None
                    return mods if suffix.endswith(".weight") or all(m.bias is not None for m in mods) else None
                except AttributeError:
                    return None
        return None

    def _is_autoround_key(self, key):
        return self._get_ar_module(key) is not None or self._get_qkv_modules(key) is not None

    def _clear_autoround_patches(self):
        from .backends.fused_ops import bump_fused_weight_epoch
        for mod in self.model.modules():
            if isinstance(mod, AutoRoundLinear):
                mod.restore_quant_state()
                mod.restore_bias()
                mod.patches.clear()
                mod.lokr_patches.clear()
                mod.dora_scales.clear()
                mod.dense_patches.clear()
                mod._merged_lora = None
                mod._dora_scale = None
        self.model._autoround_patches_sig = None
        bump_fused_weight_epoch(getattr(self.model, "diffusion_model", None))

    def _try_extract_lora(self, patch_data, in_features=None, out_features=None, offset=None):
        adapter_name = getattr(patch_data, "name", None)
        weights = getattr(patch_data, "weights", None)
        if weights is None and isinstance(patch_data, tuple) and len(patch_data) >= 2 and patch_data[0] == "lora":
            adapter_name = "lora"
            weights = patch_data[1]
        if adapter_name != "lora" or weights is None:
            return None
        up, down, alpha = weights[0], weights[1], weights[2]
        mid = weights[3] if len(weights) > 3 else None
        dora_scale = weights[4] if len(weights) > 4 else None
        reshape = weights[5] if len(weights) > 5 else None
        if reshape is not None:
            return None
        up = _squeeze_1x1(up)
        down = _squeeze_1x1(down)
        if up.ndim != 2 or down.ndim != 2:
            return None

        orig_rank = down.shape[0]
        if mid is not None:
            mid_2d = _squeeze_1x1(mid)
            if mid_2d.ndim == 2 and mid_2d.shape[1] == down.shape[0] and up.shape[1] == mid_2d.shape[0]:
                down = (mid_2d.to(torch.float32) @ down.to(torch.float32)).to(down.dtype)
            else:
                return None

        if up.shape[1] != down.shape[0]:
            return None
        if in_features is not None and down.shape[1] != in_features:
            return None
        expected_out = offset[2] if offset is not None else out_features
        if expected_out is not None and up.shape[0] != expected_out:
            return None

        base_alpha = float(alpha) if alpha is not None else float(orig_rank)
        alpha_val = base_alpha * (down.shape[0] / orig_rank) if down.shape[0] != orig_rank else base_alpha
        return up, down, alpha_val, dora_scale

    def _try_extract_loha(self, patch_data, in_features: int, out_features: int, max_eff_rank: int = 256):
        if getattr(patch_data, "name", None) != "loha":
            return None
        w = getattr(patch_data, "weights", None)
        if w is None or len(w) < 8:
            return None
        w1a, w1b, alpha, w2a, w2b, t1, t2, dora_scale = w[:8]
        if t1 is not None or t2 is not None or None in (w1a, w1b, w2a, w2b):
            return None
        w1a, w1b, w2a, w2b = _squeeze_1x1(w1a), _squeeze_1x1(w1b), _squeeze_1x1(w2a), _squeeze_1x1(w2b)
        if w1a.ndim != 2 or w1b.ndim != 2 or w2a.ndim != 2 or w2b.ndim != 2:
            return None
        r1, r2 = w1b.shape[0], w2b.shape[0]
        if (
            w1a.shape != (out_features, r1)
            or w1b.shape != (r1, in_features)
            or w2a.shape != (out_features, r2)
            or w2b.shape != (r2, in_features)
            or (r1 * r2) > max_eff_rank
        ):
            return None

        loha_scale = (float(alpha) / r1) if alpha is not None else 1.0
        up_eff = (w1a.float()[:, :, None] * w2a.float()[:, None, :]).reshape(out_features, r1 * r2) * loha_scale
        down_eff = (w1b.float()[:, None, :] * w2b.float()[None, :, :]).reshape(r1 * r2, in_features)
        return up_eff.to(torch.bfloat16), down_eff.to(torch.bfloat16), float(r1 * r2), dora_scale

    def _try_extract_lokr(self, patch_data, in_features: int, out_features: int):
        if getattr(patch_data, "name", None) != "lokr":
            return None
        w = getattr(patch_data, "weights", None)
        if w is None or len(w) < 9:
            return None
        w1, w2, alpha, w1_a, w1_b, w2_a, w2_b, t2, dora_scale = w[:9]
        if t2 is not None or dora_scale is not None:
            return None
        w1, w2, w1_a, w1_b, w2_a, w2_b = (
            _squeeze_1x1(w1), _squeeze_1x1(w2), _squeeze_1x1(w1_a),
            _squeeze_1x1(w1_b), _squeeze_1x1(w2_a), _squeeze_1x1(w2_b),
        )
        if w1 is not None:
            w1_eff = w1
        elif w1_a is not None and w1_b is not None:
            w1_eff = w1_a.to(torch.float32) @ w1_b.to(torch.float32)
        else:
            return None
        if w1_eff.ndim != 2:
            return None
        p1, q1 = w1_eff.shape
        if p1 <= 0 or q1 <= 0 or out_features % p1 != 0 or in_features % q1 != 0:
            return None
        p2, q2 = out_features // p1, in_features // q1

        if w2 is not None:
            if w2.ndim != 2 or tuple(w2.shape) != (p2, q2):
                return None
            w2_eff, w2_a_eff, w2_b_eff = w2, None, None
        elif w2_a is not None and w2_b is not None:
            if (
                w2_a.ndim != 2
                or w2_b.ndim != 2
                or w2_a.shape[0] != p2
                or w2_b.shape[1] != q2
                or w2_a.shape[1] != w2_b.shape[0]
            ):
                return None
            w2_eff, w2_a_eff, w2_b_eff = None, w2_a, w2_b
        else:
            return None

        rank = w2_b.shape[0] if w2_b is not None else (w1_b.shape[0] if w1_b is not None else None)
        alpha_scale = float(alpha / rank) if (alpha is not None and float(alpha) != 0.0 and rank) else 1.0
        return w1_eff, w2_eff, w2_a_eff, w2_b_eff, alpha_scale

    def _fast_ops(self, ar_mod, qkv_mods, entries, solo):
        """Express entries as runtime adapters, or return None when they need dense re-quantization."""
        in_features = ar_mod.in_features if ar_mod is not None else qkv_mods[0].in_features
        out_features = ar_mod.out_features if ar_mod is not None else sum(m.qlinear.out_features for m in qkv_mods)

        ops = []
        for patch_entry in entries:
            strength_patch, patch_data, strength_model, offset, function = patch_entry
            strength = float(strength_patch)
            if float(strength_model) != 1.0 or function is not None:
                return None

            if offset is not None and not (
                len(offset) == 3
                and offset[0] == 0
                and ar_mod is not None
                and offset[1] >= 0
                and offset[2] > 0
                and offset[1] + offset[2] <= ar_mod.out_features
            ):
                return None

            lora_parts = self._try_extract_lora(
                patch_data, in_features=in_features, out_features=out_features, offset=offset
            )
            if lora_parts is None and offset is None:
                lora_parts = self._try_extract_loha(patch_data, in_features, out_features)

            if lora_parts is not None:
                up, down, alpha, dora_scale = lora_parts
                if dora_scale is not None:
                    valid_dora = (
                        solo
                        and len(entries) == 1
                        and offset is None
                        and dora_scale.ndim >= 1
                        and dora_scale.shape[0] == ar_mod.out_features
                        and dora_scale.numel() == ar_mod.out_features
                        and (
                            strength == 1.0
                            or (0.0 < strength < 1.0 and bool((dora_scale > 0).all().item()))
                        )
                    )
                    if not valid_dora:
                        return None
                ops.append(("lora", (up, down, alpha, strength, offset, dora_scale)))
                continue

            if offset is None and ar_mod is not None:
                lokr_parts = self._try_extract_lokr(patch_data, in_features, out_features)
                if lokr_parts is not None:
                    ops.append(("lokr", (*lokr_parts, strength)))
                    continue

            return None
        return ops

    def _commit_fast_ops(self, ar_mod, qkv_mods, ops, device):
        for kind, data in ops:
            if kind == "lora":
                up, down, alpha, strength, offset, dora_scale = data
                if offset is not None:
                    _, start, length = offset
                    up_padded = torch.zeros((ar_mod.out_features, up.shape[1]), dtype=up.dtype, device=device)
                    up_padded[start:start + length].copy_(up.to(device))
                    ar_mod.patches.append((up_padded, down.to(device), alpha, strength))
                else:
                    up_dev, down_dev = up.to(device), down.to(device)
                    if ar_mod is not None:
                        ar_mod.patches.append((up_dev, down_dev, alpha, strength))
                        if dora_scale is not None:
                            ar_mod.dora_scales.append((dora_scale, strength))
                    else:
                        splits = [m.qlinear.out_features for m in qkv_mods]
                        for m, up_part in zip(qkv_mods, torch.split(up_dev, splits, dim=0)):
                            m.patches.append((up_part, down_dev, alpha, strength))
            else:
                w1, w2, w2_a, w2_b, alpha_scale, strength = data
                ar_mod.lokr_patches.append((
                    w1.to(device, torch.bfloat16),
                    w2.to(device, torch.bfloat16) if w2 is not None else None,
                    w2_a.to(device, torch.bfloat16) if w2_a is not None else None,
                    w2_b.to(device, torch.bfloat16) if w2_b is not None else None,
                    alpha_scale * strength,
                ))

    def _apply_dense_items(self, items, device):
        mods = {}
        for _, _, ar_mod, qkv_mods, _ in items:
            for m in ([ar_mod] if ar_mod is not None else qkv_mods):
                mods[id(m)] = m
        for m in mods.values():
            m._backup_quant_state()
        w_map = {i: m.qlinear.dequantize_weight().to(device=device, dtype=torch.float32) for i, m in mods.items()}

        for _, key, ar_mod, qkv_mods, entries in items:
            targets = [ar_mod] if ar_mod is not None else qkv_mods
            w = torch.cat([w_map[id(m)] for m in targets], dim=0)
            for entry in entries:
                w = _apply_comfy_patch_to_weight(w, entry, key)
            for m, w_part in zip(targets, torch.split(w, [m.qlinear.out_features for m in targets], dim=0)):
                w_map[id(m)] = w_part
            if ar_mod is not None:
                ar_mod.dense_patches.extend((key, entry) for entry in entries)

        for i, m in mods.items():
            _re_quantize_qlinear(m.qlinear, w_map[i])

    def _apply_autoround_loras(self, patches_dict, device):
        weight_items = []
        bias_items = []
        for key, patch_list in patches_dict.items():
            ar_mod = self._get_ar_module(key)
            qkv_mods = None if ar_mod is not None else self._get_qkv_modules(key)
            if ar_mod is None and qkv_mods is None:
                continue

            entries = [
                entry for entry in patch_list
                if not (float(entry[0]) == 0.0 and float(entry[2]) == 1.0)
            ]
            if not entries:
                continue
            if key.endswith(".bias"):
                bias_items.append((len(bias_items), key, ar_mod, qkv_mods, entries))
            else:
                weight_items.append((len(weight_items), key, ar_mod, qkv_mods, entries))

        # Keys sharing a module (fused qkv + q/k/v) are resolved together so patches keep their original order
        groups = []
        for item in weight_items:
            mod_ids = {id(m) for m in ([item[2]] if item[2] is not None else item[3])}
            merged_items = [item]
            for group_ids, group_items in [g for g in groups if g[0] & mod_ids]:
                mod_ids |= group_ids
                merged_items += group_items
                groups.remove((group_ids, group_items))
            groups.append((mod_ids, sorted(merged_items, key=lambda it: it[0])))

        for _, items in groups:
            solo = len(items) == 1 and items[0][2] is not None
            ops = [self._fast_ops(ar_mod, qkv_mods, entries, solo) for _, _, ar_mod, qkv_mods, entries in items]
            if any(item_ops is None for item_ops in ops):
                self._apply_dense_items(items, device)
                continue
            for (_, _, ar_mod, qkv_mods, _), item_ops in zip(items, ops):
                self._commit_fast_ops(ar_mod, qkv_mods, item_ops, device)

        for _, key, ar_mod, qkv_mods, entries in bias_items:
            targets = [ar_mod] if ar_mod is not None else qkv_mods
            for m in targets:
                m._backup_bias()
            b = torch.cat([m.qlinear.bias.to(device=device, dtype=torch.float32) for m in targets])
            for entry in entries:
                b = _apply_comfy_patch_to_weight(b, entry, key)
            for m, b_part in zip(targets, torch.split(b, [m.qlinear.out_features for m in targets])):
                m.qlinear.bias.copy_(b_part)

        for mod in self.model.modules():
            if isinstance(mod, AutoRoundLinear):
                mod.merge_patches(device)
        from .backends.fused_ops import bump_fused_weight_epoch
        bump_fused_weight_epoch(getattr(self.model, "diffusion_model", None))
