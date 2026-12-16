"""Startup ROCm compatibility hooks for ComfyUI and comfy_kitchen.

All hooks are idempotent and strictly target zero-loss / bit-exact ROCm fixes:
1. Enable comfy_kitchen's native HIP 3D mesh kernels in ComfyUI's mesh3d
   post-processing/baking pipeline (where upstream hardcoded ``"cuda"``).
2. Register a zero-copy dim-0 ``aten.slice.Tensor`` handler for
   ``TensorWiseINT8Layout`` so ``weight[:N]`` slicing stays quantized.
3. Ensure 4-element alignment for ``comfy_kitchen.backends.hip.sage_int8_quantize``.
"""

from __future__ import annotations

import dataclasses
import logging
import sys
import torch

logger = logging.getLogger("AutoRound.rocm_compat")


def _patch_mesh3d_kitchen_op() -> None:
    """Route comfy_extras.mesh3d _kitchen_op to comfy_kitchen's HIP backend on ROCm."""
    if not getattr(torch.version, "hip", None):
        return

    try:
        import comfy.quant_ops
        import comfy_extras.mesh3d.postprocess.qem_decimate as qem_decimate
        import comfy_extras.mesh3d.postprocess.remesh as remesh
    except Exception as e:
        logger.debug("mesh3d postprocess not available: %s", e)
        return

    orig = getattr(qem_decimate, "_kitchen_op", None)
    if orig is None:
        return

    if getattr(orig, "_autoround_hip_patched", False):
        # Keep any already-loaded sibling modules in sync if imported later.
        for mod in list(sys.modules.values()):
            if mod is not None and getattr(mod, "__dict__", {}).get("_kitchen_op") is not orig:
                continue
        return

    def _hip_kitchen_op(name: str, tensor: torch.Tensor):
        """Return comfy_kitchen's HIP/CUDA op `name` when available for `tensor`."""
        ck = getattr(comfy.quant_ops, "ck", None)
        if ck is None or not hasattr(ck, name) or not tensor.is_cuda:
            return None
        backend_name = "hip" if getattr(torch.version, "hip", None) else "cuda"
        backend = ck.list_backends().get(backend_name, {})
        if not (
            backend.get("available", False)
            and not backend.get("disabled", True)
            and name in backend.get("capabilities", ())
        ):
            return None
        floor = ck.registry.get_constraints(backend_name, name).min_compute_capability
        if floor is not None and torch.cuda.get_device_capability(tensor.device) < floor:
            return None
        return getattr(ck, name)

    _hip_kitchen_op._autoround_hip_patched = True  # type: ignore[attr-defined]
    qem_decimate._kitchen_op = _hip_kitchen_op
    remesh._kitchen_op = _hip_kitchen_op
    for mod in list(sys.modules.values()):
        mod_dict = getattr(mod, "__dict__", None)
        if mod_dict is not None and mod_dict.get("_kitchen_op") is orig:
            mod_dict["_kitchen_op"] = _hip_kitchen_op

    logger.info("[AutoRound] Enabled comfy_kitchen HIP backend for mesh3d postprocess/baking")


def _patch_int8_tensorwise_slice() -> None:
    """Register zero-copy dim-0 aten.slice.Tensor for TensorWiseINT8Layout."""
    try:
        from comfy_kitchen.tensor.base import (
            QuantizedTensor,
            _LAYOUT_DISPATCH_TABLE,
            dequantize_args,
            register_layout_op,
        )
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
    except Exception as e:
        logger.debug("comfy_kitchen TensorWiseINT8Layout not available: %s", e)
        return

    slice_op = torch.ops.aten.slice.Tensor
    if TensorWiseINT8Layout in _LAYOUT_DISPATCH_TABLE.get(slice_op, {}):
        return

    @register_layout_op(slice_op, TensorWiseINT8Layout)
    def _handle_int8_slice_tensorwise(qt, args, kwargs):
        t = args[0]
        dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
        start = args[2] if len(args) > 2 else kwargs.get("start", None)
        end = args[3] if len(args) > 3 else kwargs.get("end", None)
        step = args[4] if len(args) > 4 else kwargs.get("step", 1)

        if isinstance(t, QuantizedTensor) and t._layout_cls == "TensorWiseINT8Layout":
            params = t._params
            if len(params.orig_shape) == 2:
                norm_dim = dim + 2 if dim < 0 else dim
                if norm_dim == 0 and step == 1 and not params.tiled and not params.transposed:
                    scale = params.scale
                    row_aligned = scale.ndim >= 1 and scale.shape[0] == params.orig_shape[0]
                    scalar_scale = scale.ndim == 0 or (
                        scale.numel() == 1 and scale.shape[0] != params.orig_shape[0]
                    )
                    if row_aligned or scalar_scale:
                        new_qdata = slice_op(t._qdata, 0, start, end, 1)
                        new_scale = slice_op(scale, 0, start, end, 1) if row_aligned else scale
                        new_params = dataclasses.replace(
                            params,
                            scale=new_scale,
                            orig_shape=(new_qdata.shape[0], params.orig_shape[1]),
                        )
                        return QuantizedTensor(new_qdata, t._layout_cls, new_params)

        return slice_op(*dequantize_args(args), **dequantize_args(kwargs))

    logger.info("[AutoRound] Patched TensorWiseINT8Layout aten.slice.Tensor for zero-copy row slicing")


def _needs_4elem_contig(t: torch.Tensor) -> bool:
    """Return True if 4D tensor violates HIP sage_int8_quantize 4-element alignment."""
    if not isinstance(t, torch.Tensor) or t.ndim != 4:
        return False
    return (
        (t.data_ptr() % (4 * t.element_size()) != 0)
        or (t.stride(0) % 4 != 0)
        or (t.stride(1) % 4 != 0)
        or (t.stride(2) % 4 != 0)
        or (t.stride(3) != 1)
    )


def _patch_hip_sage_int8_alignment() -> None:
    """Ensure 4-element alignment before comfy_kitchen.backends.hip.sage_int8_quantize."""
    if not getattr(torch.version, "hip", None):
        return

    try:
        import comfy_kitchen.backends.hip as hip_backend
    except Exception as e:
        logger.debug("comfy_kitchen HIP backend not available: %s", e)
        return

    orig = getattr(hip_backend, "sage_int8_quantize", None)
    if orig is None or getattr(orig, "_ck_align_patched", False):
        return

    def _wrapped(q, k, v, *args, **kwargs):
        if _needs_4elem_contig(q):
            q = q.contiguous()
        if _needs_4elem_contig(k):
            k = k.contiguous()
        return orig(q, k, v, *args, **kwargs)

    _wrapped._ck_align_patched = True  # type: ignore[attr-defined]
    hip_backend.sage_int8_quantize = _wrapped
    logger.info("[AutoRound] Patched comfy_kitchen.backends.hip.sage_int8_quantize alignment")


def install_rocm_compat_hooks() -> None:
    """Install all startup ROCm compatibility hooks (idempotent, safe to call repeatedly)."""
    for hook in (
        _patch_mesh3d_kitchen_op,
        _patch_int8_tensorwise_slice,
        _patch_hip_sage_int8_alignment,
    ):
        try:
            hook()
        except Exception as e:
            logger.debug("ROCm compat hook %s skipped: %s", hook.__name__, e)
