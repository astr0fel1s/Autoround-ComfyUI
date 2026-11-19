import torch
import triton
import triton.language as tl
import comfy.model_management

_UNSUPPORTED_INT_MM_SHAPES: set[tuple[int, int, int]] = set()


@triton.jit
def _quant_row_int8_single_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr,
    M_valid, K, stride_xm, stride_qm,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        vals = tl.load(x_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(tl.float32)
        row_max = tl.max(tl.abs(vals), axis=0)
        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        scaled = vals * inv_scale
        rounded = tl.where(scaled >= 0.0, scaled + 0.5, scaled - 0.5).to(tl.int32)
        q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
        tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        tl.store(q_row_ptr + offs_k, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=mask)


@triton.jit
def _quant_row_int8_two_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr,
    M_valid, K, stride_xm, stride_qm,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * stride_xm
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        row_max = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            vals = tl.load(x_row_ptr + offs_k, mask=offs_k < K, other=0.0).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            vals = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


@triton.jit
def _dequant_epilogue_kernel(
    acc_ptr, x_sc_ptr, w_sc_ptr, bias_ptr, out_ptr,
    M, N, stride_am, stride_an, stride_om, stride_on,
    HAS_BIAS: tl.constexpr, PER_CHANNEL: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < N
    mask = m_mask[:, None] & n_mask[None, :]

    acc = tl.load(acc_ptr + offs_m[:, None] * stride_am + offs_n[None, :] * stride_an, mask=mask, other=0).to(tl.float32)
    x_sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=1.0).to(tl.float32)

    if PER_CHANNEL:
        w_sc = tl.load(w_sc_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        out = acc * (x_sc[:, None] * w_sc[None, :])
    else:
        w_sc = tl.load(w_sc_ptr).to(tl.float32)
        out = acc * (x_sc[:, None] * w_sc)

    if HAS_BIAS:
        out += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


class HipW8A8Linear(torch.nn.Module):
    """Layer W8A8 hardware INT8 WMMA (hipBLASLt _int_mm) con quant/dequant fused in Triton."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((out_features,), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

    def dequantize_weight(self) -> torch.Tensor:
        w_bf = self.weight.to(torch.bfloat16)
        sc_bf = self.weight_scale.to(torch.bfloat16)
        if sc_bf.numel() > 1:
            return (w_bf * sc_bf.view(-1, 1)).contiguous()
        return (w_bf * sc_bf).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape, orig_dtype = x.shape, x.dtype
        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        dev = x_2d.device

        if self.weight.device != dev:
            headroom = max(512 * 1024 * 1024, comfy.model_management.minimum_inference_memory())
            needed_bytes = (
                self.weight.numel() * self.weight.element_size()
                + self.weight_scale.numel() * self.weight_scale.element_size()
                + headroom
            )
            if comfy.model_management.get_free_memory(dev) > needed_bytes:
                self.to(dev)
                w, w_sc, bias = self.weight, self.weight_scale, self.bias
            else:
                w = self.weight.to(dev, non_blocking=True)
                w_sc = self.weight_scale.to(dev, non_blocking=True)
                bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            w, w_sc, bias = self.weight, self.weight_scale, self.bias

        M, K = x_2d.shape
        N = self.out_features
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=dev, dtype=out_dtype)
        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
        shape_key = (M_pad, N, K)

        if x_2d.is_cuda and (K % 8 == 0) and (N % 8 == 0) and (shape_key not in _UNSUPPORTED_INT_MM_SHAPES):
            x_int8 = torch.empty((M_pad, K), device=dev, dtype=torch.int8)
            x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

            if K <= 4096:
                block_k = max(256, triton.next_power_of_2(K))
                _quant_row_int8_single_pass_kernel[(M_pad,)](
                    x_2d, x_int8, x_sc,
                    M, K, x_2d.stride(0), x_int8.stride(0),
                    BLOCK_K=block_k,
                    num_warps=4,
                )
            else:
                _quant_row_int8_two_pass_kernel[(M_pad,)](
                    x_2d, x_int8, x_sc,
                    M, K, x_2d.stride(0), x_int8.stride(0),
                    BLOCK_K=2048,
                    num_warps=4,
                )

            try:
                acc_i32 = torch._int_mm(x_int8, w.t())
            except RuntimeError:
                _UNSUPPORTED_INT_MM_SHAPES.add(shape_key)
                acc_i32 = None

            if acc_i32 is not None:
                out = torch.empty((M, N), device=dev, dtype=out_dtype)
                block_m = 16 if M <= 16 else 32
                _dequant_epilogue_kernel[(triton.cdiv(M, block_m), triton.cdiv(N, 128))](
                    acc_i32, x_sc, w_sc,
                    bias if bias is not None else out, out,
                    M, N,
                    acc_i32.stride(0), acc_i32.stride(1),
                    out.stride(0), out.stride(1),
                    HAS_BIAS=bias is not None,
                    PER_CHANNEL=(w_sc.numel() > 1),
                    BLOCK_M=block_m, BLOCK_N=128,
                    num_warps=4,
                )
                return out.reshape(*orig_shape[:-1], N)

        compute_dtype = out_dtype
        x_fb = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        w_cast = w.to(compute_dtype)
        sc_cast = w_sc.to(compute_dtype)
        w_deq = w_cast * sc_cast.view(-1, 1) if sc_cast.numel() > 1 else w_cast * sc_cast
        bias_cast = bias.to(compute_dtype) if (bias is not None and bias.dtype != compute_dtype) else bias
        out = torch.nn.functional.linear(x_fb, w_deq, bias_cast)
        return out.reshape(*orig_shape[:-1], N)
