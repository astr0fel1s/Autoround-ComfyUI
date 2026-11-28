import os
import torch
import triton
import triton.language as tl

_UNSUPPORTED_INT_MM_SHAPES: set[tuple[int, int, int]] = set()
_USE_TRITON_W8A8 = os.environ.get("AUTOROUND_W8A8_TRITON", "1") != "0"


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
def _situ_quant_row_int8_single_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr,
    M_valid, K, stride_xm, stride_qm,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        row_ptr = x_ptr + row * stride_xm
        h = tl.load(row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(row_ptr + K + offs_k, mask=mask, other=0.0).to(tl.float32)
        tanh_g4 = 2.0 * tl.sigmoid(0.5 * g) - 1.0
        tanh_h25 = 2.0 * tl.sigmoid(0.08 * h) - 1.0
        vals = (4.0 * tanh_g4 * tl.sigmoid(g)) * (25.0 * tanh_h25)
        vals = tl.where(mask, vals, 0.0)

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
def _situ_quant_row_int8_two_pass_kernel(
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
            mask = offs_k < K
            h = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(x_row_ptr + K + offs_k, mask=mask, other=0.0).to(tl.float32)
            tanh_g4 = 2.0 * tl.sigmoid(0.5 * g) - 1.0
            tanh_h25 = 2.0 * tl.sigmoid(0.08 * h) - 1.0
            vals = (4.0 * tanh_g4 * tl.sigmoid(g)) * (25.0 * tanh_h25)
            vals = tl.where(mask, vals, 0.0)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            h = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            g = tl.load(x_row_ptr + K + offs_k, mask=mask, other=0.0).to(tl.float32)
            tanh_g4 = 2.0 * tl.sigmoid(0.5 * g) - 1.0
            tanh_h25 = 2.0 * tl.sigmoid(0.08 * h) - 1.0
            vals = (4.0 * tanh_g4 * tl.sigmoid(g)) * (25.0 * tanh_h25) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


def quantize_row_int8(x_2d: torch.Tensor, M_pad: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize (M, K) activations per-row symmetrically to int8 + fp32 scales."""
    M, K = x_2d.shape
    rows = M_pad if M_pad is not None else M
    dev = x_2d.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _quant_row_int8_single_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc,
            M, K, x_2d.stride(0), x_int8.stride(0),
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _quant_row_int8_two_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc,
            M, K, x_2d.stride(0), x_int8.stride(0),
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc


def quantize_situ_int8(x_2d_2k: torch.Tensor, M_pad: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute situ([hidden | gate]) in registers and quantize rows directly to int8."""
    M, two_k = x_2d_2k.shape
    K = two_k // 2
    rows = M_pad if M_pad is not None else M
    dev = x_2d_2k.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _situ_quant_row_int8_single_pass_kernel[(rows,)](
            x_2d_2k, x_int8, x_sc,
            M, K, x_2d_2k.stride(0), x_int8.stride(0),
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _situ_quant_row_int8_two_pass_kernel[(rows,)](
            x_2d_2k, x_int8, x_sc,
            M, K, x_2d_2k.stride(0), x_int8.stride(0),
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc


def _m_bucket(m: int) -> int:
    for b in (16, 32, 64, 256, 512, 1024, 2048):
        if m <= b:
            return b
    return 4096


def _prune_w8a8_configs(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    m = values.get("M_BUCKET", values.get("M", 64))
    if m <= 16:
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] == 16]
    elif m <= 32:
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] in (16, 32)]
    elif m <= 64:
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] in (32, 64)]
    else:
        pruned = [c for c in configs if c.kwargs["BLOCK_M"] >= 64]
    return pruned or configs


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 16,  "BLOCK_N": 64,  "BLOCK_K": 128, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16,  "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 16,  "BLOCK_N": 64,  "BLOCK_K": 256, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 32,  "BLOCK_N": 64,  "BLOCK_K": 128, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 64,  "BLOCK_K": 128, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 64,  "BLOCK_N": 128, "BLOCK_K": 128, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 64,  "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64,  "BLOCK_K": 128, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=1),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64,  "GROUP_SIZE_M": 4}, num_warps=8, num_stages=1),
    ],
    key=["M_BUCKET", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_w8a8_configs},
)
@triton.jit
def _w8a8_fused_gemm_kernel(
    x_ptr, w_ptr, x_sc_ptr, w_sc_ptr, bias_ptr, out_ptr,
    M, N, K, M_BUCKET,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    HAS_BIAS: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    n_mask = offs_n < N

    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    w_ptrs = w_ptr + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K, BLOCK_K):
        k_mask = offs_k < (K - k)
        a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0)
        b = tl.load(w_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        acc = tl.dot(a, b, acc=acc, out_dtype=tl.int32)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    x_sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=1.0).to(tl.float32)
    if PER_CHANNEL:
        w_sc = tl.load(w_sc_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        out = acc.to(tl.float32) * (x_sc[:, None] * w_sc[None, :])
    else:
        w_sc = tl.load(w_sc_ptr).to(tl.float32)
        out = acc.to(tl.float32) * (x_sc[:, None] * w_sc)

    if HAS_BIAS:
        out += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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

    def __init__(self, in_features: int, out_features: int, bias: bool = True, empty_init: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        buf_dev = "meta" if empty_init else None
        alloc_w = torch.empty if empty_init else torch.zeros
        alloc_s = torch.empty if empty_init else torch.ones
        self.register_buffer("weight", alloc_w((out_features, in_features), dtype=torch.int8, device=buf_dev))
        self.register_buffer("weight_scale", alloc_s((out_features,), dtype=torch.float32, device=buf_dev))
        if bias:
            self.register_buffer("bias", alloc_w((out_features,), dtype=torch.bfloat16, device=buf_dev))
        else:
            self.bias = None

    def dequantize_weight(self) -> torch.Tensor:
        w_bf = self.weight.to(torch.bfloat16)
        sc_bf = self.weight_scale.to(torch.bfloat16)
        if sc_bf.numel() > 1:
            return (w_bf * sc_bf.view(-1, 1)).contiguous()
        return (w_bf * sc_bf).contiguous()

    def _forward_cuda_int8(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        w: torch.Tensor,
        w_sc: torch.Tensor,
        bias: torch.Tensor | None,
        M: int,
        N: int,
        K: int,
        M_pad: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not w_sc.is_contiguous():
            w_sc = w_sc.contiguous()
        if bias is not None and not bias.is_contiguous():
            bias = bias.contiguous()

        if _USE_TRITON_W8A8:
            try:
                out = torch.empty((M, N), device=x_int8.device, dtype=out_dtype)
                m_bucket = _m_bucket(M)
                grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
                _w8a8_fused_gemm_kernel[grid](
                    x_int8, w, x_sc, w_sc,
                    bias if bias is not None else out, out,
                    M, N, K, m_bucket,
                    x_int8.stride(0), x_int8.stride(1),
                    w.stride(0), w.stride(1),
                    out.stride(0), out.stride(1),
                    HAS_BIAS=bias is not None,
                    PER_CHANNEL=(w_sc.numel() > 1),
                )
                return out
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                pass

        if (K % 8 != 0) or (N % 8 != 0):
            return None
        shape_key = (M_pad, N, K)
        if shape_key in _UNSUPPORTED_INT_MM_SHAPES:
            return None
        x_mm = x_int8
        if x_mm.shape[0] < M_pad:
            x_mm = torch.zeros((M_pad, K), device=x_int8.device, dtype=torch.int8)
            x_mm[:M].copy_(x_int8[:M])
        try:
            acc_i32 = torch._int_mm(x_mm, w.t())
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError:
            _UNSUPPORTED_INT_MM_SHAPES.add(shape_key)
            return None

        out = torch.empty((M, N), device=x_int8.device, dtype=out_dtype)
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
        return out

    def get_m_pad(self, M: int) -> int | None:
        if _USE_TRITON_W8A8:
            return None
        return max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M

    def can_use_prequant(self, M: int, is_cuda: bool = True) -> bool:
        if not is_cuda or M <= 0:
            return False
        if _USE_TRITON_W8A8:
            return True
        K, N = self.in_features, self.out_features
        m_pad = self.get_m_pad(M)
        return (K % 8 == 0) and (N % 8 == 0) and (m_pad, N, K) not in _UNSUPPORTED_INT_MM_SHAPES

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        orig_shape,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        M = x_sc.shape[0]
        K, N = self.in_features, self.out_features
        dev = x_int8.device
        if self.weight.device != dev:
            w = self.weight.to(dev, non_blocking=True)
            w_sc = self.weight_scale.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            w, w_sc, bias = self.weight, self.weight_scale, self.bias

        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
        out = self._forward_cuda_int8(x_int8, x_sc, w, w_sc, bias, M, N, K, M_pad, out_dtype)
        if out is not None:
            return out.reshape(*orig_shape, N)

        x_fb = x_int8[:M].to(out_dtype) * x_sc.to(out_dtype).view(-1, 1)
        w_cast = w.to(out_dtype)
        sc_cast = w_sc.to(out_dtype)
        w_deq = w_cast * sc_cast.view(-1, 1) if sc_cast.numel() > 1 else w_cast * sc_cast
        bias_cast = bias.to(out_dtype) if (bias is not None and bias.dtype != out_dtype) else bias
        return torch.nn.functional.linear(x_fb, w_deq, bias_cast).reshape(*orig_shape, N)

    def forward_situ(self, x: torch.Tensor) -> torch.Tensor:
        expected_in = 2 * self.in_features
        if x.shape[-1] != expected_in:
            raise ValueError(f"Expected last dim {expected_in} for fused situ, got {x.shape[-1]}")
        orig_shape, orig_dtype = x.shape, x.dtype
        x_2d = x.reshape(-1, expected_in)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        dev = x_2d.device
        M = x_2d.shape[0]
        K = self.in_features
        N = self.out_features
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=dev, dtype=out_dtype)

        if x_2d.is_cuda:
            M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
            if _USE_TRITON_W8A8 or ((K % 8 == 0) and (N % 8 == 0) and (M_pad, N, K) not in _UNSUPPORTED_INT_MM_SHAPES):
                if self.weight.device != dev:
                    w = self.weight.to(dev, non_blocking=True)
                    w_sc = self.weight_scale.to(dev, non_blocking=True)
                    bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
                else:
                    w, w_sc, bias = self.weight, self.weight_scale, self.bias
                x_int8, x_sc = quantize_situ_int8(x_2d, M_pad=None if _USE_TRITON_W8A8 else M_pad)
                out = self._forward_cuda_int8(x_int8, x_sc, w, w_sc, bias, M, N, K, M_pad, out_dtype)
                if out is not None:
                    return out.reshape(*orig_shape[:-1], N)

        hidden, gate = x_2d.float().chunk(2, dim=-1)
        act = ((4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))).to(x_2d.dtype)
        return self.forward(act).reshape(*orig_shape[:-1], N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape, orig_dtype = x.shape, x.dtype
        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        dev = x_2d.device
        M, K = x_2d.shape
        N = self.out_features
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=dev, dtype=out_dtype)

        if not x_2d.is_cuda:
            compute_dtype = out_dtype
            x_fb = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
            w_deq = self.dequantize_weight()
            if w_deq.device != dev:
                w_deq = w_deq.to(dev)
            if w_deq.dtype != compute_dtype:
                w_deq = w_deq.to(compute_dtype)
            bias_fb = self.bias.to(device=dev, dtype=compute_dtype) if self.bias is not None else None
            out = torch.nn.functional.linear(x_fb, w_deq, bias_fb)
            return out.reshape(*orig_shape[:-1], N)

        if self.weight.device != dev:
            w = self.weight.to(dev, non_blocking=True)
            w_sc = self.weight_scale.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            w, w_sc, bias = self.weight, self.weight_scale, self.bias

        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
        if _USE_TRITON_W8A8 or ((K % 8 == 0) and (N % 8 == 0) and (M_pad, N, K) not in _UNSUPPORTED_INT_MM_SHAPES):
            x_int8, x_sc = quantize_row_int8(x_2d, M_pad=None if _USE_TRITON_W8A8 else M_pad)
            out = self._forward_cuda_int8(x_int8, x_sc, w, w_sc, bias, M, N, K, M_pad, out_dtype)
            if out is not None:
                return out.reshape(*orig_shape[:-1], N)

        compute_dtype = out_dtype
        x_fb = x_2d if x_2d.dtype == compute_dtype else x_2d.to(compute_dtype)
        w_cast = w.to(compute_dtype)
        sc_cast = w_sc.to(compute_dtype)
        w_deq = w_cast * sc_cast.view(-1, 1) if sc_cast.numel() > 1 else w_cast * sc_cast
        bias_cast = bias.to(compute_dtype) if (bias is not None and bias.dtype != compute_dtype) else bias
        out = torch.nn.functional.linear(x_fb, w_deq, bias_cast)
        return out.reshape(*orig_shape[:-1], N)
