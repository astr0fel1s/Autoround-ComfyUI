import os
import torch
import triton
import triton.language as tl

_AUTOROUND_FUSED_OPS = os.environ.get("AUTOROUND_FUSED_OPS", "1") != "0"


def _prepare_mod_2d(t: torch.Tensor, M: int, K: int, device) -> tuple[torch.Tensor, int, int]:
    t_2d = t.reshape(1, K) if t.numel() == K else t.reshape(-1, K)
    if t_2d.device != device:
        t_2d = t_2d.to(device, non_blocking=True)
    if not t_2d.is_contiguous():
        t_2d = t_2d.contiguous()
    n_rows = t_2d.shape[0]
    if n_rows == 1:
        return t_2d, 0, M
    if n_rows == M:
        return t_2d, t_2d.stride(0), 1
    if M % n_rows != 0:
        raise ValueError(f"Cannot broadcast modulation shape {tuple(t.shape)} to M={M}, K={K}")
    return t_2d, t_2d.stride(0), M // n_rows


# ---------------------------------------------------------------------------
# 1. situ + INT8 quant
# ---------------------------------------------------------------------------

@triton.jit
def _situ_quant_single_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_xm, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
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

        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)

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
def _situ_quant_two_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_xm, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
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
            if RETURN_BF16:
                tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)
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


def situ_quant_int8(
    x_2d_2k: torch.Tensor,
    return_bf16: bool = False,
    M_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    M, two_k = x_2d_2k.shape
    K = two_k // 2
    rows = M_pad if (M_pad is not None and M_pad > M) else M
    dev = x_2d_2k.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=x_2d_2k.dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else x_2d_2k
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _situ_quant_single_pass_kernel[(rows,)](
            x_2d_2k, x_int8, x_sc, bf_ptr,
            M, K, x_2d_2k.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _situ_quant_two_pass_kernel[(rows,)](
            x_2d_2k, x_int8, x_sc, bf_ptr,
            M, K, x_2d_2k.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


# ---------------------------------------------------------------------------
# 2. erf GELU + INT8 quant
# ---------------------------------------------------------------------------

@triton.jit
def _gelu_quant_single_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_xm, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        v = tl.load(x_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(tl.float32)
        vals = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
        vals = tl.where(mask, vals, 0.0)

        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)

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
def _gelu_quant_two_pass_kernel(
    x_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_xm, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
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
            v = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476))
            vals = tl.where(mask, vals, 0.0)
            if RETURN_BF16:
                tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            v = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = 0.5 * v * (1.0 + tl.math.erf(v * 0.7071067811865476)) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


def gelu_quant_int8(
    x_2d: torch.Tensor,
    return_bf16: bool = False,
    M_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    M, K = x_2d.shape
    rows = M_pad if (M_pad is not None and M_pad > M) else M
    dev = x_2d.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=x_2d.dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else x_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _gelu_quant_single_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc, bf_ptr,
            M, K, x_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _gelu_quant_two_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc, bf_ptr,
            M, K, x_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


# ---------------------------------------------------------------------------
# 3 & 4. MOSS RMSNorm + adaLN (+ optional in-place residual) + INT8 quant
# ---------------------------------------------------------------------------

@triton.jit
def _rms_adaln_quant_single_pass_kernel(
    x_ptr, y_ptr, gate_ptr, nw_ptr, sc_ptr, sh_ptr,
    x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K,
    stride_xm, stride_ym, stride_gm, stride_sm, stride_shm, stride_qm, stride_bm,
    gate_div, sc_div, sh_div,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        x_row_ptr = x_ptr + row * stride_xm
        xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            yf = tl.load(y_ptr + row * stride_ym + offs_k, mask=mask, other=0.0).to(tl.float32)
            gf = tl.load(gate_ptr + (row // gate_div) * stride_gm + offs_k, mask=mask, other=0.0).to(tl.float32)
            x_new = (xf + gf * yf).to(x_ptr.dtype.element_ty)
            tl.store(x_row_ptr + offs_k, x_new, mask=mask)
            xf = x_new.to(tl.float32)

        xf_masked = tl.where(mask, xf, 0.0)
        inv_rms = tl.rsqrt(tl.sum(xf_masked * xf_masked, axis=0) / K + eps)
        nw = tl.load(nw_ptr + offs_k, mask=mask, other=1.0).to(tl.float32)
        sc = tl.load(sc_ptr + (row // sc_div) * stride_sm + offs_k, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + (row // sh_div) * stride_shm + offs_k, mask=mask, other=0.0).to(tl.float32)
        vals = tl.where(mask, xf * inv_rms * (nw * (1.0 + sc)) + sh, 0.0)

        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)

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
def _rms_adaln_quant_multi_pass_kernel(
    x_ptr, y_ptr, gate_ptr, nw_ptr, sc_ptr, sh_ptr,
    x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K,
    stride_xm, stride_ym, stride_gm, stride_sm, stride_shm, stride_qm, stride_bm,
    gate_div, sc_div, sh_div,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * stride_xm
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        g_row = (row // gate_div) * stride_gm
        sc_row = (row // sc_div) * stride_sm
        sh_row = (row // sh_div) * stride_shm

        # Pass 1: apply residual ONCE (if any) and accumulate sum of squares
        sum_sq = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                yf = tl.load(y_ptr + row * stride_ym + offs_k, mask=mask, other=0.0).to(tl.float32)
                gf = tl.load(gate_ptr + g_row + offs_k, mask=mask, other=0.0).to(tl.float32)
                x_new = (xf + gf * yf).to(x_ptr.dtype.element_ty)
                tl.store(x_row_ptr + offs_k, x_new, mask=mask)
                xf = x_new.to(tl.float32)
            xf_m = tl.where(mask, xf, 0.0)
            sum_sq += tl.sum(xf_m * xf_m, axis=0)

        inv_rms = tl.rsqrt(sum_sq / K + eps)

        # Pass 2: compute row_max (and optional bf16 output)
        row_max = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            nw = tl.load(nw_ptr + offs_k, mask=mask, other=1.0).to(tl.float32)
            sc = tl.load(sc_ptr + sc_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + sh_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = tl.where(mask, xf * inv_rms * (nw * (1.0 + sc)) + sh, 0.0)
            if RETURN_BF16:
                tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        # Pass 3: quantize & store int8 (reads x_ptr which already has residual applied)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            nw = tl.load(nw_ptr + offs_k, mask=mask, other=1.0).to(tl.float32)
            sc = tl.load(sc_ptr + sc_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + sh_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = (xf * inv_rms * (nw * (1.0 + sc)) + sh) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


def _run_rms_adaln_quant(
    x: torch.Tensor,
    y: torch.Tensor | None,
    gate: torch.Tensor | None,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    K = x.shape[-1]
    M = x.numel() // K
    dev = x.device
    has_residual = y is not None and gate is not None

    x_is_contig = x.is_contiguous()
    if not x_is_contig:
        if has_residual:
            x.addcmul_(gate, y)
            has_residual = False
        x_2d = x.reshape(M, K).contiguous()
    else:
        x_2d = x.view(M, K)

    if has_residual:
        y_2d = y.reshape(M, K)
        if not y_2d.is_contiguous():
            y_2d = y_2d.contiguous()
        gate_2d, stride_gm, gate_div = _prepare_mod_2d(gate, M, K, dev)
    else:
        y_2d = x_2d
        gate_2d, stride_gm, gate_div = x_2d, 0, M

    nw_1d = norm_weight.reshape(-1)
    if nw_1d.device != dev:
        nw_1d = nw_1d.to(dev, non_blocking=True)
    if not nw_1d.is_contiguous():
        nw_1d = nw_1d.contiguous()

    sc_2d, stride_sm, sc_div = _prepare_mod_2d(scale, M, K, dev)
    sh_2d, stride_shm, sh_div = _prepare_mod_2d(shift, M, K, dev)

    rows = M_pad if (M_pad is not None and M_pad > M) else M
    bf_dtype = out_dtype or x.dtype
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=bf_dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else x_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if (block_k >= 8192 or (has_residual and block_k >= 4096)) else 4
        _rms_adaln_quant_single_pass_kernel[(rows,)](
            x_2d, y_2d, gate_2d, nw_1d, sc_2d, sh_2d,
            x_int8, x_sc, bf_ptr,
            M, K,
            x_2d.stride(0), y_2d.stride(0), stride_gm, stride_sm, stride_shm, x_int8.stride(0), bf_stride,
            gate_div, sc_div, sh_div,
            float(eps),
            HAS_RESIDUAL=has_residual,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _rms_adaln_quant_multi_pass_kernel[(rows,)](
            x_2d, y_2d, gate_2d, nw_1d, sc_2d, sh_2d,
            x_int8, x_sc, bf_ptr,
            M, K,
            x_2d.stride(0), y_2d.stride(0), stride_gm, stride_sm, stride_shm, x_int8.stride(0), bf_stride,
            gate_div, sc_div, sh_div,
            float(eps),
            HAS_RESIDUAL=has_residual,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


def rms_adaln_quant_int8(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_rms_adaln_quant(
        x, None, None, norm_weight, scale, shift,
        eps=eps, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype,
    )


def res_rms_adaln_quant_int8(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_rms_adaln_quant(
        x, y, gate, norm_weight, scale, shift,
        eps=eps, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# 5 & 6. Anima affine-free LayerNorm + adaLN (+ optional in-place residual) + INT8 quant
# ---------------------------------------------------------------------------

@triton.jit
def _ln_adaln_quant_single_pass_kernel(
    x_ptr, y_ptr, gate_ptr, sc_ptr, sh_ptr,
    x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K,
    stride_xm, stride_ym, stride_gm, stride_sm, stride_shm, stride_qm, stride_bm,
    gate_div, sc_div, sh_div,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        x_row_ptr = x_ptr + row * stride_xm
        xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            yf = tl.load(y_ptr + row * stride_ym + offs_k, mask=mask, other=0.0).to(tl.float32)
            gf = tl.load(gate_ptr + (row // gate_div) * stride_gm + offs_k, mask=mask, other=0.0).to(tl.float32)
            x_new = (xf + gf * yf).to(x_ptr.dtype.element_ty)
            tl.store(x_row_ptr + offs_k, x_new, mask=mask)
            xf = x_new.to(tl.float32)

        xf_m = tl.where(mask, xf, 0.0)
        mean = tl.sum(xf_m, axis=0) / K
        diff = tl.where(mask, xf - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / K
        inv_std = tl.rsqrt(var + eps)

        sc = tl.load(sc_ptr + (row // sc_div) * stride_sm + offs_k, mask=mask, other=0.0).to(tl.float32)
        sh = tl.load(sh_ptr + (row // sh_div) * stride_shm + offs_k, mask=mask, other=0.0).to(tl.float32)
        vals = tl.where(mask, diff * inv_std * (1.0 + sc) + sh, 0.0)

        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)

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
def _ln_adaln_quant_multi_pass_kernel(
    x_ptr, y_ptr, gate_ptr, sc_ptr, sh_ptr,
    x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K,
    stride_xm, stride_ym, stride_gm, stride_sm, stride_shm, stride_qm, stride_bm,
    gate_div, sc_div, sh_div,
    eps,
    HAS_RESIDUAL: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * stride_xm
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        g_row = (row // gate_div) * stride_gm
        sc_row = (row // sc_div) * stride_sm
        sh_row = (row // sh_div) * stride_shm

        # Pass 1: apply residual ONCE (if any) and compute mean + variance
        sum_x = 0.0
        sum_x2 = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            if HAS_RESIDUAL:
                yf = tl.load(y_ptr + row * stride_ym + offs_k, mask=mask, other=0.0).to(tl.float32)
                gf = tl.load(gate_ptr + g_row + offs_k, mask=mask, other=0.0).to(tl.float32)
                x_new = (xf + gf * yf).to(x_ptr.dtype.element_ty)
                tl.store(x_row_ptr + offs_k, x_new, mask=mask)
                xf = x_new.to(tl.float32)
            xf_m = tl.where(mask, xf, 0.0)
            sum_x += tl.sum(xf_m, axis=0)
            sum_x2 += tl.sum(xf_m * xf_m, axis=0)

        mean = sum_x / K
        var = tl.maximum(sum_x2 / K - mean * mean, 0.0)
        inv_std = tl.rsqrt(var + eps)

        # Pass 2: compute row_max (and optional bf16 output)
        row_max = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(sc_ptr + sc_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + sh_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = tl.where(mask, (xf - mean) * inv_std * (1.0 + sc) + sh, 0.0)
            if RETURN_BF16:
                tl.store(bf16_ptr + row * stride_bm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

        scale = tl.maximum(row_max / 127.0, 1e-8)
        inv_scale = 1.0 / scale
        tl.store(x_sc_ptr + row, scale)

        # Pass 3: quantize & store int8
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            xf = tl.load(x_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            sc = tl.load(sc_ptr + sc_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            sh = tl.load(sh_ptr + sh_row + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = ((xf - mean) * inv_std * (1.0 + sc) + sh) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


def _run_ln_adaln_quant(
    x: torch.Tensor,
    y: torch.Tensor | None,
    gate: torch.Tensor | None,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    K = x.shape[-1]
    M = x.numel() // K
    dev = x.device
    has_residual = y is not None and gate is not None

    x_is_contig = x.is_contiguous()
    if not x_is_contig:
        if has_residual:
            x.addcmul_(gate, y)
            has_residual = False
        x_2d = x.reshape(M, K).contiguous()
    else:
        x_2d = x.view(M, K)

    if has_residual:
        y_2d = y.reshape(M, K)
        if not y_2d.is_contiguous():
            y_2d = y_2d.contiguous()
        gate_2d, stride_gm, gate_div = _prepare_mod_2d(gate, M, K, dev)
    else:
        y_2d = x_2d
        gate_2d, stride_gm, gate_div = x_2d, 0, M

    sc_2d, stride_sm, sc_div = _prepare_mod_2d(scale, M, K, dev)
    sh_2d, stride_shm, sh_div = _prepare_mod_2d(shift, M, K, dev)

    rows = M_pad if (M_pad is not None and M_pad > M) else M
    bf_dtype = out_dtype or x.dtype
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=bf_dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else x_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if (block_k >= 8192 or (has_residual and block_k >= 4096)) else 4
        _ln_adaln_quant_single_pass_kernel[(rows,)](
            x_2d, y_2d, gate_2d, sc_2d, sh_2d,
            x_int8, x_sc, bf_ptr,
            M, K,
            x_2d.stride(0), y_2d.stride(0), stride_gm, stride_sm, stride_shm, x_int8.stride(0), bf_stride,
            gate_div, sc_div, sh_div,
            float(eps),
            HAS_RESIDUAL=has_residual,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _ln_adaln_quant_multi_pass_kernel[(rows,)](
            x_2d, y_2d, gate_2d, sc_2d, sh_2d,
            x_int8, x_sc, bf_ptr,
            M, K,
            x_2d.stride(0), y_2d.stride(0), stride_gm, stride_sm, stride_shm, x_int8.stride(0), bf_stride,
            gate_div, sc_div, sh_div,
            float(eps),
            HAS_RESIDUAL=has_residual,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


def ln_adaln_quant_int8(
    x: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_ln_adaln_quant(
        x, None, None, scale, shift,
        eps=eps, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype,
    )


def res_ln_adaln_quant_int8(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_ln_adaln_quant(
        x, y, gate, scale, shift,
        eps=eps, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype,
    )


# ---------------------------------------------------------------------------
# Block-level fused dispatch helpers for MOSS & Anima
# ---------------------------------------------------------------------------

def _max_m_pad(mods, M: int) -> int | None:
    mp = None
    for m in mods:
        p = m.get_m_pad(M)
        if p is not None and (mp is None or p > mp):
            mp = p
    return mp


def moss_fused_norm_qkv(blk, x: torch.Tensor, mod) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not _AUTOROUND_FUSED_OPS or not x.is_cuda:
        return None
    from ..patcher import AutoRoundLinear
    import comfy.ops

    M = x.shape[0] * x.shape[1]
    if blk.fused_qkv:
        qkv_lin = blk.proj["qkv"]
        if not isinstance(qkv_lin, AutoRoundLinear) or not qkv_lin.can_use_prequant(M, True):
            return None
        mods = (qkv_lin,)
    else:
        q_lin, k_lin, v_lin = blk.proj["q"], blk.proj["k"], blk.proj["v"]
        mods = (q_lin, k_lin, v_lin)
        if not all(isinstance(m, AutoRoundLinear) and m.can_use_prequant(M, True) for m in mods):
            return None

    orig_shape = x.shape[:-1]
    need_bf16 = any(m.needs_bf16_input() for m in mods)
    m_pad = _max_m_pad(mods, M)
    weight, _, stream = comfy.ops.cast_bias_weight(blk.norm1, x, offloadable=True)
    try:
        x_int8, x_sc, x_bf16 = rms_adaln_quant_int8(
            x, weight, mod[1], mod[0],
            eps=blk.norm1.eps, return_bf16=need_bf16, M_pad=m_pad, out_dtype=x.dtype,
        )
    finally:
        comfy.ops.uncast_bias_weight(blk.norm1, weight, None, stream)

    if blk.fused_qkv:
        return qkv_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype).chunk(3, dim=-1)
    q = q_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    k = k_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    v = v_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    return q, k, v


def moss_fused_res_norm_ffn_up_gate(
    blk, x: torch.Tensor, proj_o_out: torch.Tensor, mod
) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not _AUTOROUND_FUSED_OPS or not x.is_cuda:
        return None
    from ..patcher import AutoRoundLinear
    import comfy.ops

    up_lin = blk.proj["ffn_up_gate"]
    M = x.shape[0] * x.shape[1]
    if not isinstance(up_lin, AutoRoundLinear) or not up_lin.can_use_prequant(M, True):
        return None

    orig_shape = x.shape[:-1]
    weight, _, stream = comfy.ops.cast_bias_weight(blk.norm2, x, offloadable=True)
    try:
        x_int8, x_sc, x_bf16 = res_rms_adaln_quant_int8(
            x, proj_o_out, mod[2], weight, mod[4], mod[3],
            eps=blk.norm2.eps,
            return_bf16=up_lin.needs_bf16_input(),
            M_pad=up_lin.get_m_pad(M),
            out_dtype=x.dtype,
        )
    finally:
        comfy.ops.uncast_bias_weight(blk.norm2, weight, None, stream)

    y = up_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    return x, y


def _patch_moss_blocks(dm):
    from comfy.ldm.moss_image.model import attention as moss_attention, modulate, residual
    import comfy.model_management
    import comfy.ops

    for block in dm.layers:
        if getattr(block.forward, "_autoround_fused_patched", False):
            continue
        orig_forward = block.forward

        def _make_moss_fused(blk, orig_fn):
            def _fused_forward(x, mod, pe, transformer_options={}, ref=None, ref_kv=None, kv_out=None, mask=None):
                if ref is not None or comfy.model_management.in_training or not x.is_cuda or not _AUTOROUND_FUSED_OPS:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)

                qkv = moss_fused_norm_qkv(blk, x, mod)
                if qkv is None:
                    return orig_fn(x, mod, pe, transformer_options, ref, ref_kv, kv_out, mask)
                q, k, v = qkv
                out = moss_attention(
                    q, k, v, blk.q_norm, blk.k_norm, pe, blk.num_heads, blk.comfy_attention,
                    transformer_options, ref_kv, kv_out, mask,
                )
                del q, k, v
                proj_o_out = blk.proj["o"](out)
                del out

                res_ffn = moss_fused_res_norm_ffn_up_gate(blk, x, proj_o_out, mod)
                if res_ffn is None:
                    x = residual(x, proj_o_out, mod, 2, ref)
                    del proj_o_out
                    y = modulate(x, blk.norm2, mod, 3, ref)
                    y = blk.proj["ffn_up_gate"](y)
                else:
                    x, y = res_ffn
                    del proj_o_out
                return residual(x, comfy.ops.linear_input_act(blk.proj["ffn_down"], y, "situ"), mod, 5, ref)

            _fused_forward._autoround_fused_patched = True
            return _fused_forward

        block.forward = _make_moss_fused(block, orig_forward)


def _patch_anima_blocks(dm):
    from einops import rearrange
    from comfy.ldm.modules.attention import AttentionTensorContainer
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    from ..patcher import AutoRoundLinear

    # 1. Per-step cross-attention context quant cache on MiniTrainDIT._forward
    if not getattr(dm._forward, "_autoround_fused_patched", False):
        orig_dm_forward = dm._forward

        def _fused_dm_forward(*args, **kwargs):
            dm._autoround_ctx_cache = {}
            try:
                return orig_dm_forward(*args, **kwargs)
            finally:
                dm._autoround_ctx_cache = None

        _fused_dm_forward._autoround_fused_patched = True
        dm._forward = _fused_dm_forward

    def _get_cached_ctx_quant(context: torch.Tensor, mods, compute_dtype: torch.dtype):
        c_2d = context.reshape(-1, context.shape[-1])
        if c_2d.dtype != compute_dtype:
            c_2d = c_2d.to(compute_dtype)
        if not c_2d.is_contiguous():
            c_2d = c_2d.contiguous()
        M_c = c_2d.shape[0]
        m_pad = _max_m_pad(mods, M_c)
        cache = getattr(dm, "_autoround_ctx_cache", None)
        key = (context.data_ptr(), tuple(context.shape), str(context.device), compute_dtype, m_pad)
        if cache is not None and key in cache:
            return cache[key]
        from .w8a8_hip import quantize_row_int8
        c_int8, c_sc = quantize_row_int8(c_2d, M_pad=m_pad)
        val = (c_int8, c_sc, c_2d)
        if cache is not None:
            cache[key] = val
        return val

    for block in dm.blocks:
        # 2. GPT2FeedForward: fuse nn.GELU() + INT8 quant -> layer2.forward_prequant
        mlp = block.mlp
        if not getattr(mlp.forward, "_autoround_fused_patched", False):
            orig_mlp_fwd = mlp.forward

            def _make_mlp_fused(m_mod, orig_fn):
                def _fused_mlp(x: torch.Tensor) -> torch.Tensor:
                    if not _AUTOROUND_FUSED_OPS or comfy.model_management.in_training or not x.is_cuda:
                        return orig_fn(x)
                    h = m_mod.layer1(x)
                    l2 = m_mod.layer2
                    M = h.numel() // h.shape[-1]
                    if isinstance(l2, AutoRoundLinear) and l2.can_use_prequant(M, True):
                        h_2d = h.reshape(M, h.shape[-1])
                        if not h_2d.is_contiguous():
                            h_2d = h_2d.contiguous()
                        x_i8, x_sc, x_bf = gelu_quant_int8(
                            h_2d, return_bf16=l2.needs_bf16_input(), M_pad=l2.get_m_pad(M)
                        )
                        return l2.forward_prequant(x_i8, x_sc, x_bf, h.shape[:-1], h.dtype)
                    return l2(m_mod.activation(h))

                _fused_mlp._autoround_fused_patched = True
                return _fused_mlp

            mlp.forward = _make_mlp_fused(mlp, orig_mlp_fwd)

        # 3. Attention.compute_qkv: consume prequantized Q (and cached context for cross_attn)
        for attn_mod in (block.self_attn, block.cross_attn):
            if getattr(attn_mod.compute_qkv, "_autoround_fused_patched", False):
                continue
            orig_qkv = attn_mod.compute_qkv

            def _make_qkv_fused(amod, orig_fn):
                def _fused_compute_qkv(x, context=None, rope_emb=None, transformer_options={}):
                    prequant_q = getattr(amod, "_autoround_prequant_q", None)
                    patches = (transformer_options or {}).get("patches", {})
                    patch_name = "attn1_patch" if amod.is_selfattn else "attn2_patch"
                    if (
                        not _AUTOROUND_FUSED_OPS
                        or comfy.model_management.in_training
                        or not x.is_cuda
                        or patch_name in patches
                        or prequant_q is None
                    ):
                        return orig_fn(x, context=context, rope_emb=rope_emb, transformer_options=transformer_options)

                    x_i8, x_sc, x_bf, orig_shape, out_dtype = prequant_q
                    q = amod.q_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype)

                    if amod.is_selfattn and context is None:
                        k = amod.k_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype)
                        v = amod.v_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype)
                    else:
                        ctx = x if context is None else context
                        M_c = ctx.numel() // ctx.shape[-1]
                        if (
                            isinstance(amod.k_proj, AutoRoundLinear)
                            and isinstance(amod.v_proj, AutoRoundLinear)
                            and amod.k_proj.can_use_prequant(M_c, True)
                            and amod.v_proj.can_use_prequant(M_c, True)
                        ):
                            c_i8, c_sc, c_2d = _get_cached_ctx_quant(ctx, (amod.k_proj, amod.v_proj), out_dtype)
                            k_bf = c_2d if amod.k_proj.needs_bf16_input() else None
                            v_bf = c_2d if amod.v_proj.needs_bf16_input() else None
                            k = amod.k_proj.forward_prequant(c_i8, c_sc, k_bf, ctx.shape[:-1], out_dtype)
                            v = amod.v_proj.forward_prequant(c_i8, c_sc, v_bf, ctx.shape[:-1], out_dtype)
                        else:
                            k = amod.k_proj(ctx)
                            v = amod.v_proj(ctx)

                    q, k, v = map(
                        lambda t: rearrange(t, "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim),
                        (q, k, v),
                    )
                    v = amod.v_norm(v)
                    if amod.is_selfattn and rope_emb is not None:
                        q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(amod.q_norm, q, offloadable=True)
                        k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(amod.k_norm, k, offloadable=True)
                        q, k = comfy.quant_ops.ck.rms_rope_split_half(
                            q, k, rope_emb, q_scale, k_scale, amod.q_norm.eps
                        )
                        comfy.ops.uncast_bias_weight(amod.q_norm, q_scale, None, q_offload_stream)
                        comfy.ops.uncast_bias_weight(amod.k_norm, k_scale, None, k_offload_stream)
                    else:
                        q = amod.q_norm(q)
                        k = amod.k_norm(k)
                    return q, k, v

                _fused_compute_qkv._autoround_fused_patched = True
                return _fused_compute_qkv

            attn_mod.compute_qkv = _make_qkv_fused(attn_mod, orig_qkv)

        # 4. Block.forward: fuse adaLN + residual + INT8 quant
        if getattr(block.forward, "_autoround_fused_patched", False):
            continue
        orig_blk_fwd = block.forward

        def _make_anima_blk_fused(blk, orig_fn):
            def _fused_block(
                x_B_T_H_W_D,
                emb_B_T_D,
                crossattn_emb,
                rope_emb_L_1_1_D=None,
                adaln_lora_B_T_3D=None,
                extra_per_block_pos_emb=None,
                transformer_options={},
            ):
                if (
                    not _AUTOROUND_FUSED_OPS
                    or comfy.model_management.in_training
                    or not x_B_T_H_W_D.is_cuda
                ):
                    return orig_fn(
                        x_B_T_H_W_D, emb_B_T_D, crossattn_emb,
                        rope_emb_L_1_1_D=rope_emb_L_1_1_D,
                        adaln_lora_B_T_3D=adaln_lora_B_T_3D,
                        extra_per_block_pos_emb=extra_per_block_pos_emb,
                        transformer_options=transformer_options,
                    )

                residual_dtype = x_B_T_H_W_D.dtype
                compute_dtype = emb_B_T_D.dtype
                if extra_per_block_pos_emb is not None:
                    x_B_T_H_W_D = x_B_T_H_W_D + extra_per_block_pos_emb
                else:
                    x_B_T_H_W_D = x_B_T_H_W_D.clone()

                if blk.use_adaln_lora:
                    sh_sa, sc_sa, gt_sa = (blk.adaln_modulation_self_attn(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
                    sh_ca, sc_ca, gt_ca = (blk.adaln_modulation_cross_attn(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
                    sh_ml, sc_ml, gt_ml = (blk.adaln_modulation_mlp(emb_B_T_D) + adaln_lora_B_T_3D).chunk(3, dim=-1)
                else:
                    sh_sa, sc_sa, gt_sa = blk.adaln_modulation_self_attn(emb_B_T_D).chunk(3, dim=-1)
                    sh_ca, sc_ca, gt_ca = blk.adaln_modulation_cross_attn(emb_B_T_D).chunk(3, dim=-1)
                    sh_ml, sc_ml, gt_ml = blk.adaln_modulation_mlp(emb_B_T_D).chunk(3, dim=-1)

                sh_sa = rearrange(sh_sa, "b t d -> b t 1 1 d")
                sc_sa = rearrange(sc_sa, "b t d -> b t 1 1 d")
                gt_sa = rearrange(gt_sa, "b t d -> b t 1 1 d")
                sh_ca = rearrange(sh_ca, "b t d -> b t 1 1 d")
                sc_ca = rearrange(sc_ca, "b t d -> b t 1 1 d")
                gt_ca = rearrange(gt_ca, "b t d -> b t 1 1 d")
                sh_ml = rearrange(sh_ml, "b t d -> b t 1 1 d")
                sc_ml = rearrange(sc_ml, "b t d -> b t 1 1 d")
                gt_ml = rearrange(gt_ml, "b t d -> b t 1 1 d")

                B, T, H, W, D = x_B_T_H_W_D.shape
                M = B * T * H * W
                patches = (transformer_options or {}).get("patches", {})

                # 1. Self-attention
                sa_mods = (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj)
                if (
                    "attn1_patch" not in patches
                    and all(isinstance(m, AutoRoundLinear) and m.can_use_prequant(M, True) for m in sa_mods)
                ):
                    sa_i8, sa_sc, sa_bf = ln_adaln_quant_int8(
                        x_B_T_H_W_D, sc_sa, sh_sa,
                        eps=blk.layer_norm_self_attn.eps,
                        return_bf16=any(m.needs_bf16_input() for m in sa_mods),
                        M_pad=_max_m_pad(sa_mods, M),
                        out_dtype=compute_dtype,
                    )
                    blk.self_attn._autoround_prequant_q = (sa_i8, sa_sc, sa_bf, (B, T * H * W), compute_dtype)
                    try:
                        sa_out = blk.self_attn(
                            x_B_T_H_W_D.reshape(B, T * H * W, D),
                            None,
                            rope_emb=rope_emb_L_1_1_D,
                            transformer_options=transformer_options,
                        )
                    finally:
                        blk.self_attn._autoround_prequant_q = None
                else:
                    norm_sa = (blk.layer_norm_self_attn(x_B_T_H_W_D) * (1 + sc_sa) + sh_sa).to(compute_dtype)
                    sa_out = blk.self_attn(
                        norm_sa.reshape(B, T * H * W, D),
                        None,
                        rope_emb=rope_emb_L_1_1_D,
                        transformer_options=transformer_options,
                    )
                res_sa = sa_out.reshape(B, T, H, W, D).to(residual_dtype)
                del sa_out

                # 2. Cross-attention (fuse residual + ln_adaln + quant when attn2_patch absent)
                ca_q = blk.cross_attn.q_proj
                if (
                    "attn2_patch" not in patches
                    and isinstance(ca_q, AutoRoundLinear)
                    and ca_q.can_use_prequant(M, True)
                ):
                    ca_i8, ca_sc, ca_bf = res_ln_adaln_quant_int8(
                        x_B_T_H_W_D, res_sa, gt_sa.to(residual_dtype), sc_ca, sh_ca,
                        eps=blk.layer_norm_cross_attn.eps,
                        return_bf16=ca_q.needs_bf16_input(),
                        M_pad=ca_q.get_m_pad(M),
                        out_dtype=compute_dtype,
                    )
                    del res_sa
                    blk.cross_attn._autoround_prequant_q = (ca_i8, ca_sc, ca_bf, (B, T * H * W), compute_dtype)
                    try:
                        ca_out = blk.cross_attn(
                            x_B_T_H_W_D.reshape(B, T * H * W, D),
                            crossattn_emb,
                            rope_emb=rope_emb_L_1_1_D,
                            transformer_options=transformer_options,
                        )
                    finally:
                        blk.cross_attn._autoround_prequant_q = None
                else:
                    x_B_T_H_W_D = torch.addcmul(x_B_T_H_W_D, gt_sa.to(residual_dtype), res_sa)
                    del res_sa
                    norm_ca = (blk.layer_norm_cross_attn(x_B_T_H_W_D) * (1 + sc_ca) + sh_ca).to(compute_dtype)
                    ca_out = blk.cross_attn(
                        norm_ca.reshape(B, T * H * W, D),
                        crossattn_emb,
                        rope_emb=rope_emb_L_1_1_D,
                        transformer_options=transformer_options,
                    )
                res_ca = ca_out.reshape(B, T, H, W, D).to(residual_dtype)
                del ca_out

                # 3. MLP (fuse residual + ln_adaln + quant -> layer1 -> gelu_quant -> layer2)
                mlp_l1 = blk.mlp.layer1
                mlp_l2 = blk.mlp.layer2
                if (
                    "mlp_patch" not in patches
                    and isinstance(mlp_l1, AutoRoundLinear)
                    and mlp_l1.can_use_prequant(M, True)
                ):
                    ml_i8, ml_sc, ml_bf = res_ln_adaln_quant_int8(
                        x_B_T_H_W_D, res_ca, gt_ca.to(residual_dtype), sc_ml, sh_ml,
                        eps=blk.layer_norm_mlp.eps,
                        return_bf16=mlp_l1.needs_bf16_input(),
                        M_pad=mlp_l1.get_m_pad(M),
                        out_dtype=compute_dtype,
                    )
                    del res_ca
                    h1 = mlp_l1.forward_prequant(ml_i8, ml_sc, ml_bf, (B, T, H, W), compute_dtype)
                    if isinstance(mlp_l2, AutoRoundLinear) and mlp_l2.can_use_prequant(M, True):
                        h1_2d = h1.reshape(M, h1.shape[-1])
                        if not h1_2d.is_contiguous():
                            h1_2d = h1_2d.contiguous()
                        g_i8, g_sc, g_bf = gelu_quant_int8(
                            h1_2d, return_bf16=mlp_l2.needs_bf16_input(), M_pad=mlp_l2.get_m_pad(M)
                        )
                        res_mlp = mlp_l2.forward_prequant(g_i8, g_sc, g_bf, (B, T, H, W), compute_dtype)
                    else:
                        res_mlp = mlp_l2(blk.mlp.activation(h1))
                else:
                    x_B_T_H_W_D = torch.addcmul(x_B_T_H_W_D, gt_ca.to(residual_dtype), res_ca)
                    del res_ca
                    norm_ml = (blk.layer_norm_mlp(x_B_T_H_W_D) * (1 + sc_ml) + sh_ml).to(compute_dtype)
                    if "mlp_patch" in patches:
                        args = {"x": norm_ml, "transformer_options": transformer_options}
                        for p in patches["mlp_patch"]:
                            args = p(args)
                        norm_ml = args["x"]
                    res_mlp = blk.mlp(norm_ml)

                return torch.addcmul(x_B_T_H_W_D, gt_ml.to(residual_dtype), res_mlp.to(residual_dtype))

            _fused_block._autoround_fused_patched = True
            return _fused_block

        block.forward = _make_anima_blk_fused(block, orig_blk_fwd)


def patch_fused_blocks(diffusion_model):
    """Attach fused norm/act+INT8-quant block wrappers for MOSS-Image and Anima."""
    if not _AUTOROUND_FUSED_OPS or diffusion_model is None:
        return
    from ..nag.moss import is_moss_model
    from ..spatial_cache.anima import is_anima_model

    if is_moss_model(diffusion_model):
        _patch_moss_blocks(diffusion_model)
    elif is_anima_model(diffusion_model):
        _patch_anima_blocks(diffusion_model)
