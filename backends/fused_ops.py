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
    USE_TANH: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        v = tl.load(x_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(tl.float32)
        if USE_TANH:
            z = 0.7978845608028654 * (v + 0.044715 * v * v * v)
            vals = v * tl.sigmoid(2.0 * z)
        else:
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
    USE_TANH: tl.constexpr,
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
            if USE_TANH:
                z = 0.7978845608028654 * (v + 0.044715 * v * v * v)
                vals = v * tl.sigmoid(2.0 * z)
            else:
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
            if USE_TANH:
                z = 0.7978845608028654 * (v + 0.044715 * v * v * v)
                vals = (v * tl.sigmoid(2.0 * z)) * inv_scale
            else:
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
    approximate: str = "none",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    M, K = x_2d.shape
    rows = M_pad if (M_pad is not None and M_pad > M) else M
    dev = x_2d.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=x_2d.dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else x_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0
    use_tanh = approximate == "tanh"

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _gelu_quant_single_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc, bf_ptr,
            M, K, x_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            USE_TANH=use_tanh,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _gelu_quant_two_pass_kernel[(rows,)](
            x_2d, x_int8, x_sc, bf_ptr,
            M, K, x_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            USE_TANH=use_tanh,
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
# 7. Anima fused RMSNorm + 3D Split-Half RoPE
# ---------------------------------------------------------------------------

@triton.jit
def _rms_norm_rope_split_half_kernel(
    q_ptr, k_ptr, v_ptr, rope_ptr, qw_ptr, kw_ptr,
    q_out_ptr, k_out_ptr, v_out_ptr,
    S, H, D, HALF,
    stride_qb, stride_qs, stride_qh, stride_qd,
    stride_kb, stride_ks, stride_kh, stride_kd,
    stride_vb, stride_vs, stride_vh, stride_vd,
    stride_rb, stride_rs, stride_rd, stride_ri, stride_rj,
    stride_ob, stride_os, stride_oh, stride_od,
    stride_vob, stride_vos, stride_voh, stride_vod,
    eps,
    HAS_V: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    b = bs // S
    s = bs % S

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_d = tl.arange(0, BLOCK_HALF)
    d_mask = offs_d < HALF
    mask_2d = h_mask[:, None] & d_mask[None, :]

    rope_base = rope_ptr + b * stride_rb + s * stride_rs + offs_d * stride_rd
    r00 = tl.load(rope_base, mask=d_mask, other=1.0).to(tl.float32)
    r01 = tl.load(rope_base + stride_rj, mask=d_mask, other=0.0).to(tl.float32)
    r10 = tl.load(rope_base + stride_ri, mask=d_mask, other=0.0).to(tl.float32)
    r11 = tl.load(rope_base + stride_ri + stride_rj, mask=d_mask, other=1.0).to(tl.float32)

    qw0 = tl.load(qw_ptr + offs_d, mask=d_mask, other=1.0).to(tl.float32)
    qw1 = tl.load(qw_ptr + HALF + offs_d, mask=d_mask, other=1.0).to(tl.float32)
    kw0 = tl.load(kw_ptr + offs_d, mask=d_mask, other=1.0).to(tl.float32)
    kw1 = tl.load(kw_ptr + HALF + offs_d, mask=d_mask, other=1.0).to(tl.float32)

    q_base = q_ptr + b * stride_qb + s * stride_qs + offs_h[:, None] * stride_qh
    q0 = tl.load(q_base + offs_d[None, :] * stride_qd, mask=mask_2d, other=0.0).to(tl.float32)
    q1 = tl.load(q_base + (HALF + offs_d[None, :]) * stride_qd, mask=mask_2d, other=0.0).to(tl.float32)
    inv_rms_q = tl.rsqrt(tl.sum(q0 * q0 + q1 * q1, axis=1) / D + eps)[:, None]
    qn0 = q0 * inv_rms_q * qw0[None, :]
    qn1 = q1 * inv_rms_q * qw1[None, :]
    qo0 = qn0 * r00[None, :] + qn1 * r01[None, :]
    qo1 = qn1 * r11[None, :] + qn0 * r10[None, :]
    qo_base = q_out_ptr + b * stride_ob + s * stride_os + offs_h[:, None] * stride_oh
    tl.store(qo_base + offs_d[None, :] * stride_od, qo0.to(q_out_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(qo_base + (HALF + offs_d[None, :]) * stride_od, qo1.to(q_out_ptr.dtype.element_ty), mask=mask_2d)

    k_base = k_ptr + b * stride_kb + s * stride_ks + offs_h[:, None] * stride_kh
    k0 = tl.load(k_base + offs_d[None, :] * stride_kd, mask=mask_2d, other=0.0).to(tl.float32)
    k1 = tl.load(k_base + (HALF + offs_d[None, :]) * stride_kd, mask=mask_2d, other=0.0).to(tl.float32)
    inv_rms_k = tl.rsqrt(tl.sum(k0 * k0 + k1 * k1, axis=1) / D + eps)[:, None]
    kn0 = k0 * inv_rms_k * kw0[None, :]
    kn1 = k1 * inv_rms_k * kw1[None, :]
    ko0 = kn0 * r00[None, :] + kn1 * r01[None, :]
    ko1 = kn1 * r11[None, :] + kn0 * r10[None, :]
    ko_base = k_out_ptr + b * stride_ob + s * stride_os + offs_h[:, None] * stride_oh
    tl.store(ko_base + offs_d[None, :] * stride_od, ko0.to(k_out_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(ko_base + (HALF + offs_d[None, :]) * stride_od, ko1.to(k_out_ptr.dtype.element_ty), mask=mask_2d)

    if HAS_V:
        v_base = v_ptr + b * stride_vb + s * stride_vs + offs_h[:, None] * stride_vh
        v0 = tl.load(v_base + offs_d[None, :] * stride_vd, mask=mask_2d, other=0.0)
        v1 = tl.load(v_base + (HALF + offs_d[None, :]) * stride_vd, mask=mask_2d, other=0.0)
        vo_base = v_out_ptr + b * stride_vob + s * stride_vos + offs_h[:, None] * stride_voh
        tl.store(vo_base + offs_d[None, :] * stride_vod, v0.to(v_out_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(vo_base + (HALF + offs_d[None, :]) * stride_vod, v1.to(v_out_ptr.dtype.element_ty), mask=mask_2d)


def rms_norm_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    rope_emb: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    output_bhsd: bool = False,
    v: torch.Tensor | None = None,
):
    B, S, H, D = q.shape
    if not q.is_cuda or D % 2 != 0 or D > 256 or q.shape != k.shape or (v is not None and v.shape != q.shape):
        import comfy.quant_ops
        q_o, k_o = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_emb, q_weight, k_weight, eps)
        if output_bhsd:
            q_o = q_o.transpose(1, 2).contiguous()
            k_o = k_o.transpose(1, 2).contiguous()
            if v is not None:
                return q_o, k_o, v.transpose(1, 2).contiguous()
        elif v is not None:
            return q_o, k_o, v
        return q_o, k_o

    if rope_emb.ndim == 6:
        rope_5d = rope_emb.squeeze(2)
    elif rope_emb.ndim == 5:
        rope_5d = rope_emb
    elif rope_emb.ndim == 4:
        rope_5d = rope_emb.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported rope_emb ndim={rope_emb.ndim}, shape={tuple(rope_emb.shape)}")

    if rope_5d.device != q.device:
        rope_5d = rope_5d.to(q.device, non_blocking=True)
    qw = q_weight.reshape(-1)
    kw = k_weight.reshape(-1)
    if qw.device != q.device:
        qw = qw.to(q.device, non_blocking=True)
    if kw.device != q.device:
        kw = kw.to(q.device, non_blocking=True)
    if not qw.is_contiguous():
        qw = qw.contiguous()
    if not kw.is_contiguous():
        kw = kw.contiguous()

    if output_bhsd:
        q_out = torch.empty((B, H, S, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty((B, H, S, D), device=k.device, dtype=k.dtype)
        stride_ob, stride_os, stride_oh, stride_od = q_out.stride(0), q_out.stride(2), q_out.stride(1), q_out.stride(3)
        if v is not None:
            v_out = torch.empty((B, H, S, D), device=v.device, dtype=v.dtype)
            stride_vob, stride_vos, stride_voh, stride_vod = v_out.stride(0), v_out.stride(2), v_out.stride(1), v_out.stride(3)
        else:
            v_out = q_out
            stride_vob = stride_vos = stride_voh = stride_vod = 0
    else:
        q_out = torch.empty((B, S, H, D), device=q.device, dtype=q.dtype)
        k_out = torch.empty((B, S, H, D), device=k.device, dtype=k.dtype)
        stride_ob, stride_os, stride_oh, stride_od = q_out.stride()
        if v is not None:
            v_out = torch.empty((B, S, H, D), device=v.device, dtype=v.dtype)
            stride_vob, stride_vos, stride_voh, stride_vod = v_out.stride()
        else:
            v_out = q_out
            stride_vob = stride_vos = stride_voh = stride_vod = 0

    v_arg = v if v is not None else q
    stride_vb, stride_vs, stride_vh, stride_vd = v_arg.stride()
    stride_rb = 0 if rope_5d.shape[0] == 1 else rope_5d.stride(0)
    half = D // 2
    block_half = max(16, triton.next_power_of_2(half))
    block_h = min(max(1, triton.next_power_of_2(H)), 16)
    grid = (B * S, triton.cdiv(H, block_h))

    _rms_norm_rope_split_half_kernel[grid](
        q, k, v_arg, rope_5d, qw, kw,
        q_out, k_out, v_out,
        S, H, D, half,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        stride_vb, stride_vs, stride_vh, stride_vd,
        stride_rb, rope_5d.stride(1), rope_5d.stride(2), rope_5d.stride(3), rope_5d.stride(4),
        stride_ob, stride_os, stride_oh, stride_od,
        stride_vob, stride_vos, stride_voh, stride_vod,
        float(eps),
        HAS_V=(v is not None),
        BLOCK_H=block_h,
        BLOCK_HALF=block_half,
        num_warps=4,
    )
    if v is not None:
        return q_out, k_out, v_out
    return q_out, k_out


# ---------------------------------------------------------------------------
# 7b. SeedVR2 DiT Fusions (SwiGLU, Residual+RMSNorm+AdaLN, QK-Norm+Interleaved RoPE)
# ---------------------------------------------------------------------------

@triton.jit
def _swiglu_bf16_kernel(
    gate_ptr, up_ptr, out_ptr, N,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    out = (g * tl.sigmoid(g)) * u
    tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu_bf16(gate: torch.Tensor, up: torch.Tensor, inplace: bool = False) -> torch.Tensor:
    if not gate.is_cuda or gate.shape != up.shape or not gate.is_contiguous() or not up.is_contiguous():
        if inplace and not gate.requires_grad:
            return torch.nn.functional.silu(gate, inplace=True).mul_(up)
        return torch.nn.functional.silu(gate) * up
    n = gate.numel()
    if n == 0:
        return gate if (inplace and not gate.requires_grad) else torch.empty_like(gate)
    out = gate if (inplace and not gate.requires_grad) else torch.empty_like(gate)
    _swiglu_bf16_kernel[(triton.cdiv(n, 1024),)](gate, up, out, n, BLOCK=1024, num_warps=4)
    return out


@triton.jit
def _swiglu_quant_single_pass_kernel(
    gate_ptr, up_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_gm, stride_um, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        g = tl.load(gate_ptr + row * stride_gm + offs_k, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row * stride_um + offs_k, mask=mask, other=0.0).to(tl.float32)
        vals = (g * tl.sigmoid(g)) * u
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
def _swiglu_quant_two_pass_kernel(
    gate_ptr, up_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_gm, stride_um, stride_qm, stride_bm,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    g_row_ptr = gate_ptr + row * stride_gm
    u_row_ptr = up_ptr + row * stride_um
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        row_max = 0.0
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            mask = offs_k < K
            g = tl.load(g_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(u_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = (g * tl.sigmoid(g)) * u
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
            g = tl.load(g_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            u = tl.load(u_row_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = ((g * tl.sigmoid(g)) * u) * inv_scale
            rounded = tl.where(vals >= 0.0, vals + 0.5, vals - 0.5).to(tl.int32)
            q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
            tl.store(q_row_ptr + offs_k, q, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_K,), dtype=tl.int8)
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, zeros, mask=offs_k < K)


def swiglu_quant_int8(
    gate_2d: torch.Tensor,
    up_2d: torch.Tensor,
    return_bf16: bool = False,
    M_pad: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    M, K = gate_2d.shape
    rows = M_pad if (M_pad is not None and M_pad > M) else M
    dev = gate_2d.device
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=gate_2d.dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else gate_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _swiglu_quant_single_pass_kernel[(rows,)](
            gate_2d, up_2d, x_int8, x_sc, bf_ptr,
            M, K, gate_2d.stride(0), up_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _swiglu_quant_two_pass_kernel[(rows,)](
            gate_2d, up_2d, x_int8, x_sc, bf_ptr,
            M, K, gate_2d.stride(0), up_2d.stride(0), x_int8.stride(0), bf_stride,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


@triton.jit
def _seedvr2_res_rms_adaln_kernel(
    x_ptr, y_ptr, gate_ptr, scale_ptr, shift_ptr,
    x_out_ptr, out_ptr,
    M, K,
    stride_xm, stride_ym, stride_xom, stride_om,
    eps,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= M:
        return
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K

    x = tl.load(x_ptr + row * stride_xm + offs_k, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + row * stride_ym + offs_k, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
    sc = tl.load(scale_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)
    sh = tl.load(shift_ptr + offs_k, mask=mask, other=0.0).to(tl.float32)

    x_new = x + y * g
    x_new_c = x_new.to(x_out_ptr.dtype.element_ty)
    tl.store(x_out_ptr + row * stride_xom + offs_k, x_new_c, mask=mask)

    x_f = tl.where(mask, x_new_c.to(tl.float32), 0.0)
    inv_rms = tl.rsqrt(tl.sum(x_f * x_f, axis=0) / K + eps)
    out = x_f * inv_rms * sc + sh
    tl.store(out_ptr + row * stride_om + offs_k, out.to(out_ptr.dtype.element_ty), mask=mask)


def seedvr2_res_rms_adaln(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    eps: float = 1e-6,
    inplace_x: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    if not x.is_cuda or K > 8192:
        x_new = x.addcmul_(y, gate) if (inplace_x and not x.requires_grad) else torch.addcmul(x, y, gate)
        out = torch.nn.functional.rms_norm(x_new, (K,), eps=eps) * scale + shift
        return x_new, out

    gate_1d = gate.reshape(-1).contiguous()
    scale_1d = scale.reshape(-1).contiguous()
    shift_1d = shift.reshape(-1).contiguous()
    x_out = x if (inplace_x and x.is_contiguous() and not x.requires_grad) else torch.empty_like(x)
    out = torch.empty_like(x)
    if M == 0:
        return x_out, out

    block_k = max(256, triton.next_power_of_2(K))
    num_warps = 8 if block_k >= 8192 else 4
    _seedvr2_res_rms_adaln_kernel[(M,)](
        x, y, gate_1d, scale_1d, shift_1d,
        x_out, out,
        M, K,
        x.stride(0), y.stride(0), x_out.stride(0), out.stride(0),
        float(eps),
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return x_out, out


@triton.jit
def _rms_norm_rope_interleaved_kernel(
    q_ptr, k_ptr, freqs_ptr, qw_ptr, kw_ptr,
    q_out_ptr, k_out_ptr,
    L, H, D, HALF, R_pairs,
    stride_ql, stride_qh, stride_qd,
    stride_kl, stride_kh, stride_kd,
    stride_rl, stride_rp, stride_ri, stride_rj,
    stride_qol, stride_qoh, stride_qod,
    stride_kol, stride_koh, stride_kod,
    eps,
    HAS_ROPE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    l = tl.program_id(0)
    pid_h = tl.program_id(1)
    if l >= L:
        return

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = offs_h < H
    offs_p = tl.arange(0, BLOCK_HALF)
    p_mask = offs_p < HALF
    mask_2d = h_mask[:, None] & p_mask[None, :]

    qw_e = tl.load(qw_ptr + 2 * offs_p, mask=p_mask, other=1.0).to(tl.float32)
    qw_o = tl.load(qw_ptr + 2 * offs_p + 1, mask=p_mask, other=1.0).to(tl.float32)
    kw_e = tl.load(kw_ptr + 2 * offs_p, mask=p_mask, other=1.0).to(tl.float32)
    kw_o = tl.load(kw_ptr + 2 * offs_p + 1, mask=p_mask, other=1.0).to(tl.float32)

    q_base = q_ptr + l * stride_ql + offs_h[:, None] * stride_qh
    q_e = tl.load(q_base + (2 * offs_p[None, :]) * stride_qd, mask=mask_2d, other=0.0).to(tl.float32)
    q_o = tl.load(q_base + (2 * offs_p[None, :] + 1) * stride_qd, mask=mask_2d, other=0.0).to(tl.float32)
    inv_rms_q = tl.rsqrt(tl.sum(q_e * q_e + q_o * q_o, axis=1) / D + eps)[:, None]
    qn_e = q_e * inv_rms_q * qw_e[None, :]
    qn_o = q_o * inv_rms_q * qw_o[None, :]

    k_base = k_ptr + l * stride_kl + offs_h[:, None] * stride_kh
    k_e = tl.load(k_base + (2 * offs_p[None, :]) * stride_kd, mask=mask_2d, other=0.0).to(tl.float32)
    k_o = tl.load(k_base + (2 * offs_p[None, :] + 1) * stride_kd, mask=mask_2d, other=0.0).to(tl.float32)
    inv_rms_k = tl.rsqrt(tl.sum(k_e * k_e + k_o * k_o, axis=1) / D + eps)[:, None]
    kn_e = k_e * inv_rms_k * kw_e[None, :]
    kn_o = k_o * inv_rms_k * kw_o[None, :]

    if HAS_ROPE:
        r_mask = offs_p < R_pairs
        rope_base = freqs_ptr + l * stride_rl + offs_p * stride_rp
        r00 = tl.load(rope_base, mask=r_mask, other=1.0).to(tl.float32)
        r01 = tl.load(rope_base + stride_rj, mask=r_mask, other=0.0).to(tl.float32)
        r10 = tl.load(rope_base + stride_ri, mask=r_mask, other=0.0).to(tl.float32)
        r11 = tl.load(rope_base + stride_ri + stride_rj, mask=r_mask, other=1.0).to(tl.float32)
        qo_e = qn_e * r00[None, :] + qn_o * r01[None, :]
        qo_o = qn_e * r10[None, :] + qn_o * r11[None, :]
        ko_e = kn_e * r00[None, :] + kn_o * r01[None, :]
        ko_o = kn_e * r10[None, :] + kn_o * r11[None, :]
    else:
        qo_e, qo_o = qn_e, qn_o
        ko_e, ko_o = kn_e, kn_o

    qo_base = q_out_ptr + l * stride_qol + offs_h[:, None] * stride_qoh
    tl.store(qo_base + (2 * offs_p[None, :]) * stride_qod, qo_e.to(q_out_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(qo_base + (2 * offs_p[None, :] + 1) * stride_qod, qo_o.to(q_out_ptr.dtype.element_ty), mask=mask_2d)

    ko_base = k_out_ptr + l * stride_kol + offs_h[:, None] * stride_koh
    tl.store(ko_base + (2 * offs_p[None, :]) * stride_kod, ko_e.to(k_out_ptr.dtype.element_ty), mask=mask_2d)
    tl.store(ko_base + (2 * offs_p[None, :] + 1) * stride_kod, ko_o.to(k_out_ptr.dtype.element_ty), mask=mask_2d)


def rms_norm_rope_interleaved_partial(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor | None,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float = 1e-6,
    inplace: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    L, H, D = q.shape
    if not q.is_cuda or D % 2 != 0 or D > 256 or q.shape != k.shape:
        q_n = torch.nn.functional.rms_norm(q, (D,), weight=q_weight.to(q.dtype), eps=eps)
        k_n = torch.nn.functional.rms_norm(k, (D,), weight=k_weight.to(k.dtype), eps=eps)
        if freqs_cis is not None:
            from comfy.ldm.seedvr.model import _apply_rope1_partial
            q_n = _apply_rope1_partial(q_n, freqs_cis.to(device=q.device))
            k_n = _apply_rope1_partial(k_n, freqs_cis.to(device=k.device))
        if inplace and not q.requires_grad and not k.requires_grad:
            return q.copy_(q_n), k.copy_(k_n)
        return q_n, k_n

    qw = q_weight.reshape(-1)
    kw = k_weight.reshape(-1)
    if qw.device != q.device:
        qw = qw.to(q.device, non_blocking=True)
    if kw.device != q.device:
        kw = kw.to(q.device, non_blocking=True)
    if not qw.is_contiguous():
        qw = qw.contiguous()
    if not kw.is_contiguous():
        kw = kw.contiguous()

    has_rope = freqs_cis is not None
    if has_rope:
        if freqs_cis.device != q.device:
            freqs_cis = freqs_cis.to(q.device, non_blocking=True)
        r_pairs = freqs_cis.shape[-3]
        f_arg = freqs_cis
        srl, srp, sri, srj = freqs_cis.stride(0), freqs_cis.stride(1), freqs_cis.stride(2), freqs_cis.stride(3)
    else:
        r_pairs = 0
        f_arg = q
        srl = srp = sri = srj = 0

    can_ip = bool(inplace and not q.requires_grad and not k.requires_grad)
    q_out = q if can_ip else torch.empty_like(q)
    k_out = k if can_ip else torch.empty_like(k)

    half = D // 2
    block_half = max(16, triton.next_power_of_2(half))
    block_h = min(max(1, triton.next_power_of_2(H)), 16)
    grid = (L, triton.cdiv(H, block_h))
    _rms_norm_rope_interleaved_kernel[grid](
        q, k, f_arg, qw, kw,
        q_out, k_out,
        L, H, D, half, r_pairs,
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        srl, srp, sri, srj,
        q_out.stride(0), q_out.stride(1), q_out.stride(2),
        k_out.stride(0), k_out.stride(1), k_out.stride(2),
        float(eps),
        HAS_ROPE=has_rope,
        BLOCK_H=block_h,
        BLOCK_HALF=block_half,
        num_warps=4,
    )
    return q_out, k_out


# ---------------------------------------------------------------------------
# 8. High-Res VAE GroupNorm + SiLU & RMSNorm2D + SiLU
# ---------------------------------------------------------------------------

@triton.jit
def _gn_single_pass_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    G, C_per_g, S, T_eff,
    stride_xb, stride_xc, stride_xt,
    stride_ob, stride_oc, stride_ot,
    eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_SILU: tl.constexpr,
    BLOCK_ELEMS: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // G
    g = pid % G
    b = n // T_eff
    t = n % T_eff

    offs = tl.arange(0, BLOCK_ELEMS)
    total = C_per_g * S
    mask = offs < total
    c_off = offs // S
    s_off = offs % S
    c = g * C_per_g + c_off

    x_ptrs = x_ptr + b * stride_xb + t * stride_xt + c * stride_xc + s_off
    vals = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(vals, axis=0) / total
    diff = tl.where(mask, vals - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / total
    inv_std = tl.rsqrt(var + eps)

    w = tl.load(w_ptr + c, mask=mask, other=1.0).to(tl.float32) if HAS_WEIGHT else 1.0
    bias = tl.load(b_ptr + c, mask=mask, other=0.0).to(tl.float32) if HAS_BIAS else 0.0
    y = diff * inv_std * w + bias
    if ACT_SILU:
        y = y * tl.sigmoid(y)
    out_ptrs = out_ptr + b * stride_ob + t * stride_ot + c * stride_oc + s_off
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _gn_stats_partial_kernel(
    x_ptr, part_mean_ptr, part_m2_ptr, part_cnt_ptr,
    G, C_per_g, S, T_eff, NUM_CHUNKS,
    stride_xb, stride_xc, stride_xt,
    BLOCK_S: tl.constexpr,
):
    pid_ng = tl.program_id(0)
    pid_chunk = tl.program_id(1)
    n = pid_ng // G
    g = pid_ng % G
    b = n // T_eff
    t = n % T_eff

    chunk_size = tl.cdiv(S, NUM_CHUNKS)
    s_start = pid_chunk * chunk_size
    s_end = tl.minimum(S, s_start + chunk_size)

    mean_acc = 0.0
    m2_acc = 0.0
    cnt_acc = 0.0

    for c_off in range(0, C_per_g):
        c = g * C_per_g + c_off
        row_ptr = x_ptr + b * stride_xb + t * stride_xt + c * stride_xc
        for s in range(s_start, s_end, BLOCK_S):
            offs_s = s + tl.arange(0, BLOCK_S)
            mask = offs_s < s_end
            vals = tl.load(row_ptr + offs_s, mask=mask, other=0.0).to(tl.float32)
            cnt_tile = tl.sum(mask.to(tl.float32), axis=0)
            if cnt_tile > 0.0:
                mean_tile = tl.sum(vals, axis=0) / cnt_tile
                diff = tl.where(mask, vals - mean_tile, 0.0)
                m2_tile = tl.sum(diff * diff, axis=0)
                new_cnt = cnt_acc + cnt_tile
                delta = mean_tile - mean_acc
                mean_acc = mean_acc + delta * (cnt_tile / new_cnt)
                m2_acc = m2_acc + m2_tile + delta * delta * (cnt_acc * cnt_tile / new_cnt)
                cnt_acc = new_cnt

    out_idx = pid_ng * NUM_CHUNKS + pid_chunk
    tl.store(part_mean_ptr + out_idx, mean_acc)
    tl.store(part_m2_ptr + out_idx, m2_acc)
    tl.store(part_cnt_ptr + out_idx, cnt_acc)


@triton.jit
def _gn_stats_reduce_kernel(
    part_mean_ptr, part_m2_ptr, part_cnt_ptr, mean_out_ptr, inv_std_out_ptr,
    NUM_CHUNKS, eps,
    BLOCK_CHUNKS: tl.constexpr,
):
    pid_ng = tl.program_id(0)
    offs = tl.arange(0, BLOCK_CHUNKS)
    mask = offs < NUM_CHUNKS
    base = pid_ng * NUM_CHUNKS
    m = tl.load(part_mean_ptr + base + offs, mask=mask, other=0.0)
    m2 = tl.load(part_m2_ptr + base + offs, mask=mask, other=0.0)
    cnt = tl.load(part_cnt_ptr + base + offs, mask=mask, other=0.0)

    tot_cnt = tl.sum(cnt, axis=0)
    tot_mean = tl.sum(m * cnt, axis=0) / tl.maximum(tot_cnt, 1.0)
    diff = tl.where(mask & (cnt > 0.0), m - tot_mean, 0.0)
    tot_m2 = tl.sum(m2 + cnt * diff * diff, axis=0)
    var = tot_m2 / tl.maximum(tot_cnt, 1.0)
    inv_std = tl.rsqrt(var + eps)
    tl.store(mean_out_ptr + pid_ng, tot_mean)
    tl.store(inv_std_out_ptr + pid_ng, inv_std)


@triton.jit
def _gn_apply_silu_kernel(
    x_ptr, w_ptr, b_ptr, mean_ptr, inv_std_ptr, out_ptr,
    C, G, C_per_g, S, T_eff, NUM_CHUNKS,
    stride_xb, stride_xc, stride_xt,
    stride_ob, stride_oc, stride_ot,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_nc = tl.program_id(0)
    pid_chunk = tl.program_id(1)
    n = pid_nc // C
    c = pid_nc % C
    g = c // C_per_g
    b = n // T_eff
    t = n % T_eff

    mean = tl.load(mean_ptr + n * G + g)
    inv_std = tl.load(inv_std_ptr + n * G + g)
    w = tl.load(w_ptr + c).to(tl.float32) if HAS_WEIGHT else 1.0
    bias = tl.load(b_ptr + c).to(tl.float32) if HAS_BIAS else 0.0
    a = inv_std * w
    d = bias - mean * a

    x_base = x_ptr + b * stride_xb + t * stride_xt + c * stride_xc
    out_base = out_ptr + b * stride_ob + t * stride_ot + c * stride_oc
    chunk_size = tl.cdiv(S, NUM_CHUNKS)
    s_start = pid_chunk * chunk_size
    s_end = tl.minimum(S, s_start + chunk_size)

    for s in range(s_start, s_end, BLOCK_S):
        offs_s = s + tl.arange(0, BLOCK_S)
        mask = offs_s < s_end
        xv = tl.load(x_base + offs_s, mask=mask, other=0.0).to(tl.float32)
        yv = xv * a + d
        if ACT_SILU:
            yv = yv * tl.sigmoid(yv)
        tl.store(out_base + offs_s, yv.to(out_ptr.dtype.element_ty), mask=mask)


def group_norm_silu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    num_groups: int,
    eps: float = 1e-6,
    act_silu: bool = True,
    per_frame: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    if not x.is_cuda:
        import torch.nn.functional as F
        if x.ndim == 5 and per_frame:
            b, c, t, h, w = x.shape
            x_2d = x.transpose(1, 2).reshape(b * t, c, h, w)
            y = F.group_norm(x_2d, num_groups, weight, bias, eps)
            y = y.reshape(b, t, c, h, w).transpose(1, 2)
        else:
            y = F.group_norm(x, num_groups, weight, bias, eps)
        if act_silu:
            return F.silu(y, inplace=inplace)
        return y

    dev = x.device
    if x.ndim == 5 and per_frame:
        B, C, T, H, W = x.shape
        if x.stride(4) != 1 or x.stride(3) != W:
            x = x.contiguous()
        T_eff = T
        N = B * T
        S = H * W
        out = x if inplace else torch.empty(x.shape, device=dev, dtype=x.dtype)
        stride_xb, stride_xc, stride_xt = x.stride(0), x.stride(1), x.stride(2)
        stride_ob, stride_oc, stride_ot = out.stride(0), out.stride(1), out.stride(2)
    else:
        B, C = x.shape[0], x.shape[1]
        T_eff = 1
        N = B
        S = x.numel() // (B * C)
        if not x.is_contiguous():
            x = x.contiguous()
        out = x if inplace else torch.empty_like(x)
        stride_xb, stride_xc, stride_xt = C * S, S, 0
        stride_ob, stride_oc, stride_ot = C * S, S, 0

    C_per_g = C // num_groups
    has_w = weight is not None
    has_b = bias is not None
    w_1d = weight.reshape(-1).to(dev, non_blocking=True).contiguous() if has_w else x
    b_1d = bias.reshape(-1).to(dev, non_blocking=True).contiguous() if has_b else x

    if C_per_g * S <= 8192:
        block_elems = max(128, triton.next_power_of_2(C_per_g * S))
        _gn_single_pass_kernel[(N * num_groups,)](
            x, w_1d, b_1d, out,
            num_groups, C_per_g, S, T_eff,
            stride_xb, stride_xc, stride_xt,
            stride_ob, stride_oc, stride_ot,
            float(eps),
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            ACT_SILU=act_silu,
            BLOCK_ELEMS=block_elems,
            num_warps=4,
        )
        return out

    num_chunks = min(64, triton.cdiv(S, 1024))
    ng_total = N * num_groups
    part_mean = torch.empty((ng_total, num_chunks), device=dev, dtype=torch.float32)
    part_m2 = torch.empty((ng_total, num_chunks), device=dev, dtype=torch.float32)
    part_cnt = torch.empty((ng_total, num_chunks), device=dev, dtype=torch.float32)
    _gn_stats_partial_kernel[(ng_total, num_chunks)](
        x, part_mean, part_m2, part_cnt,
        num_groups, C_per_g, S, T_eff, num_chunks,
        stride_xb, stride_xc, stride_xt,
        BLOCK_S=1024,
        num_warps=4,
    )

    mean_out = torch.empty((ng_total,), device=dev, dtype=torch.float32)
    inv_std_out = torch.empty((ng_total,), device=dev, dtype=torch.float32)
    _gn_stats_reduce_kernel[(ng_total,)](
        part_mean, part_m2, part_cnt, mean_out, inv_std_out,
        num_chunks, float(eps),
        BLOCK_CHUNKS=64,
        num_warps=4,
    )

    apply_chunks = min(64, triton.cdiv(S, 4096))
    _gn_apply_silu_kernel[(N * C, apply_chunks)](
        x, w_1d, b_1d, mean_out, inv_std_out, out,
        C, num_groups, C_per_g, S, T_eff, apply_chunks,
        stride_xb, stride_xc, stride_xt,
        stride_ob, stride_oc, stride_ot,
        HAS_WEIGHT=has_w,
        HAS_BIAS=has_b,
        ACT_SILU=act_silu,
        BLOCK_S=1024,
        num_warps=4,
    )
    return out


@triton.jit
def _rms_norm_channel_silu_kernel(
    x_ptr, w_ptr, b_ptr, out_ptr,
    C, S, eps,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ACT_SILU: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    pid_s = tl.program_id(1)
    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    s_mask = offs_s < S
    base_b = b * C * S

    sum_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        mask = (offs_c[:, None] < C) & s_mask[None, :]
        x_tile = tl.load(x_ptr + base_b + offs_c[:, None] * S + offs_s[None, :], mask=mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x_tile * x_tile, axis=0)

    inv_rms = tl.rsqrt(sum_sq / C + eps)

    for c0 in range(0, C, BLOCK_C):
        offs_c = c0 + tl.arange(0, BLOCK_C)
        c_mask = offs_c < C
        mask = c_mask[:, None] & s_mask[None, :]
        x_tile = tl.load(x_ptr + base_b + offs_c[:, None] * S + offs_s[None, :], mask=mask, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            w_vec = tl.load(w_ptr + offs_c, mask=c_mask, other=1.0).to(tl.float32)
            y = x_tile * inv_rms[None, :] * w_vec[:, None]
        else:
            y = x_tile * inv_rms[None, :]
        if HAS_BIAS:
            b_vec = tl.load(b_ptr + offs_c, mask=c_mask, other=0.0).to(tl.float32)
            y = y + b_vec[:, None]
        if ACT_SILU:
            y = y * tl.sigmoid(y)
        tl.store(out_ptr + base_b + offs_c[:, None] * S + offs_s[None, :], y.to(out_ptr.dtype.element_ty), mask=mask)


def rms_norm_channel_silu(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-6,
    act_silu: bool = True,
) -> torch.Tensor:
    if not x.is_cuda:
        import torch.nn.functional as F
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.to(device=x.device, dtype=torch.float32).reshape(1, -1, *([1] * (x.ndim - 2)))
        if bias is not None:
            y = y + bias.to(device=x.device, dtype=torch.float32).reshape(1, -1, *([1] * (x.ndim - 2)))
        y = y.to(x.dtype)
        return F.silu(y) if act_silu else y

    dev = x.device
    B, C = x.shape[0], x.shape[1]
    S = x.numel() // (B * C)
    if not x.is_contiguous():
        x = x.contiguous()
    out = torch.empty_like(x)
    has_w = weight is not None
    has_b = bias is not None
    w_1d = weight.reshape(-1).to(dev, non_blocking=True).contiguous() if has_w else x
    b_1d = bias.reshape(-1).to(dev, non_blocking=True).contiguous() if has_b else x

    block_s = 64
    block_c = 16
    grid = (B, triton.cdiv(S, block_s))
    _rms_norm_channel_silu_kernel[grid](
        x, w_1d, b_1d, out,
        C, S, float(eps),
        HAS_WEIGHT=has_w,
        HAS_BIAS=has_b,
        ACT_SILU=act_silu,
        BLOCK_S=block_s,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# Block-level fused dispatch helpers for MOSS, Anima & VAEs
# ---------------------------------------------------------------------------

def clear_fused_caches(diffusion_model):
    """Clear per-pass step caches and horizontal QKV fusion buffers on a diffusion model."""
    from .w4a16_triton import (
        _ACT_OUTLIER_STATS,
        _PROFILE_ACT_OUTLIERS,
        clear_w8_scratch,
        print_act_outlier_summary,
    )

    clear_w8_scratch()
    if _PROFILE_ACT_OUTLIERS and _ACT_OUTLIER_STATS:
        print_act_outlier_summary()
    if diffusion_model is None:
        return
    for attr in ("_autoround_txt_cache", "_autoround_pos_kv_cache", "_autoround_ctx_cache"):
        val = getattr(diffusion_model, attr, None)
        if isinstance(val, list) or isinstance(val, dict):
            val.clear()
    diffusion_model._autoround_active_kv_ctx = None
    diffusion_model._autoround_active_kv_bucket = None
    for blk in getattr(diffusion_model, "blocks", ()) or ():
        sa = getattr(blk, "self_attn", None)
        if sa is not None and hasattr(sa, "_autoround_fused_qkv"):
            sa._autoround_fused_qkv = None
    for blk in getattr(diffusion_model, "layers", ()) or ():
        if hasattr(blk, "_autoround_fused_qkv"):
            blk._autoround_fused_qkv = None


def bump_fused_weight_epoch(diffusion_model):
    """Invalidate step caches after LoRA/weight patch changes."""
    if diffusion_model is None:
        return
    diffusion_model._autoround_weight_epoch = getattr(diffusion_model, "_autoround_weight_epoch", 0) + 1
    clear_fused_caches(diffusion_model)


def _tensor_version(t: torch.Tensor | None) -> int:
    if t is None:
        return -1
    if t.is_inference():
        return -2
    return int(t._version)


def _linear_weight_sig(lin) -> tuple:
    from ..patcher import AutoRoundLinear
    if isinstance(lin, AutoRoundLinear):
        ql = lin.qlinear
        w_t = getattr(ql, "weight", getattr(ql, "qweight", None))
        w_ptr = w_t.data_ptr() if w_t is not None else 0
        lora_ptr = lin._merged_lora[0].data_ptr() if lin._merged_lora is not None else 0
        dora_ptr = lin._dora_scale.data_ptr() if lin._dora_scale is not None else 0
        return (w_ptr, _tensor_version(w_t), lora_ptr, dora_ptr, len(lin.lokr_patches), len(lin.dense_patches))
    w = getattr(lin, "weight", None)
    return (w.data_ptr() if torch.is_tensor(w) else 0,)


def _fused_qkv_3way_prequant(cache_owner, q_ar, k_ar, v_ar, x_i8, x_sc, x_bf, out_dtype: torch.dtype):
    from ..patcher import AutoRoundLinear
    from . import w8a8_hip as _w8_hip
    from . import w4a16_triton as _w4_triton
    from .w8a8_hip import HipW8A8Linear, can_use_int8_lora_down, int8_lora_down
    from .w4a16_triton import TritonW4A16Linear, _w4a8_gemm_kernel, _bucket_m, _get_w8_scratch, _w4_to_w8_nk_kernel

    if not (isinstance(q_ar, AutoRoundLinear) and isinstance(k_ar, AutoRoundLinear) and isinstance(v_ar, AutoRoundLinear)):
        return None
    q_ql, k_ql, v_ql = q_ar.qlinear, k_ar.qlinear, v_ar.qlinear
    if type(q_ql) is not type(k_ql) or type(q_ql) is not type(v_ql):
        return None
    if not isinstance(q_ql, (HipW8A8Linear, TritonW4A16Linear)):
        return None
    K = q_ar.in_features
    N = q_ar.out_features
    if (
        k_ar.in_features != K or v_ar.in_features != K
        or k_ar.out_features != N or v_ar.out_features != N
        or q_ar.bias is not None or k_ar.bias is not None or v_ar.bias is not None
        or q_ar.lokr_patches or k_ar.lokr_patches or v_ar.lokr_patches
    ):
        return None

    dev = x_i8.device
    M = x_sc.shape[0]
    lora_sig = tuple(
        (m._merged_lora[0].data_ptr(), m._merged_lora[1].data_ptr()) if m._merged_lora is not None else None
        for m in (q_ar, k_ar, v_ar)
    )
    dora_sig = tuple(
        m._dora_scale.data_ptr() if m._dora_scale is not None else None
        for m in (q_ar, k_ar, v_ar)
    )

    if isinstance(q_ql, HipW8A8Linear):
        if q_ql.weight.device != dev or k_ql.weight.device != dev or v_ql.weight.device != dev:
            return None
        w_sig = (
            q_ql.weight.data_ptr(), _tensor_version(q_ql.weight),
            k_ql.weight.data_ptr(), _tensor_version(k_ql.weight),
            v_ql.weight.data_ptr(), _tensor_version(v_ql.weight),
            dev, lora_sig, dora_sig,
        )
        cache = getattr(cache_owner, "_autoround_fused_qkv", None)
        if cache is None or cache["sig"] != w_sig:
            w_qkv = torch.cat([q_ql.weight, k_ql.weight, v_ql.weight], dim=0)
            sc_qkv = torch.cat([q_ql.weight_scale, k_ql.weight_scale, v_ql.weight_scale], dim=0)
            # Rebind individual weight/scale buffers to views of w_qkv/sc_qkv for 0 extra VRAM
            for idx_b, ql in enumerate((q_ql, k_ql, v_ql)):
                ql._buffers["weight"] = w_qkv[idx_b * N : (idx_b + 1) * N]
                ql._buffers["weight_scale"] = sc_qkv[idx_b * N : (idx_b + 1) * N]
            w_sig = (
                q_ql.weight.data_ptr(), _tensor_version(q_ql.weight),
                k_ql.weight.data_ptr(), _tensor_version(k_ql.weight),
                v_ql.weight.data_ptr(), _tensor_version(v_ql.weight),
                dev, lora_sig, dora_sig,
            )
            down_cat = None
            up_slices = None
            if any(m._merged_lora is not None for m in (q_ar, k_ar, v_ar)):
                downs = []
                up_slices = []
                off = 0
                for m in (q_ar, k_ar, v_ar):
                    if m._merged_lora is not None:
                        d_t, u_t = m._merged_lora
                        if d_t.device != dev:
                            d_t = d_t.to(dev)
                            u_t = u_t.to(dev)
                        r = d_t.shape[1]
                        downs.append(d_t)
                        up_slices.append((off, off + r, u_t))
                        off += r
                    else:
                        up_slices.append(None)
                down_cat = torch.cat(downs, dim=1).contiguous()
            dora_cat = None
            if any(m._dora_scale is not None for m in (q_ar, k_ar, v_ar)):
                dora_cat = torch.cat([
                    (m._dora_scale.to(device=dev, dtype=out_dtype).reshape(-1)
                     if m._dora_scale is not None
                     else torch.ones((N,), device=dev, dtype=out_dtype))
                    for m in (q_ar, k_ar, v_ar)
                ], dim=0)
            cache = {
                "sig": w_sig, "kind": "w8", "w_qkv": w_qkv, "sc_qkv": sc_qkv,
                "down_cat": down_cat, "up_slices": up_slices, "dora_cat": dora_cat,
            }
            cache_owner._autoround_fused_qkv = cache

        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
        dora_ep = cache["dora_cat"] if (cache["down_cat"] is None and cache["dora_cat"] is not None) else None
        out_2d = q_ql._forward_cuda_int8(
            x_i8, x_sc, cache["w_qkv"], cache["sc_qkv"], None, M, 3 * N, K, M_pad, out_dtype,
            dora_scale=dora_ep,
        )
        if out_2d is None:
            return None
        dora_applied_in_epilogue = dora_ep is not None
    else:
        if q_ql.group_size != k_ql.group_size or q_ql.group_size != v_ql.group_size:
            return None
        if q_ql.qweight.device != dev or k_ql.qweight.device != dev or v_ql.qweight.device != dev:
            return None
        if any(ql._is_excluded_from_w4_to_w8() for ql in (q_ql, k_ql, v_ql)):
            return None
        w_sig = (
            q_ql.qweight.data_ptr(), _tensor_version(q_ql.qweight),
            k_ql.qweight.data_ptr(), _tensor_version(k_ql.qweight),
            v_ql.qweight.data_ptr(), _tensor_version(v_ql.qweight),
            dev, lora_sig, dora_sig,
        )
        cache = getattr(cache_owner, "_autoround_fused_qkv", None)
        if cache is None or cache["sig"] != w_sig:
            qw_qkv = torch.cat([q_ql.qweight, k_ql.qweight, v_ql.qweight], dim=1).contiguous()
            qz_qkv = torch.cat([q_ql.qzeros, k_ql.qzeros, v_ql.qzeros], dim=1).contiguous()
            sc_qkv = torch.cat([q_ql.scales, k_ql.scales, v_ql.scales], dim=1).contiguous()
            sym_zp = q_ql._is_sym_zp(q_ql.qzeros) and k_ql._is_sym_zp(k_ql.qzeros) and v_ql._is_sym_zp(v_ql.qzeros)
            scales_safe = (
                q_ql.group_size >= 32
                and q_ql.group_size % 32 == 0
                and K % q_ql.group_size == 0
                and all(ql._is_w4_to_w8_safe(ql.scales) for ql in (q_ql, k_ql, v_ql))
            )
            down_cat = None
            up_slices = None
            if any(m._merged_lora is not None for m in (q_ar, k_ar, v_ar)):
                downs = []
                up_slices = []
                off = 0
                for m in (q_ar, k_ar, v_ar):
                    if m._merged_lora is not None:
                        d_t, u_t = m._merged_lora
                        if d_t.device != dev:
                            d_t = d_t.to(dev)
                            u_t = u_t.to(dev)
                        r = d_t.shape[1]
                        downs.append(d_t)
                        up_slices.append((off, off + r, u_t))
                        off += r
                    else:
                        up_slices.append(None)
                down_cat = torch.cat(downs, dim=1).contiguous()
            dora_cat = None
            if any(m._dora_scale is not None for m in (q_ar, k_ar, v_ar)):
                dora_cat = torch.cat([
                    (m._dora_scale.to(device=dev, dtype=out_dtype).reshape(-1)
                     if m._dora_scale is not None
                     else torch.ones((N,), device=dev, dtype=out_dtype))
                    for m in (q_ar, k_ar, v_ar)
                ], dim=0)
            cache = {
                "sig": w_sig, "kind": "w4", "qw": qw_qkv, "qz": qz_qkv, "sc": sc_qkv, "sym_zp": sym_zp,
                "scales_safe": scales_safe,
                "down_cat": down_cat, "up_slices": up_slices, "dora_cat": dora_cat,
            }
            cache_owner._autoround_fused_qkv = cache

        dora_ep = cache["dora_cat"] if (cache["down_cat"] is None and cache["dora_cat"] is not None) else None
        out_2d = None
        if (
            _w4_triton._ENABLE_W4_TO_W8
            and _w4_triton._USE_TRITON_W8A8
            and M >= 512
            and cache["scales_safe"]
            and not any(ql.disable_w4_to_w8 for ql in (q_ql, k_ql, v_ql))
        ):
            w8, wsc = _get_w8_scratch(dev, 3 * N, K)
            _w4_to_w8_nk_kernel[(triton.cdiv(3 * N, 64),)](
                cache["qw"], cache["qz"], cache["sc"], w8, wsc,
                K, 3 * N, K // q_ql.group_size,
                cache["qw"].stride(0), cache["qw"].stride(1),
                cache["qz"].stride(0), cache["qz"].stride(1),
                cache["sc"].stride(0), cache["sc"].stride(1),
                w8.stride(0), w8.stride(1),
                GROUP_SIZE=q_ql.group_size,
                SYM_ZP=cache["sym_zp"],
                BLOCK_N=64,
                num_warps=4,
            )
            out_2d = HipW8A8Linear._forward_cuda_int8(
                x_i8, x_sc, w8, wsc, None, M, 3 * N, K, M, out_dtype,
                dora_scale=dora_ep,
            )
        if out_2d is None:
            out_2d = torch.empty((M, 3 * N), device=dev, dtype=out_dtype)
            dora_arg = dora_ep.contiguous() if dora_ep is not None else out_2d
            grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(3 * N, META["BLOCK_N"]),)
            _w4a8_gemm_kernel[grid](
                x_i8, x_sc, cache["qw"], cache["qz"], cache["sc"],
                out_2d, out_2d,
                out_2d, out_2d, dora_arg,
                out_2d, out_2d,
                M, 3 * N, K, 0, _bucket_m(M),
                1,
                x_i8.stride(0), x_i8.stride(1),
                cache["qw"].stride(0), cache["qw"].stride(1),
                cache["qz"].stride(0), cache["qz"].stride(1),
                cache["sc"].stride(0), cache["sc"].stride(1),
                out_2d.stride(0), out_2d.stride(1),
                0, 0, 0, 0,
                0, 0, 0, 0,
                GROUP_SIZE=q_ql.group_size,
                HAS_BIAS=False,
                SYM_ZP=cache["sym_zp"],
                HAS_LORA=False,
                HAS_DORA=(dora_ep is not None),
                HAS_RESIDUAL=False,
                EVEN_K=(K % q_ql.group_size == 0),
                EVEN_N=((3 * N) % 128 == 0),
                BLOCK_R=16,
            )
        dora_applied_in_epilogue = dora_ep is not None

    if cache["down_cat"] is not None and M > 0:
        R_tot = cache["down_cat"].shape[1]
        if x_i8.is_cuda and ((x_bf is None and _w8_hip._INT8_LORA_DOWN) or (can_use_int8_lora_down(M, R_tot, True) and M >= 2048 and R_tot <= 32)):
            h_all = int8_lora_down(x_i8, x_sc, cache["down_cat"])
        elif x_bf is not None:
            x_b = x_bf if x_bf.dtype == torch.bfloat16 else x_bf.to(torch.bfloat16)
            h_all = x_b @ cache["down_cat"]
        else:
            x_b = x_i8[:M].to(torch.bfloat16) * x_sc.to(torch.bfloat16).view(-1, 1)
            h_all = x_b @ cache["down_cat"]
        for i, sl in enumerate(cache["up_slices"]):
            if sl is None:
                continue
            r0, r1, u_t = sl
            out_slice = out_2d[:, i * N : (i + 1) * N]
            h_i = h_all[:, r0:r1]
            if out_dtype == torch.bfloat16 and u_t.dtype == torch.bfloat16:
                out_slice.addmm_(h_i, u_t)
            else:
                out_slice.add_((h_i @ u_t).to(out_dtype))

    if cache["dora_cat"] is not None and not dora_applied_in_epilogue:
        d_sc = cache["dora_cat"]
        if d_sc.dtype != out_dtype:
            d_sc = d_sc.to(out_dtype)
        out_2d.mul_(d_sc)

    return out_2d


def _self_attn_fused_qkv_prequant(amod, x_i8, x_sc, x_bf, orig_shape, out_dtype: torch.dtype):
    out_2d = _fused_qkv_3way_prequant(amod, amod.q_proj, amod.k_proj, amod.v_proj, x_i8, x_sc, x_bf, out_dtype)
    if out_2d is None:
        return None
    return out_2d.reshape(*orig_shape, 3, amod.n_heads, amod.head_dim)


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
    if blk.fused_qkv:
        need_bf16 = qkv_lin.needs_prequant_bf16(M, True)
    else:
        from .w8a8_hip import can_use_int8_lora_down
        from . import w4a16_triton as _w4_triton
        r_tot = sum(m._merged_lora[0].shape[1] for m in mods if m._merged_lora is not None)
        need_bf16 = (
            (_w4_triton._PROFILE_ACT_OUTLIERS and any(hasattr(m.qlinear, "qweight") for m in mods))
            or any(bool(m.lokr_patches) for m in mods)
            or (r_tot > 0 and not can_use_int8_lora_down(M, r_tot, True))
        )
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
    out_qkv = _fused_qkv_3way_prequant(blk, q_lin, k_lin, v_lin, x_int8, x_sc, x_bf16, x.dtype)
    if out_qkv is not None:
        return out_qkv.reshape(*orig_shape, 3 * q_lin.out_features).chunk(3, dim=-1)
    q = q_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    k = k_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    v = v_lin.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
    return q, k, v


def moss_fused_attention(blk, q, k, v, pe, transformer_options, ref_kv=None, kv_out=None, mask=None):
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
    from comfy.ldm.moss_image.model import attention as moss_attention
    import comfy.model_management
    import comfy.ops

    if (
        ref_kv is None
        and kv_out is None
        and _AUTOROUND_FUSED_OPS
        and q.is_cuda
        and not comfy.model_management.in_training
        and blk.q_norm.eps == blk.k_norm.eps
    ):
        B, S, _ = q.shape
        H = blk.num_heads
        q_v = q.view(B, S, H, -1)
        k_v = k.view(B, S, H, -1)
        v_v = v.view(B, S, H, -1)
        q_scale, _, q_stream = comfy.ops.cast_bias_weight(blk.q_norm, q_v, offloadable=True)
        k_scale, _, k_stream = comfy.ops.cast_bias_weight(blk.k_norm, k_v, offloadable=True)
        try:
            q_bhsd, k_bhsd, v_bhsd = rms_norm_rope_split_half(
                q_v, k_v, pe, q_scale, k_scale,
                eps=blk.q_norm.eps, output_bhsd=True, v=v_v,
            )
        finally:
            comfy.ops.uncast_bias_weight(blk.q_norm, q_scale, None, q_stream)
            comfy.ops.uncast_bias_weight(blk.k_norm, k_scale, None, k_stream)
        return optimized_attention(
            AttentionTensorContainer(q_bhsd),
            AttentionTensorContainer(k_bhsd),
            AttentionTensorContainer(v_bhsd),
            H,
            mask=mask,
            skip_reshape=True,
            transformer_options=transformer_options,
            preferred_attention=blk.comfy_attention,
        )
    return moss_attention(
        q, k, v, blk.q_norm, blk.k_norm, pe, blk.num_heads, blk.comfy_attention,
        transformer_options, ref_kv, kv_out, mask,
    )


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
            return_bf16=up_lin.needs_prequant_bf16(M, True),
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
                out = moss_fused_attention(
                    blk, q, k, v, pe, transformer_options,
                    ref_kv=ref_kv, kv_out=kv_out, mask=mask,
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
                return comfy.ops.linear_input_act(
                    blk.proj["ffn_down"], y, "situ",
                    residual=x, residual_scale=mod[5], _residual_inplace=True,
                )

            _fused_forward._autoround_fused_patched = True
            return _fused_forward

        block.forward = _make_moss_fused(block, orig_forward)


def _patch_anima_blocks(dm):
    from einops import rearrange
    import comfy.model_management
    import comfy.ops
    import comfy.quant_ops
    from ..patcher import AutoRoundLinear

    if not hasattr(dm, "_autoround_weight_epoch"):
        dm._autoround_weight_epoch = 0

    # 1. Per-step cross-attention context quant cache + positive (K_pos, V_pos) step cache
    if not getattr(dm._forward, "_autoround_fused_patched", False):
        orig_dm_forward = dm._forward

        def _fused_dm_forward(*args, **kwargs):
            dm._autoround_ctx_cache = {}
            context = args[2] if len(args) > 2 else kwargs.get("context")
            prev_kv_ctx = getattr(dm, "_autoround_active_kv_ctx", None)
            prev_kv_bucket = getattr(dm, "_autoround_active_kv_bucket", None)
            kv_bucket = None
            if (
                _AUTOROUND_FUSED_OPS
                and not comfy.model_management.in_training
                and torch.is_tensor(context)
                and context.is_cuda
            ):
                kv_cache = getattr(dm, "_autoround_pos_kv_cache", None)
                if kv_cache is None:
                    kv_cache = []
                    dm._autoround_pos_kv_cache = kv_cache
                epoch = getattr(dm, "_autoround_weight_epoch", 0)
                matched = None
                for i, entry in enumerate(kv_cache):
                    if entry["epoch"] != epoch:
                        continue
                    if context is entry["ctx_ref"] and _tensor_version(context) == entry["ctx_ver"]:
                        matched = i
                        break
                    ref_copy = entry["ctx_copy"]
                    if (
                        context.shape == ref_copy.shape
                        and context.dtype == ref_copy.dtype
                        and context.device == ref_copy.device
                        and torch.equal(context, ref_copy)
                    ):
                        entry["ctx_ref"] = context
                        entry["ctx_ver"] = _tensor_version(context)
                        matched = i
                        break
                if matched is not None:
                    entry = kv_cache.pop(matched)
                    kv_cache.append(entry)
                else:
                    entry = {
                        "epoch": epoch,
                        "ctx_ref": context,
                        "ctx_ver": _tensor_version(context),
                        "ctx_copy": context.detach().clone(),
                        "blocks": {},
                    }
                    kv_cache.append(entry)
                    if len(kv_cache) > 2:
                        kv_cache.pop(0)
                kv_bucket = entry["blocks"]

            dm._autoround_active_kv_ctx = context
            dm._autoround_active_kv_bucket = kv_bucket
            try:
                return orig_dm_forward(*args, **kwargs)
            finally:
                dm._autoround_ctx_cache = None
                dm._autoround_active_kv_ctx = prev_kv_ctx
                dm._autoround_active_kv_bucket = prev_kv_bucket

        _fused_dm_forward._autoround_fused_patched = True
        dm._forward = _fused_dm_forward

    # 1b. preprocess_text_embeds step cache (Anima LLMAdapter)
    if hasattr(dm, "preprocess_text_embeds") and not getattr(
        dm.preprocess_text_embeds, "_autoround_fused_patched", False
    ):
        orig_prep = dm.preprocess_text_embeds

        def _fused_preprocess_text_embeds(text_embeds, text_ids, t5xxl_weights=None):
            if (
                not _AUTOROUND_FUSED_OPS
                or comfy.model_management.in_training
                or text_ids is None
                or not torch.is_tensor(text_embeds)
                or not text_embeds.is_cuda
            ):
                return orig_prep(text_embeds, text_ids, t5xxl_weights=t5xxl_weights)

            txt_cache = getattr(dm, "_autoround_txt_cache", None)
            if txt_cache is None:
                txt_cache = []
                dm._autoround_txt_cache = txt_cache
            epoch = getattr(dm, "_autoround_weight_epoch", 0)
            matched = None
            for i, entry in enumerate(txt_cache):
                if entry["epoch"] != epoch:
                    continue
                if (
                    text_embeds is entry["emb_ref"]
                    and _tensor_version(text_embeds) == entry["emb_ver"]
                    and text_ids is entry["ids_ref"]
                    and _tensor_version(text_ids) == entry["ids_ver"]
                    and (
                        (t5xxl_weights is None and entry["w_ref"] is None)
                        or (
                            t5xxl_weights is entry["w_ref"]
                            and _tensor_version(t5xxl_weights) == entry["w_ver"]
                        )
                    )
                ):
                    matched = i
                    break
                emb_c = entry["emb_copy"]
                ids_c = entry["ids_copy"]
                w_c = entry["w_copy"]
                if (
                    text_embeds.shape == emb_c.shape
                    and text_embeds.dtype == emb_c.dtype
                    and text_embeds.device == emb_c.device
                    and text_ids.shape == ids_c.shape
                    and text_ids.dtype == ids_c.dtype
                    and text_ids.device == ids_c.device
                    and (
                        (t5xxl_weights is None and w_c is None)
                        or (
                            t5xxl_weights is not None
                            and w_c is not None
                            and t5xxl_weights.shape == w_c.shape
                            and t5xxl_weights.dtype == w_c.dtype
                            and t5xxl_weights.device == w_c.device
                            and torch.equal(t5xxl_weights, w_c)
                        )
                    )
                    and torch.equal(text_embeds, emb_c)
                    and torch.equal(text_ids, ids_c)
                ):
                    entry["emb_ref"] = text_embeds
                    entry["emb_ver"] = _tensor_version(text_embeds)
                    entry["ids_ref"] = text_ids
                    entry["ids_ver"] = _tensor_version(text_ids)
                    entry["w_ref"] = t5xxl_weights
                    entry["w_ver"] = _tensor_version(t5xxl_weights)
                    matched = i
                    break

            if matched is not None:
                entry = txt_cache.pop(matched)
                txt_cache.append(entry)
                return entry["out"]

            out = orig_prep(text_embeds, text_ids, t5xxl_weights=t5xxl_weights)
            txt_cache.append({
                "epoch": epoch,
                "emb_ref": text_embeds,
                "emb_ver": _tensor_version(text_embeds),
                "emb_copy": text_embeds.detach().clone(),
                "ids_ref": text_ids,
                "ids_ver": _tensor_version(text_ids),
                "ids_copy": text_ids.detach().clone(),
                "w_ref": t5xxl_weights,
                "w_ver": _tensor_version(t5xxl_weights),
                "w_copy": t5xxl_weights.detach().clone() if t5xxl_weights is not None else None,
                "out": out,
            })
            if len(txt_cache) > 4:
                txt_cache.pop(0)
            return out

        _fused_preprocess_text_embeds._autoround_fused_patched = True
        dm.preprocess_text_embeds = _fused_preprocess_text_embeds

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

    for b_idx, block in enumerate(dm.blocks):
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
                            h_2d, return_bf16=l2.needs_prequant_bf16(M, True), M_pad=l2.get_m_pad(M)
                        )
                        return l2.forward_prequant(x_i8, x_sc, x_bf, h.shape[:-1], h.dtype)
                    return l2(m_mod.activation(h))

                _fused_mlp._autoround_fused_patched = True
                return _fused_mlp

            mlp.forward = _make_mlp_fused(mlp, orig_mlp_fwd)

        # 3. Attention.compute_qkv: fused QKV + fused RMS+RoPE for self_attn; cached (K_pos, V_pos) for cross_attn
        for attn_mod in (block.self_attn, block.cross_attn):
            if getattr(attn_mod.compute_qkv, "_autoround_fused_patched", False):
                continue
            orig_qkv = attn_mod.compute_qkv

            def _make_qkv_fused(amod, block_idx, orig_fn):
                def _fused_compute_qkv(x, context=None, rope_emb=None, transformer_options={}):
                    prequant_q = getattr(amod, "_autoround_prequant_q", None)
                    patches = (transformer_options or {}).get("patches", {})
                    patch_name = "attn1_patch" if amod.is_selfattn else "attn2_patch"
                    if (
                        not _AUTOROUND_FUSED_OPS
                        or comfy.model_management.in_training
                        or not x.is_cuda
                        or patch_name in patches
                        or (amod.is_selfattn and prequant_q is None)
                    ):
                        return orig_fn(x, context=context, rope_emb=rope_emb, transformer_options=transformer_options)

                    if prequant_q is not None:
                        x_i8, x_sc, x_bf, orig_shape, out_dtype = prequant_q
                        if amod.is_selfattn and context is None:
                            qkv_fused = _self_attn_fused_qkv_prequant(amod, x_i8, x_sc, x_bf, orig_shape, out_dtype)
                            if qkv_fused is not None:
                                q, k, v = qkv_fused[:, :, 0], qkv_fused[:, :, 1], qkv_fused[:, :, 2]
                            else:
                                q = rearrange(amod.q_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype), "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                                k = rearrange(amod.k_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype), "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                                v = rearrange(amod.v_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype), "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                            if rope_emb is not None:
                                q_scale, _, q_offload_stream = comfy.ops.cast_bias_weight(amod.q_norm, q, offloadable=True)
                                k_scale, _, k_offload_stream = comfy.ops.cast_bias_weight(amod.k_norm, k, offloadable=True)
                                try:
                                    if isinstance(amod.v_norm, torch.nn.Identity):
                                        q_bhsd, k_bhsd, v_bhsd = rms_norm_rope_split_half(
                                            q, k, rope_emb, q_scale, k_scale, eps=amod.q_norm.eps, output_bhsd=True, v=v
                                        )
                                        return q_bhsd.transpose(1, 2), k_bhsd.transpose(1, 2), v_bhsd.transpose(1, 2)
                                    q_bhsd, k_bhsd = rms_norm_rope_split_half(
                                        q, k, rope_emb, q_scale, k_scale, eps=amod.q_norm.eps, output_bhsd=True
                                    )
                                    return q_bhsd.transpose(1, 2), k_bhsd.transpose(1, 2), amod.v_norm(v)
                                finally:
                                    comfy.ops.uncast_bias_weight(amod.q_norm, q_scale, None, q_offload_stream)
                                    comfy.ops.uncast_bias_weight(amod.k_norm, k_scale, None, k_offload_stream)
                            return amod.q_norm(q), amod.k_norm(k), amod.v_norm(v)

                        q = amod.q_proj.forward_prequant(x_i8, x_sc, x_bf, orig_shape, out_dtype)
                    else:
                        out_dtype = x.dtype
                        q = amod.q_proj(x)

                    q = rearrange(q, "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                    q = amod.q_norm(q)

                    ctx = x if context is None else context
                    kv_bucket = getattr(dm, "_autoround_active_kv_bucket", None)
                    kv_ctx = getattr(dm, "_autoround_active_kv_ctx", None)
                    use_kv_cache = (
                        not amod.is_selfattn
                        and kv_bucket is not None
                        and context is not None
                        and context is kv_ctx
                    )
                    if use_kv_cache:
                        wsig = (
                            id(amod.k_proj),
                            id(amod.v_proj),
                            id(amod.k_norm),
                            _linear_weight_sig(amod.k_proj),
                            _linear_weight_sig(amod.v_proj),
                        )
                        cached_kv = kv_bucket.get(block_idx)
                        if (
                            cached_kv is not None
                            and cached_kv[2] == wsig
                            and cached_kv[0].device == q.device
                            and cached_kv[0].dtype == q.dtype
                        ):
                            return q, cached_kv[0].transpose(1, 2), cached_kv[1].transpose(1, 2)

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

                    k = rearrange(k, "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                    v = rearrange(v, "b ... (h d) -> b ... h d", h=amod.n_heads, d=amod.head_dim)
                    v = amod.v_norm(v)
                    k = amod.k_norm(k)
                    if use_kv_cache:
                        k_bhsd = k.transpose(1, 2).contiguous()
                        v_bhsd = v.transpose(1, 2).contiguous()
                        kv_bucket[block_idx] = (k_bhsd, v_bhsd, wsig)
                        return q, k_bhsd.transpose(1, 2), v_bhsd.transpose(1, 2)
                    return q, k, v

                _fused_compute_qkv._autoround_fused_patched = True
                return _fused_compute_qkv

            attn_mod.compute_qkv = _make_qkv_fused(attn_mod, b_idx, orig_qkv)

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
                    from .w8a8_hip import can_use_int8_lora_down
                    from . import w4a16_triton as _w4_triton
                    r_sa_tot = sum(m._merged_lora[0].shape[1] for m in sa_mods if m._merged_lora is not None)
                    need_sa_bf16 = (
                        (_w4_triton._PROFILE_ACT_OUTLIERS and any(hasattr(m.qlinear, "qweight") for m in sa_mods))
                        or any(bool(m.lokr_patches) for m in sa_mods)
                        or (r_sa_tot > 0 and not can_use_int8_lora_down(M, r_sa_tot, True))
                    )
                    sa_i8, sa_sc, sa_bf = ln_adaln_quant_int8(
                        x_B_T_H_W_D, sc_sa, sh_sa,
                        eps=blk.layer_norm_self_attn.eps,
                        return_bf16=need_sa_bf16,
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
                        return_bf16=ca_q.needs_prequant_bf16(M, True),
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
                        return_bf16=mlp_l1.needs_prequant_bf16(M, True),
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
                            h1_2d, return_bf16=mlp_l2.needs_prequant_bf16(M, True), M_pad=mlp_l2.get_m_pad(M)
                        )
                        return mlp_l2.forward_prequant(
                            g_i8, g_sc, g_bf, (B, T, H, W), residual_dtype,
                            residual=x_B_T_H_W_D,
                            residual_scale=gt_ml.to(residual_dtype),
                            residual_inplace=True,
                        )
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


def install_seedvr2_dit_hooks() -> bool:
    """Install fused Triton DiT block hooks on comfy.ldm.seedvr.model (stock & AutoRound)."""
    if not _AUTOROUND_FUSED_OPS:
        return False
    try:
        from comfy.ldm.seedvr import model as seedvr_model
        from comfy.ldm.seedvr.attention import optimized_var_attention
        from comfy.ldm.modules.attention import AttentionTensorContainer
        import comfy.model_management
        import comfy.ops
    except ImportError:
        return False

    if getattr(seedvr_model, "_autoround_dit_hooked", False):
        return True

    MLP = seedvr_model.MLP
    SwiGLUMLP = seedvr_model.SwiGLUMLP
    NaSwinAttention = seedvr_model.NaSwinAttention
    NaMMSRTransformerBlock = seedvr_model.NaMMSRTransformerBlock
    Cache = seedvr_model.Cache
    MMArg = seedvr_model.MMArg
    window_idx = seedvr_model.window_idx
    repeat_concat_idx = seedvr_model.repeat_concat_idx

    # 1. 7B MLP: proj_in -> linear_input_act(proj_out, x, "gelu_tanh")
    if not getattr(MLP.forward, "_autoround_fused_patched", False):
        orig_mlp_fwd = MLP.forward

        def _fused_seedvr2_mlp(self, x: torch.Tensor) -> torch.Tensor:
            if (
                _AUTOROUND_FUSED_OPS
                and x.is_cuda
                and not comfy.model_management.in_training
                and not x.requires_grad
                and isinstance(self.act, torch.nn.GELU)
                and self.act.approximate == "tanh"
            ):
                x = self.proj_in(x)
                return comfy.ops.linear_input_act(self.proj_out, x, "gelu_tanh")
            return orig_mlp_fwd(self, x)

        _fused_seedvr2_mlp._autoround_fused_patched = True
        MLP.forward = _fused_seedvr2_mlp

    # 2. 3B SwiGLUMLP: shared prequant for AutoRoundLinear or fused swiglu_bf16 / swiglu_quant_int8
    if not getattr(SwiGLUMLP.forward, "_autoround_fused_patched", False):
        orig_swiglu_fwd = SwiGLUMLP.forward

        def _fused_seedvr2_swiglu(self, x: torch.Tensor) -> torch.Tensor:
            if not _AUTOROUND_FUSED_OPS or not x.is_cuda or comfy.model_management.in_training or x.requires_grad:
                return orig_swiglu_fwd(self, x)

            from ..patcher import AutoRoundLinear
            from .w8a8_hip import quantize_row_int8

            orig_shape = x.shape[:-1]
            M = x.numel() // x.shape[-1] if x.numel() > 0 else 0
            if M == 0:
                return orig_swiglu_fwd(self, x)

            pg, pi, po = self.proj_in_gate, self.proj_in, self.proj_out
            if (
                isinstance(pg, AutoRoundLinear)
                and isinstance(pi, AutoRoundLinear)
                and pg.can_use_prequant(M, True)
                and pi.can_use_prequant(M, True)
            ):
                x_2d = x.reshape(M, x.shape[-1])
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                m_pad = _max_m_pad((pg, pi), M)
                x_i8, x_sc = quantize_row_int8(x_2d, M_pad=m_pad)
                x_bf = x_2d if (pg.needs_prequant_bf16(M, True) or pi.needs_prequant_bf16(M, True)) else None
                gate = pg.forward_prequant(x_i8, x_sc, x_bf, orig_shape, x.dtype)
                up = pi.forward_prequant(x_i8, x_sc, x_bf, orig_shape, x.dtype)
            else:
                gate = pg(x)
                up = pi(x)

            if isinstance(po, AutoRoundLinear) and po.can_use_prequant(M, True):
                g2 = gate.reshape(M, -1)
                u2 = up.reshape(M, -1)
                if not g2.is_contiguous():
                    g2 = g2.contiguous()
                if not u2.is_contiguous():
                    u2 = u2.contiguous()
                g_i8, g_sc, g_bf = swiglu_quant_int8(
                    g2, u2, return_bf16=po.needs_prequant_bf16(M, True), M_pad=po.get_m_pad(M)
                )
                return po.forward_prequant(g_i8, g_sc, g_bf, orig_shape, x.dtype)
            return po(swiglu_bf16(gate, up, inplace=True))

        _fused_seedvr2_swiglu._autoround_fused_patched = True
        SwiGLUMLP.forward = _fused_seedvr2_swiglu

    # 3. NaSwinAttention: fuse norm_q + norm_k + partial interleaved RoPE
    if not getattr(NaSwinAttention.forward, "_autoround_fused_patched", False):
        orig_swin_fwd = NaSwinAttention.forward

        def _fused_seedvr2_swin_attn(self, vid, txt, vid_shape, txt_shape, cache):
            if not _AUTOROUND_FUSED_OPS or not vid.is_cuda or comfy.model_management.in_training or vid.requires_grad:
                return orig_swin_fwd(self, vid, txt, vid_shape, txt_shape, cache)

            nq_vid = self.norm_q.all if self.norm_q.shared_weights else self.norm_q.vid
            nk_vid = self.norm_k.all if self.norm_k.shared_weights else self.norm_k.vid
            nq_txt = self.norm_q.all if self.norm_q.shared_weights else self.norm_q.txt
            nk_txt = self.norm_k.all if self.norm_k.shared_weights else self.norm_k.txt
            if not (hasattr(nq_vid, "weight") and hasattr(nk_vid, "weight") and nq_vid.eps == nk_vid.eps):
                return orig_swin_fwd(self, vid, txt, vid_shape, txt_shape, cache)
            if nq_txt is not None and (not hasattr(nq_txt, "weight") or not hasattr(nk_txt, "weight") or nq_txt.eps != nk_txt.eps):
                return orig_swin_fwd(self, vid, txt, vid_shape, txt_shape, cache)

            vid_qkv, txt_qkv = self.proj_qkv(vid, txt)
            cache_win = cache.namespace(f"{self.window_method}_{self.window}_sd3")

            def make_window(x: torch.Tensor):
                t, h, w, _ = x.shape
                window_slices = self.window_op((t, h, w), self.window)
                return [x[st, sh, sw] for (st, sh, sw) in window_slices]

            window_partition, window_reverse, window_shape, window_count = cache_win(
                "win_transform",
                lambda: window_idx(vid_shape, make_window),
            )
            vid_qkv_win = window_partition(vid_qkv)
            del vid_qkv

            vid_qkv_win = vid_qkv_win.reshape(vid_qkv_win.shape[0], 3, self.heads, self.head_dim)
            txt_qkv = txt_qkv.reshape(txt_qkv.shape[0], 3, self.heads, self.head_dim)

            vid_q, vid_k, vid_v = vid_qkv_win.unbind(1)
            txt_q, txt_k, txt_v = txt_qkv.unbind(1)
            del txt_qkv, vid_qkv_win

            txt_len = cache("txt_len", lambda: txt_shape.prod(-1))
            vid_len_win = cache_win("vid_len", lambda: window_shape.prod(-1))
            txt_len = txt_len.to(window_count.device)

            vid_freqs = txt_freqs = None
            if self.rope:
                if self.version_7b or not self.rope.mm:
                    vid_freqs = cache_win("rope_freqs_3d", lambda: self.rope.get_freqs(window_shape))
                else:
                    txt_shape_win = cache_win(
                        "txt_shape_win",
                        lambda: torch.repeat_interleave(txt_shape, window_count.to(txt_shape.device), dim=0),
                    )
                    vid_freqs, txt_freqs = cache_win(
                        "mmrope_freqs_3d",
                        lambda: self.rope.get_freqs(window_shape, txt_shape, txt_shape_win),
                    )

            qw_v, _, qvs = comfy.ops.cast_bias_weight(nq_vid, vid_q, offloadable=True)
            kw_v, _, kvs = comfy.ops.cast_bias_weight(nk_vid, vid_k, offloadable=True)
            try:
                vid_q, vid_k = rms_norm_rope_interleaved_partial(
                    vid_q, vid_k, vid_freqs, qw_v, kw_v, eps=nq_vid.eps, inplace=True,
                )
            finally:
                comfy.ops.uncast_bias_weight(nq_vid, qw_v, None, qvs)
                comfy.ops.uncast_bias_weight(nk_vid, kw_v, None, kvs)

            if nq_txt is not None:
                qw_t, _, qts = comfy.ops.cast_bias_weight(nq_txt, txt_q, offloadable=True)
                kw_t, _, kts = comfy.ops.cast_bias_weight(nk_txt, txt_k, offloadable=True)
                try:
                    txt_q, txt_k = rms_norm_rope_interleaved_partial(
                        txt_q, txt_k, txt_freqs, qw_t, kw_t, eps=nq_txt.eps, inplace=True,
                    )
                finally:
                    comfy.ops.uncast_bias_weight(nq_txt, qw_t, None, qts)
                    comfy.ops.uncast_bias_weight(nk_txt, kw_t, None, kts)

            concat_win, unconcat_win, cu_seqlens_win = cache_win(
                "mm_pnp", lambda: repeat_concat_idx(vid_len_win, txt_len, window_count)
            )
            q = AttentionTensorContainer(concat_win(vid_q, txt_q))
            del vid_q, txt_q
            k = AttentionTensorContainer(concat_win(vid_k, txt_k))
            del vid_k, txt_k
            v = AttentionTensorContainer(concat_win(vid_v, txt_v))
            del vid_v, txt_v
            out = optimized_var_attention(
                q=q, k=k, v=v, preferred_attention=self.comfy_attention,
                heads=self.heads, skip_reshape=True, skip_output_reshape=True,
                cu_seqlens_q=cu_seqlens_win,
                cu_seqlens_k=cu_seqlens_win,
            )
            del q, k, v
            vid_out, txt_out = unconcat_win(out)
            del out

            vid_out = window_reverse(vid_out.flatten(1, 2))
            txt_out = txt_out.flatten(1, 2)
            return self.proj_out(vid_out, txt_out)

        _fused_seedvr2_swin_attn._autoround_fused_patched = True
        NaSwinAttention.forward = _fused_seedvr2_swin_attn

    # 4. NaMMSRTransformerBlock: fuse gated_residual + RMSNorm + AdaLN between attn & mlp
    def _extract_ada_params(ada_mod, emb, layer: str, cache, branch_tag: str, hid_len, ref_tensor: torch.Tensor):
        idx = ada_mod.layers.index(layer)
        mod = cache(
            f"emb_repeat_{idx}_{branch_tag}",
            lambda: seedvr_model.expand_dims(
                emb.reshape(emb.shape[0], -1, len(ada_mod.layers), 3)[:, :, idx, :],
                1,
                ref_tensor.ndim + 1,
            ),
        )
        shiftA, scaleA, gateA = mod.unbind(-1)
        shiftB = comfy.ops.cast_to_input(getattr(ada_mod, f"{layer}_shift"), ref_tensor)
        scaleB = comfy.ops.cast_to_input(getattr(ada_mod, f"{layer}_scale"), ref_tensor)
        gateB = getattr(ada_mod, f"{layer}_gate", None)
        gate = (gateA + comfy.ops.cast_to_input(gateB, ref_tensor)) if gateB is not None else gateA
        return shiftA + shiftB, scaleA + scaleB, gate, mod.shape[0]

    def _run_res_rms_ada_branch(x, y, gate, scale, shift, b_count, hid_len, cache, branch_tag, eps):
        if b_count == 1:
            return seedvr2_res_rms_adaln(x, y, gate, scale, shift, eps=eps, inplace_x=True)
        out = torch.empty_like(x)
        offset = 0
        for i, length in enumerate(cache(f"hid_len_list_{branch_tag}", hid_len.tolist)):
            if length == 0:
                continue
            _, mod_slice = seedvr2_res_rms_adaln(
                x[offset : offset + length], y[offset : offset + length],
                gate[i], scale[i], shift[i], eps=eps, inplace_x=True,
            )
            out[offset : offset + length] = mod_slice
            offset += length
        return x, out

    def _run_res_gate_branch(x, y, gate, b_count, hid_len, cache, branch_tag):
        if b_count == 1:
            return x.addcmul_(y, gate)
        offset = 0
        for i, length in enumerate(cache(f"hid_len_list_{branch_tag}", hid_len.tolist)):
            if length == 0:
                continue
            x[offset : offset + length].addcmul_(y[offset : offset + length], gate[i])
            offset += length
        return x

    if not getattr(NaMMSRTransformerBlock.forward, "_autoround_fused_patched", False):
        orig_blk_fwd = NaMMSRTransformerBlock.forward

        def _fused_seedvr2_block(self, vid, txt, vid_shape, txt_shape, emb, cache):
            if (
                not _AUTOROUND_FUSED_OPS
                or not vid.is_cuda
                or comfy.model_management.in_training
                or vid.requires_grad
                or self.mlp_norm.vid_only != self.ada.vid_only
                or vid.shape[-1] > 8192
            ):
                return orig_blk_fwd(self, vid, txt, vid_shape, txt_shape, emb, cache)

            vid_len = cache("vid_len", lambda: vid_shape.prod(-1))
            txt_len = cache("txt_len", lambda: txt_shape.prod(-1))
            hid_len = MMArg(vid_len, txt_len)
            ada_kwargs = {
                "emb": emb,
                "hid_len": hid_len,
                "cache": cache,
                "branch_tag": MMArg("vid", "txt"),
            }

            vid_attn, txt_attn = self._norm_ada_in(self.attn_norm, vid, txt, "attn", ada_kwargs)
            vid_attn, txt_attn = self.attn(vid_attn, txt_attn, vid_shape, txt_shape, cache)

            ada_vid = self.ada.all if self.ada.shared_weights else self.ada.vid
            _, _, g_va, b_va = _extract_ada_params(ada_vid, emb, "attn", cache, "vid", vid_len, vid)
            sh_vm, sc_vm, g_vm, b_vm = _extract_ada_params(ada_vid, emb, "mlp", cache, "vid", vid_len, vid)
            vid, vid_mlp = _run_res_rms_ada_branch(
                vid, vid_attn, g_va, sc_vm, sh_vm, b_va, vid_len, cache, "vid", self.norm_eps
            )
            del vid_attn

            if self.ada.vid_only:
                txt = txt + txt_attn
                txt_mlp = txt
                del txt_attn
            else:
                ada_txt = self.ada.all if self.ada.shared_weights else self.ada.txt
                _, _, g_ta, b_ta = _extract_ada_params(ada_txt, emb, "attn", cache, "txt", txt_len, txt)
                sh_tm, sc_tm, g_tm, b_tm = _extract_ada_params(ada_txt, emb, "mlp", cache, "txt", txt_len, txt)
                txt, txt_mlp = _run_res_rms_ada_branch(
                    txt, txt_attn, g_ta, sc_tm, sh_tm, b_ta, txt_len, cache, "txt", self.norm_eps
                )
                del txt_attn

            vid_mlp, txt_mlp = self._chunked_mlp(vid_mlp, txt_mlp)

            vid = _run_res_gate_branch(vid, vid_mlp, g_vm, b_vm, vid_len, cache, "vid")
            del vid_mlp
            if self.ada.vid_only:
                txt = txt + txt_mlp
            else:
                txt = _run_res_gate_branch(txt, txt_mlp, g_tm, b_tm, txt_len, cache, "txt")
            del txt_mlp

            return vid, txt, vid_shape, txt_shape

        _fused_seedvr2_block._autoround_fused_patched = True
        NaMMSRTransformerBlock.forward = _fused_seedvr2_block

    seedvr_model._autoround_dit_hooked = True
    return True


@triton.jit
def _pair_act_quant_single_pass_kernel(
    a_ptr, b_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_am, stride_bm, stride_qm, stride_bfm,
    MODE: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """MODE=0: a * sigmoid(b); MODE=1: silu(a) * b."""
    row = tl.program_id(0)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    q_row_ptr = x_int8_ptr + row * stride_qm

    if row < M_valid:
        af = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(tl.float32)
        bf = tl.load(b_ptr + row * stride_bm + offs_k, mask=mask, other=0.0).to(tl.float32)
        if MODE == 0:
            vals = af * tl.sigmoid(bf)
        else:
            vals = (af * tl.sigmoid(af)) * bf
        vals = tl.where(mask, vals, 0.0)

        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bfm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)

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
def _pair_act_quant_multi_pass_kernel(
    a_ptr, b_ptr, x_int8_ptr, x_sc_ptr, bf16_ptr,
    M_valid, K, stride_am, stride_bm, stride_qm, stride_bfm,
    MODE: tl.constexpr,
    RETURN_BF16: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    q_row_ptr = x_int8_ptr + row * stride_qm
    if row >= M_valid:
        for k_start in range(0, K, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K)
            tl.store(q_row_ptr + offs_k, tl.zeros((BLOCK_K,), dtype=tl.int8), mask=offs_k < K)
        return

    row_max = 0.0
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        af = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(tl.float32)
        bf = tl.load(b_ptr + row * stride_bm + offs_k, mask=mask, other=0.0).to(tl.float32)
        vals = (af * tl.sigmoid(bf)) if MODE == 0 else ((af * tl.sigmoid(af)) * bf)
        vals = tl.where(mask, vals, 0.0)
        if RETURN_BF16:
            tl.store(bf16_ptr + row * stride_bfm + offs_k, vals.to(bf16_ptr.dtype.element_ty), mask=mask)
        row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))

    scale = tl.maximum(row_max / 127.0, 1e-8)
    inv_scale = 1.0 / scale
    tl.store(x_sc_ptr + row, scale)

    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        if RETURN_BF16:
            vals = tl.load(bf16_ptr + row * stride_bfm + offs_k, mask=mask, other=0.0).to(tl.float32)
        else:
            af = tl.load(a_ptr + row * stride_am + offs_k, mask=mask, other=0.0).to(tl.float32)
            bf = tl.load(b_ptr + row * stride_bm + offs_k, mask=mask, other=0.0).to(tl.float32)
            vals = (af * tl.sigmoid(bf)) if MODE == 0 else ((af * tl.sigmoid(af)) * bf)
        scaled = vals * inv_scale
        rounded = tl.where(scaled >= 0.0, scaled + 0.5, scaled - 0.5).to(tl.int32)
        q = tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)
        tl.store(q_row_ptr + offs_k, q, mask=mask)


def _run_pair_act_quant(
    a: torch.Tensor,
    b: torch.Tensor,
    mode: int,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    K = a.shape[-1]
    a_2d = a.reshape(-1, K)
    b_2d = b.reshape(-1, K)
    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    if not b_2d.is_contiguous():
        b_2d = b_2d.contiguous()
    M = a_2d.shape[0]
    dev = a_2d.device
    rows = M_pad if (M_pad is not None and M_pad > M) else M
    bf_dtype = out_dtype or a.dtype
    x_int8 = torch.empty((rows, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)
    x_bf16 = torch.empty((M, K), device=dev, dtype=bf_dtype) if return_bf16 else None
    bf_ptr = x_bf16 if x_bf16 is not None else a_2d
    bf_stride = x_bf16.stride(0) if x_bf16 is not None else 0

    if K <= 8192:
        block_k = max(256, triton.next_power_of_2(K))
        num_warps = 8 if block_k >= 8192 else 4
        _pair_act_quant_single_pass_kernel[(rows,)](
            a_2d, b_2d, x_int8, x_sc, bf_ptr,
            M, K, a_2d.stride(0), b_2d.stride(0), x_int8.stride(0), bf_stride,
            MODE=mode,
            RETURN_BF16=return_bf16,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _pair_act_quant_multi_pass_kernel[(rows,)](
            a_2d, b_2d, x_int8, x_sc, bf_ptr,
            M, K, a_2d.stride(0), b_2d.stride(0), x_int8.stride(0), bf_stride,
            MODE=mode,
            RETURN_BF16=return_bf16,
            BLOCK_K=2048,
            num_warps=4,
        )
    return x_int8, x_sc, x_bf16


def sigmoid_mul_quant_int8(
    x: torch.Tensor,
    gate: torch.Tensor,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_pair_act_quant(x, gate, 0, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype)


def swiglu_quant_int8(
    gate: torch.Tensor,
    up: torch.Tensor,
    return_bf16: bool = False,
    M_pad: int | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return _run_pair_act_quant(gate, up, 1, return_bf16=return_bf16, M_pad=M_pad, out_dtype=out_dtype)


def _patch_krea2_blocks(dm):
    import torch.nn.functional as F
    from comfy.ldm.flux.math import apply_rope
    from comfy.ldm.krea2.model import AttentionTensorContainer
    from comfy.ldm.modules.attention import optimized_attention_masked
    import comfy.model_management
    from ..patcher import AutoRoundLinear

    for block in dm.blocks:
        if getattr(block.forward, "_autoround_fused_patched", False):
            continue
        orig_forward = block.forward

        def _make_krea2_fused(blk, orig_fn):
            def _fused_forward(x, vec, freqs, mask=None, timestep_zero_index=None, transformer_options={}):
                t_patches = transformer_options.get("patches", {}) if isinstance(transformer_options, dict) else {}
                if (
                    not _AUTOROUND_FUSED_OPS
                    or not x.is_cuda
                    or comfy.model_management.in_training
                    or timestep_zero_index is not None
                    or ("block_index" in transformer_options and ("attn1_patch" in t_patches or "attn1_output_patch" in t_patches))
                ):
                    return orig_fn(x, vec, freqs, mask, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)

                B, L, _ = x.shape
                M = B * L
                attn = blk.attn
                qkv_lins = (attn.wq, attn.wk, attn.wv, attn.gate)
                can_qkv = all(isinstance(lin, AutoRoundLinear) and lin.can_use_prequant(M, True) for lin in qkv_lins)
                if not can_qkv:
                    return orig_fn(x, vec, freqs, mask, timestep_zero_index=timestep_zero_index, transformer_options=transformer_options)

                prescale, preshift, pregate, postscale, postshift, postgate = blk.mod(vec)
                orig_shape = x.shape[:-1]

                # 1. Fused prenorm + AdaLN + 1x INT8 quant shared across wq, wk, wv, gate
                nw1 = comfy.model_management.cast_to(blk.prenorm.scale, dtype=torch.float32, device=x.device) + 1.0
                any_bf16 = any(lin.needs_prequant_bf16(M, True) for lin in qkv_lins)
                m_pad = next((p for p in (lin.get_m_pad(M) for lin in qkv_lins) if p is not None), None)
                x_int8, x_sc, x_bf16 = rms_adaln_quant_int8(
                    x, nw1, prescale, preshift,
                    eps=blk.prenorm.eps, return_bf16=any_bf16, M_pad=m_pad, out_dtype=x.dtype,
                )
                q = attn.wq.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
                k = attn.wk.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
                v = attn.wv.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
                gate = attn.gate.forward_prequant(x_int8, x_sc, x_bf16, orig_shape, x.dtype)
                del x_int8, x_sc, x_bf16

                heads, kvheads, head_dim = attn.heads, attn.kvheads, attn.headdim
                q = q.view(B, L, heads, head_dim).transpose(1, 2)
                k = k.view(B, L, kvheads, head_dim).transpose(1, 2)
                v = v.view(B, L, kvheads, head_dim).transpose(1, 2)
                q, k = attn.qknorm(q, k)
                if freqs is not None:
                    q, k = apply_rope(q, k, freqs)
                if kvheads != heads:
                    rep = heads // kvheads
                    k = k.repeat_interleave(rep, dim=1)
                    v = v.repeat_interleave(rep, dim=1)
                out = optimized_attention_masked(
                    AttentionTensorContainer(q),
                    AttentionTensorContainer(k),
                    AttentionTensorContainer(v),
                    heads,
                    mask=mask,
                    skip_reshape=True,
                    preferred_attention=attn.comfy_attention,
                    transformer_options=transformer_options,
                )
                del q, k, v

                # 2. Fused sigmoid(gate) * out + INT8 quant -> attn.wo
                wo = attn.wo
                if isinstance(wo, AutoRoundLinear) and wo.can_use_prequant(M, True):
                    o_int8, o_sc, o_bf16 = sigmoid_mul_quant_int8(
                        out, gate,
                        return_bf16=wo.needs_prequant_bf16(M, True),
                        M_pad=wo.get_m_pad(M),
                        out_dtype=x.dtype,
                    )
                    del out, gate
                    attn_out = wo.forward_prequant(o_int8, o_sc, o_bf16, orig_shape, x.dtype)
                    del o_int8, o_sc, o_bf16
                else:
                    attn_out = wo(out * F.sigmoid(gate))
                    del out, gate

                # 3. Fused residual(x, attn_out, pregate) + postnorm + AdaLN + 1x INT8 quant -> mlp.gate, mlp.up
                mlp = blk.mlp
                mlp_lins = (mlp.gate, mlp.up)
                if all(isinstance(lin, AutoRoundLinear) and lin.can_use_prequant(M, True) for lin in mlp_lins):
                    nw2 = comfy.model_management.cast_to(blk.postnorm.scale, dtype=torch.float32, device=x.device) + 1.0
                    any_m_bf16 = any(lin.needs_prequant_bf16(M, True) for lin in mlp_lins)
                    m_pad2 = next((p for p in (lin.get_m_pad(M) for lin in mlp_lins) if p is not None), None)
                    m_int8, m_sc, m_bf16 = res_rms_adaln_quant_int8(
                        x, attn_out, pregate, nw2, postscale, postshift,
                        eps=blk.postnorm.eps, return_bf16=any_m_bf16, M_pad=m_pad2, out_dtype=x.dtype,
                    )
                    del attn_out
                    g_out = mlp.gate.forward_prequant(m_int8, m_sc, m_bf16, orig_shape, x.dtype)
                    u_out = mlp.up.forward_prequant(m_int8, m_sc, m_bf16, orig_shape, x.dtype)
                    del m_int8, m_sc, m_bf16
                else:
                    x = x + pregate * attn_out
                    del attn_out
                    post = (1 + postscale) * blk.postnorm(x) + postshift
                    g_out = mlp.gate(post)
                    u_out = mlp.up(post)
                    del post

                # 4. Fused SwiGLU + INT8 quant -> mlp.down + in-place gated residual
                down = mlp.down
                if isinstance(down, AutoRoundLinear) and down.can_use_prequant(M, True):
                    d_int8, d_sc, d_bf16 = swiglu_quant_int8(
                        g_out, u_out,
                        return_bf16=down.needs_prequant_bf16(M, True),
                        M_pad=down.get_m_pad(M),
                        out_dtype=x.dtype,
                    )
                    del g_out, u_out
                    return down.forward_prequant(
                        d_int8, d_sc, d_bf16, orig_shape, x.dtype,
                        residual=x, residual_scale=postgate, residual_inplace=True,
                    )
                return x + postgate * down(F.silu(g_out).mul_(u_out))

            _fused_forward._autoround_fused_patched = True
            return _fused_forward

        block.forward = _make_krea2_fused(block, orig_forward)


def patch_fused_blocks(diffusion_model):
    """Attach fused norm/act+INT8-quant block wrappers for MOSS-Image, Anima, Krea2, and SeedVR2 DiT."""
    if not _AUTOROUND_FUSED_OPS or diffusion_model is None:
        return
    from ..nag.moss import is_moss_model
    from ..nag.krea2 import is_krea2_model
    from ..spatial_cache.anima import is_anima_model

    if is_moss_model(diffusion_model):
        _patch_moss_blocks(diffusion_model)
    elif is_anima_model(diffusion_model):
        _patch_anima_blocks(diffusion_model)
    elif is_krea2_model(diffusion_model):
        _patch_krea2_blocks(diffusion_model)
    elif hasattr(diffusion_model, "blocks") and hasattr(diffusion_model, "vid_in") and hasattr(diffusion_model, "vid_out"):
        install_seedvr2_dit_hooks()


def patch_vae_fused_norms(vae_module, enabled_attr: str | None = None) -> int:
    """Patch high-res VAE ResBlocks/Norms (SeedVR2, Wan/Qwen2D, LDM/SD/Flux) to use fused Triton Norm+SiLU."""
    if not _AUTOROUND_FUSED_OPS or vae_module is None:
        return 0

    import comfy.model_management
    import comfy.ops

    def _is_enabled() -> bool:
        if not _AUTOROUND_FUSED_OPS or comfy.model_management.in_training:
            return False
        if enabled_attr is None:
            return True
        return bool(getattr(vae_module, enabled_attr, True))

    patched = 0

    # 1. SeedVR2 VideoAutoencoderKLWrapper (GroupNorm + SiLU fallback when fused_norm_conv is skipped)
    try:
        from comfy.ldm.seedvr.vae import ResnetBlock3D, Encoder3D as SeedVR2Encoder3D, Decoder3D as SeedVR2Decoder3D
    except ImportError:
        ResnetBlock3D = SeedVR2Encoder3D = SeedVR2Decoder3D = None

    if ResnetBlock3D is not None:
        def _seedvr2_gn_silu(norm_layer, x, inplace: bool = False):
            w, b, stream = comfy.ops.cast_bias_weight(norm_layer, x, offloadable=True)
            try:
                return group_norm_silu(
                    x, w, b, norm_layer.num_groups, eps=norm_layer.eps, act_silu=True, per_frame=True, inplace=inplace
                )
            finally:
                comfy.ops.uncast_bias_weight(norm_layer, w, b, stream)

        for mod in vae_module.modules():
            if isinstance(mod, ResnetBlock3D) and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                orig_fwd = mod.forward

                def _make_seedvr2_res(blk, orig_fn):
                    def _fused_res(input_tensor, memory_state, memory_cache):
                        if not _is_enabled() or not input_tensor.is_cuda:
                            return orig_fn(input_tensor, memory_state, memory_cache)
                        hidden_states = blk.conv1.fused_norm_conv([input_tensor], blk.norm1, memory_state, memory_cache)
                        if hidden_states is None:
                            norm1_out = _seedvr2_gn_silu(blk.norm1, input_tensor, inplace=False)
                            hidden_states = blk.conv1(norm1_out, memory_state=memory_state, memory_cache=memory_cache)
                            del norm1_out

                        residual = input_tensor if blk.conv_shortcut is None else None
                        source = [hidden_states]
                        del hidden_states
                        hidden_states = blk.conv2.fused_norm_conv(source, blk.norm2, memory_state, memory_cache, residual=residual)
                        if hidden_states is None:
                            norm2_out = _seedvr2_gn_silu(blk.norm2, source.pop(), inplace=True)
                            hidden_states = blk.conv2(norm2_out, memory_state=memory_state, memory_cache=memory_cache)
                            del norm2_out
                        elif residual is not None:
                            return hidden_states
                        if blk.conv_shortcut is not None:
                            input_tensor = blk.conv_shortcut(input_tensor, memory_state=memory_state, memory_cache=memory_cache)
                        return hidden_states.add_(input_tensor)

                    _fused_res._autoround_vae_norm_patched = True
                    return _fused_res

                mod.forward = _make_seedvr2_res(mod, orig_fwd)
                patched += 1

            elif SeedVR2Decoder3D is not None and isinstance(mod, SeedVR2Decoder3D) and not getattr(mod._tail, "_autoround_vae_norm_patched", False):
                orig_tail = mod._tail

                def _make_seedvr2_tail(dec, orig_fn):
                    def _fused_tail(source, memory_state, memory_cache):
                        if not _is_enabled() or not source[0].is_cuda:
                            return orig_fn(source, memory_state, memory_cache)
                        for up_block in dec.up_blocks[dec.temporal_up_num:]:
                            source = [up_block.run(source, memory_state, memory_cache)]
                        out = dec.conv_out.fused_norm_conv(source, dec.conv_norm_out, memory_state, memory_cache)
                        if out is None:
                            sample = _seedvr2_gn_silu(dec.conv_norm_out, source.pop(), inplace=True)
                            out = dec.conv_out(sample, memory_state=memory_state, memory_cache=memory_cache)
                        return out

                    _fused_tail._autoround_vae_norm_patched = True
                    return _fused_tail

                mod._tail = _make_seedvr2_tail(mod, orig_tail)
                patched += 1

            elif SeedVR2Encoder3D is not None and isinstance(mod, SeedVR2Encoder3D) and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                from comfy.ldm.seedvr.vae import _frame_chunked
                orig_enc_fwd = mod.forward

                def _make_seedvr2_enc(enc, orig_fn):
                    def _fused_enc_fwd(sample, memory_state, memory_cache, head_frames):
                        if not _is_enabled() or not sample.is_cuda:
                            return orig_fn(sample, memory_state, memory_cache, head_frames)
                        frame_pixels = sample.size(-2) * sample.size(-1)
                        source = [sample]
                        del sample
                        box = [_frame_chunked(enc, enc._head, source, head_frames, memory_state, memory_cache, frame_pixels)]
                        for down_block in enc.down_blocks[enc.head_blocks:]:
                            box = [down_block.run(box, memory_state, memory_cache)]
                        sample = enc.mid_block(box.pop(), memory_state, memory_cache)
                        sample = _seedvr2_gn_silu(enc.conv_norm_out, sample, inplace=True)
                        return enc.conv_out(sample, memory_state=memory_state, memory_cache=memory_cache)

                    _fused_enc_fwd._autoround_vae_norm_patched = True
                    return _fused_enc_fwd

                mod.forward = _make_seedvr2_enc(mod, orig_enc_fwd)
                patched += 1

    # 2. Wan / Qwen2D-Anime VAEs (RMS_norm + SiLU)
    try:
        from comfy.ldm.wan.vae import RMS_norm as WanRMSNorm, ResidualBlock as WanResBlock, CausalConv3d as WanCausalConv3d
    except ImportError:
        WanRMSNorm = WanResBlock = WanCausalConv3d = None
    try:
        from comfy.ldm.wan.vae2_2 import ResidualBlock as Wan22ResBlock, strip_apply as wan22_strip_apply
    except ImportError:
        Wan22ResBlock = wan22_strip_apply = None

    if WanRMSNorm is not None:
        def _run_wan_residual_seq(res_seq, x, feat_cache=None, feat_idx=None):
            layers = list(res_seq)
            i = 0
            n = len(layers)
            while i < n:
                layer = layers[i]
                if (
                    isinstance(layer, WanRMSNorm)
                    and layer.channel_first
                    and i + 1 < n
                    and isinstance(layers[i + 1], torch.nn.SiLU)
                ):
                    x = rms_norm_channel_silu(x, layer.gamma, layer.bias, eps=1e-12, act_silu=True)
                    i += 2
                    continue
                if isinstance(layer, WanCausalConv3d) and feat_cache is not None:
                    idx = feat_idx[0]
                    cache_x = x[:, :, -2:, :, :]
                    if cache_x.shape[2] < 2 and feat_cache[idx] is not None and Wan22ResBlock is not None:
                        cache_x = torch.cat(
                            [feat_cache[idx][:, :, -1, :, :].unsqueeze(2).to(cache_x.device), cache_x.clone()],
                            dim=2,
                        )
                    x = layer(x, cache_list=feat_cache, cache_idx=idx)
                    feat_cache[idx] = cache_x
                    feat_idx[0] += 1
                else:
                    x = layer(x)
                i += 1
            return x

        for mod in vae_module.modules():
            if WanResBlock is not None and isinstance(mod, WanResBlock) and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                orig_fwd = mod.forward

                def _make_wan_res(blk, orig_fn):
                    def _fused_wan_res(x, feat_cache=None, feat_idx=[0], final=False):
                        if not _is_enabled() or not x.is_cuda:
                            return orig_fn(x, feat_cache=feat_cache, feat_idx=feat_idx, final=final)
                        old_x = x
                        x = _run_wan_residual_seq(blk.residual, x, feat_cache=feat_cache, feat_idx=feat_idx)
                        return x + blk.shortcut(old_x)

                    _fused_wan_res._autoround_vae_norm_patched = True
                    return _fused_wan_res

                mod.forward = _make_wan_res(mod, orig_fwd)
                patched += 1

            elif Wan22ResBlock is not None and isinstance(mod, Wan22ResBlock) and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                orig_fwd = mod.forward

                def _make_wan22_res(blk, orig_fn):
                    def _fused_wan22_res(x, feat_cache=None, feat_idx=[0]):
                        if not _is_enabled() or not x.is_cuda:
                            return orig_fn(x, feat_cache=feat_cache, feat_idx=feat_idx)
                        if feat_cache is None:
                            return wan22_strip_apply(
                                lambda s: _run_wan_residual_seq(blk.residual, s).add_(blk.shortcut(s)),
                                x,
                                halo=2,
                            )
                        old_x = x
                        x = _run_wan_residual_seq(blk.residual, x, feat_cache=feat_cache, feat_idx=feat_idx)
                        return x + blk.shortcut(old_x)

                    _fused_wan22_res._autoround_vae_norm_patched = True
                    return _fused_wan22_res

                mod.forward = _make_wan22_res(mod, orig_fwd)
                patched += 1

            elif isinstance(mod, WanRMSNorm) and mod.channel_first and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                orig_fwd = mod.forward

                def _make_wan_rms(norm_mod, orig_fn):
                    def _fused_wan_rms(x):
                        if not _is_enabled() or not x.is_cuda or x.ndim not in (4, 5):
                            return orig_fn(x)
                        return rms_norm_channel_silu(x, norm_mod.gamma, norm_mod.bias, eps=1e-12, act_silu=False)

                    _fused_wan_rms._autoround_vae_norm_patched = True
                    return _fused_wan_rms

                mod.forward = _make_wan_rms(mod, orig_fwd)
                patched += 1

    # 3. Qwen2DVAE (duck-typed QwenImageResidualBlock2D, QwenImageEncoder2D, QwenImageDecoder2D, QwenImageRMSNorm2D)
    def _is_channel_rms_norm(m) -> bool:
        return (
            isinstance(m, torch.nn.Module)
            and getattr(m, "channel_first", False) is True
            and hasattr(m, "gamma")
            and hasattr(m, "scale")
            and hasattr(m, "bias")
        )

    for mod in vae_module.modules():
        if getattr(mod.forward, "_autoround_vae_norm_patched", False):
            continue
        if (
            hasattr(mod, "norm1")
            and hasattr(mod, "norm2")
            and hasattr(mod, "conv1")
            and hasattr(mod, "conv2")
            and hasattr(mod, "conv_shortcut")
            and hasattr(mod, "dropout")
            and _is_channel_rms_norm(mod.norm1)
            and _is_channel_rms_norm(mod.norm2)
        ):
            orig_fwd = mod.forward

            def _make_qwen2d_res(blk, orig_fn):
                def _fused_qwen2d_res(x):
                    if not _is_enabled() or not x.is_cuda or x.ndim not in (4, 5):
                        return orig_fn(x)
                    h = blk.conv_shortcut(x)
                    x = rms_norm_channel_silu(x, blk.norm1.gamma, blk.norm1.bias, eps=1e-12, act_silu=True)
                    x = blk.conv1(x)
                    x = rms_norm_channel_silu(x, blk.norm2.gamma, blk.norm2.bias, eps=1e-12, act_silu=True)
                    x = blk.dropout(x)
                    x = blk.conv2(x)
                    return x + h

                _fused_qwen2d_res._autoround_vae_norm_patched = True
                return _fused_qwen2d_res

            mod.forward = _make_qwen2d_res(mod, orig_fwd)
            patched += 1

        elif (
            hasattr(mod, "conv_in")
            and hasattr(mod, "mid_block")
            and hasattr(mod, "norm_out")
            and hasattr(mod, "conv_out")
            and _is_channel_rms_norm(mod.norm_out)
            and (hasattr(mod, "up_blocks") or hasattr(mod, "down_blocks"))
        ):
            orig_fwd = mod.forward

            def _make_qwen2d_encdec(m_mod, orig_fn):
                def _fused_qwen2d_encdec(x):
                    if not _is_enabled() or not x.is_cuda or x.ndim not in (4, 5):
                        return orig_fn(x)
                    x = m_mod.conv_in(x)
                    if hasattr(m_mod, "down_blocks"):
                        for layer in m_mod.down_blocks:
                            x = layer(x)
                        x = m_mod.mid_block(x)
                    else:
                        x = m_mod.mid_block(x)
                        for up_block in m_mod.up_blocks:
                            x = up_block(x)
                    x = rms_norm_channel_silu(x, m_mod.norm_out.gamma, m_mod.norm_out.bias, eps=1e-12, act_silu=True)
                    return m_mod.conv_out(x)

                _fused_qwen2d_encdec._autoround_vae_norm_patched = True
                return _fused_qwen2d_encdec

            mod.forward = _make_qwen2d_encdec(mod, orig_fwd)
            patched += 1

        elif _is_channel_rms_norm(mod):
            orig_fwd = mod.forward

            def _make_qwen2d_rms(norm_mod, orig_fn):
                def _fused_qwen2d_rms(x):
                    if not _is_enabled() or not x.is_cuda or x.ndim not in (4, 5):
                        return orig_fn(x)
                    return rms_norm_channel_silu(x, norm_mod.gamma, norm_mod.bias, eps=1e-12, act_silu=False)

                _fused_qwen2d_rms._autoround_vae_norm_patched = True
                return _fused_qwen2d_rms

            mod.forward = _make_qwen2d_rms(mod, orig_fwd)
            patched += 1

    # 4. Standard LDM / SD / SDXL / Flux / MOSS ResnetBlock (GroupNorm + SiLU)
    try:
        from comfy.ldm.modules.diffusionmodules.model import (
            ResnetBlock as LDMResnetBlock,
            conv_carry_causal_3d,
            fused_norm_served,
        )
    except ImportError:
        LDMResnetBlock = None

    if LDMResnetBlock is not None:
        for mod in vae_module.modules():
            if isinstance(mod, LDMResnetBlock) and not getattr(mod.forward, "_autoround_vae_norm_patched", False):
                orig_fwd = mod.forward

                def _make_ldm_res(blk, orig_fn):
                    def _fused_ldm_res(x, temb=None, conv_carry_in=None, conv_carry_out=None, hidden=None):
                        if (
                            not _is_enabled()
                            or not x.is_cuda
                            or (blk.fused_norm and fused_norm_served(x.device, x.dtype))
                            or not isinstance(blk.norm1, torch.nn.GroupNorm)
                            or not isinstance(blk.norm2, torch.nn.GroupNorm)
                        ):
                            return orig_fn(x, temb=temb, conv_carry_in=conv_carry_in, conv_carry_out=conv_carry_out, hidden=hidden)

                        w1, b1, s1 = comfy.ops.cast_bias_weight(blk.norm1, x, offloadable=True)
                        try:
                            h = group_norm_silu(x, w1, b1, blk.norm1.num_groups, eps=blk.norm1.eps, act_silu=True)
                        finally:
                            comfy.ops.uncast_bias_weight(blk.norm1, w1, b1, s1)
                        h = conv_carry_causal_3d([h], blk.conv1, conv_carry_in=conv_carry_in, conv_carry_out=conv_carry_out)

                        if temb is not None:
                            h = h + blk.temb_proj(blk.swish(temb))[:, :, None, None]

                        w2, b2, s2 = comfy.ops.cast_bias_weight(blk.norm2, h, offloadable=True)
                        try:
                            h = group_norm_silu(h, w2, b2, blk.norm2.num_groups, eps=blk.norm2.eps, act_silu=True)
                        finally:
                            comfy.ops.uncast_bias_weight(blk.norm2, w2, b2, s2)
                        h = [blk.dropout(h)]
                        h = conv_carry_causal_3d(h, blk.conv2, conv_carry_in=conv_carry_in, conv_carry_out=conv_carry_out)

                        if blk.in_channels != blk.out_channels:
                            if blk.use_conv_shortcut:
                                x = conv_carry_causal_3d([x], blk.conv_shortcut, conv_carry_in=conv_carry_in, conv_carry_out=conv_carry_out)
                            else:
                                x = blk.nin_shortcut(x)
                        return x + h

                    _fused_ldm_res._autoround_vae_norm_patched = True
                    return _fused_ldm_res

                mod.forward = _make_ldm_res(mod, orig_fwd)
                patched += 1

    return patched


@triton.jit
def _folded_snake_lastdim_kernel(
    x_ptr,
    a_ptr,
    ib_ptr,
    out_ptr,
    n_cols,
    stride_xr,
    stride_or,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_r = tl.program_id(1)
    offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < n_cols
    xf = tl.load(x_ptr + pid_r * stride_xr + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ib = tl.load(ib_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sin(xf * a)
    out = xf + (s * s) * ib
    tl.store(out_ptr + pid_r * stride_or + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _folded_snake_channelwise_kernel(
    x_ptr,
    a_ptr,
    ib_ptr,
    out_ptr,
    n_channels,
    n_len,
    stride_xbc,
    stride_obc,
    BLOCK_L: tl.constexpr,
):
    pid_l = tl.program_id(0)
    pid_bc = tl.program_id(1)
    offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    mask = offs < n_len
    c = pid_bc % n_channels
    xf = tl.load(x_ptr + pid_bc * stride_xbc + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(a_ptr + c).to(tl.float32)
    ib = tl.load(ib_ptr + c).to(tl.float32)
    s = tl.sin(xf * a)
    out = xf + (s * s) * ib
    tl.store(out_ptr + pid_bc * stride_obc + offs, out.to(out_ptr.dtype.element_ty), mask=mask)


def fused_folded_snake(
    x: torch.Tensor,
    alpha: torch.Tensor,
    inverse_beta: torch.Tensor,
    channelwise: bool = False,
) -> torch.Tensor:
    """Single-pass Triton FoldedSnake: x + sin(x * alpha)^2 * inverse_beta."""
    if not x.is_cuda or x.numel() == 0:
        shape = (1, -1, 1) if channelwise else (1, 1, 1, -1)
        y = x * alpha.to(device=x.device, dtype=x.dtype).view(shape)
        return y.sin_().square_().mul_(inverse_beta.to(device=x.device, dtype=x.dtype).view(shape)).add_(x)

    a_c = alpha.to(device=x.device, dtype=x.dtype).contiguous().reshape(-1)
    ib_c = inverse_beta.to(device=x.device, dtype=x.dtype).contiguous().reshape(-1)

    if channelwise:
        x_c = x.contiguous()
        b, c, l = x_c.shape
        x_2d = x_c.reshape(b * c, l)
        out = torch.empty_like(x_c)
        out_2d = out.reshape(b * c, l)
        block_l = 256
        grid = (triton.cdiv(l, block_l), b * c)
        _folded_snake_channelwise_kernel[grid](
            x_2d, a_c, ib_c, out_2d,
            c, l, x_2d.stride(0), out_2d.stride(0),
            BLOCK_L=block_l, num_warps=4,
        )
        return out

    x_c = x.contiguous()
    w = x_c.shape[-1]
    n_rows = x_c.numel() // w
    x_2d = x_c.reshape(n_rows, w)
    out = torch.empty_like(x_c)
    out_2d = out.reshape(n_rows, w)
    block_w = 256
    grid = (triton.cdiv(w, block_w), n_rows)
    _folded_snake_lastdim_kernel[grid](
        x_2d, a_c, ib_c, out_2d,
        w, x_2d.stride(0), out_2d.stride(0),
        BLOCK_W=block_w, num_warps=4,
    )
    return out


@triton.jit
def _conv2d_cout2_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    H,
    W,
    H_OUT,
    W_OUT,
    stride_xb,
    stride_xc,
    stride_xh,
    stride_ob,
    stride_oc,
    stride_oh,
    C_IN: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_b = tl.program_id(2)

    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    w_mask = w_offs < W_OUT

    acc0 = tl.zeros((BLOCK_W,), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_W,), dtype=tl.float32)

    w_c1_off: tl.constexpr = C_IN * KH * KW
    x_b_ptr = x_ptr + pid_b * stride_xb

    for ky in range(KH):
        ih = pid_h + ky - PAD_H
        if (ih >= 0) & (ih < H):
            x_bh_ptr = x_b_ptr + ih * stride_xh
            for c in range(C_IN):
                x_row_ptr = x_bh_ptr + c * stride_xc
                w_base = c * (KH * KW) + ky * KW
                for kx in range(KW):
                    iw = w_offs + kx - PAD_W
                    xv = tl.load(
                        x_row_ptr + iw,
                        mask=w_mask & (iw >= 0) & (iw < W),
                        other=0.0,
                    ).to(tl.float32)
                    w0 = tl.load(w_ptr + w_base + kx).to(tl.float32)
                    w1 = tl.load(w_ptr + w_c1_off + w_base + kx).to(tl.float32)
                    acc0 += xv * w0
                    acc1 += xv * w1

    if HAS_BIAS:
        acc0 += tl.load(b_ptr + 0).to(tl.float32)
        acc1 += tl.load(b_ptr + 1).to(tl.float32)

    out_bh_ptr = out_ptr + pid_b * stride_ob + pid_h * stride_oh
    tl.store(out_bh_ptr + w_offs, acc0.to(out_ptr.dtype.element_ty), mask=w_mask)
    tl.store(out_bh_ptr + stride_oc + w_offs, acc1.to(out_ptr.dtype.element_ty), mask=w_mask)


def fused_conv2d_small_cout(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    padding: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """Zero-workspace NCHW Triton 2D conv for small C_out (specialized C_out==2)."""
    if (
        not x.is_cuda
        or x.ndim != 4
        or weight.ndim != 4
        or weight.shape[0] != 2
        or weight.shape[1] != x.shape[1]
    ):
        return F.conv2d(x, weight, bias, stride=(1, 1), padding=padding)

    x_c = x.contiguous()
    w_c = weight.to(device=x_c.device, dtype=x_c.dtype).contiguous()
    b_c = bias.to(device=x_c.device, dtype=x_c.dtype).contiguous() if bias is not None else w_c

    b, c_in, h, w = x_c.shape
    c_out, _, kh, kw = w_c.shape
    pad_h, pad_w = int(padding[0]), int(padding[1])
    h_out = h + 2 * pad_h - kh + 1
    w_out = w + 2 * pad_w - kw + 1
    if h_out <= 0 or w_out <= 0:
        return F.conv2d(x_c, w_c, bias, stride=(1, 1), padding=padding)

    out = torch.empty((b, c_out, h_out, w_out), device=x_c.device, dtype=x_c.dtype)
    block_w = 256
    grid = (triton.cdiv(w_out, block_w), h_out, b)
    _conv2d_cout2_kernel[grid](
        x_c, w_c, b_c, out,
        h, w, h_out, w_out,
        x_c.stride(0), x_c.stride(1), x_c.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        C_IN=c_in, KH=kh, KW=kw, PAD_H=pad_h, PAD_W=pad_w,
        HAS_BIAS=(bias is not None), BLOCK_W=block_w, num_warps=4,
    )
    return out
