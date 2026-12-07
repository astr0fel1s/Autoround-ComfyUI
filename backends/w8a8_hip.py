import inspect
import os
import torch
import triton
import triton.language as tl

_AUTOTUNE_KW = (
    {"cache_results": True}
    if (
        os.environ.get("AUTOROUND_AUTOTUNE_CACHE", "1").strip().lower()
        not in ("0", "false", "no", "off")
        and "cache_results" in inspect.signature(triton.autotune).parameters
    )
    else {}
)

_UNSUPPORTED_INT_MM_SHAPES: set[tuple[int, int, int]] = set()
_USE_TRITON_W8A8 = os.environ.get("AUTOROUND_W8A8_TRITON", "1") != "0"
_FUSED_LORA_EPILOGUE = os.environ.get("AUTOROUND_FUSED_LORA_EPILOGUE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_INT8_LORA_DOWN = os.environ.get("AUTOROUND_INT8_LORA_DOWN", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_W8A8_LORA_EPILOGUE_MAX_RANK = 128


def _select_block_r(R: int) -> int:
    return 16


def _select_down_block_r(R: int) -> int:
    if R <= 16:
        return 16
    if R <= 32:
        return 32
    return 64


def _build_int8_lora_down_configs():
    configs = []
    for bm in (16, 32, 64, 128):
        for bk in (64, 128, 256):
            for nw in (2, 4, 8):
                if bm == 16 and nw == 8:
                    continue
                for ns in (1, 2):
                    if ns > 1 and bm * bk > 16384:
                        continue
                    configs.append(
                        triton.Config({"BLOCK_M": bm, "BLOCK_K": bk}, num_warps=nw, num_stages=ns)
                    )
    return configs


def _prune_int8_lora_down_configs(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    m = values.get("M", values.get("M_BUCKET", 64))
    k = values.get("K", 1024)
    m_cap = max(32, m * 2)
    pruned = [
        c for c in configs
        if c.kwargs["BLOCK_M"] <= m_cap and c.kwargs["BLOCK_K"] <= k
    ]
    return pruned or configs


@triton.autotune(
    configs=_build_int8_lora_down_configs(),
    key=["M_BUCKET", "K", "R_BUCKET", "BLOCK_R", "EVEN_K"],
    prune_configs_by={"early_config_prune": _prune_int8_lora_down_configs},
    **_AUTOTUNE_KW,
)
@triton.jit
def _int8_lora_down_kernel(
    x_int8_ptr, x_sc_ptr, down_t_ptr, out_ptr,
    M, K, R, M_BUCKET, R_BUCKET,
    stride_xm, stride_dk, stride_om,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_r = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    offs_k = tl.arange(0, BLOCK_K)

    m_mask = offs_m < M
    r_mask = offs_r < R

    a_ptrs = x_int8_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    b_ptrs = down_t_ptr + offs_k[:, None] * stride_dk + offs_r[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=m_mask[:, None], other=0)
            b = tl.load(b_ptrs, mask=r_mask[None, :], other=0.0)
        else:
            k_mask = (k0 + offs_k) < K
            a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & r_mask[None, :], other=0.0)
        acc = tl.dot(a.to(tl.bfloat16), b, acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * stride_dk

    sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)
    out = (acc * sc[:, None]).to(tl.bfloat16)
    out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_r[None, :]
    tl.store(out_ptrs, out, mask=m_mask[:, None] & r_mask[None, :])


def can_use_int8_lora_down(M: int, R: int, is_cuda: bool = True) -> bool:
    return bool(_INT8_LORA_DOWN and is_cuda and M >= 1024 and 0 < R <= 64)


def _prepare_residual_gate(
    residual: torch.Tensor | None,
    residual_scale,
    M: int,
    N: int,
    dev: torch.device,
    out_dtype: torch.dtype,
    residual_inplace: bool,
):
    if residual is None or residual_scale is None or residual.numel() != M * N or residual.shape[-1] != N:
        return None
    res_2d = residual.reshape(M, N)
    can_inplace = bool(
        residual_inplace
        and res_2d.device == dev
        and res_2d.dtype == out_dtype
        and res_2d.is_contiguous()
        and not residual.requires_grad
    )
    if not can_inplace:
        if res_2d.device != dev:
            res_2d = res_2d.to(dev, non_blocking=True)
        if not res_2d.is_contiguous():
            res_2d = res_2d.contiguous()

    if not isinstance(residual_scale, torch.Tensor):
        gate_2d = torch.tensor([[float(residual_scale)]], device=dev, dtype=torch.float32)
        return res_2d, gate_2d, max(1, M), 0, 0, can_inplace
    if residual_scale.ndim == 0 or residual_scale.numel() == 1:
        gate_2d = residual_scale.reshape(1, 1)
        if gate_2d.device != dev:
            gate_2d = gate_2d.to(dev, non_blocking=True)
        if not gate_2d.is_contiguous():
            gate_2d = gate_2d.contiguous()
        return res_2d, gate_2d, max(1, M), 0, 0, can_inplace

    g_last = residual_scale.shape[-1]
    if g_last not in (N, 1):
        return None
    res_lead = tuple(residual.shape[:-1])
    g_lead = list(residual_scale.shape[:-1])
    if len(g_lead) > len(res_lead):
        return None
    if len(g_lead) < len(res_lead):
        g_lead = [1] * (len(res_lead) - len(g_lead)) + g_lead
    r_lead = list(res_lead)
    gate_seq_len = 1
    while g_lead and g_lead[-1] == 1:
        g_lead.pop()
        gate_seq_len *= r_lead.pop()
    if not g_lead:
        gate_seq_len = max(1, M)
    elif g_lead != r_lead:
        return None
    else:
        gate_seq_len = max(1, gate_seq_len)

    gate_2d = residual_scale.reshape(-1, g_last)
    if gate_2d.device != dev:
        gate_2d = gate_2d.to(dev, non_blocking=True)
    if not gate_2d.is_contiguous():
        gate_2d = gate_2d.contiguous()
    stride_gm = 0 if gate_2d.shape[0] == 1 else gate_2d.stride(0)
    stride_gn = 0 if g_last == 1 else gate_2d.stride(1)
    return res_2d, gate_2d, gate_seq_len, stride_gm, stride_gn, can_inplace


def _apply_residual_torch(
    out: torch.Tensor,
    residual: torch.Tensor,
    residual_scale,
    residual_inplace: bool = False,
) -> torch.Tensor:
    out_c = out.to(residual.dtype) if out.dtype != residual.dtype else out
    scale_c = (
        residual_scale.to(device=residual.device, dtype=residual.dtype)
        if isinstance(residual_scale, torch.Tensor)
        else residual_scale
    )
    can_ip = (
        residual_inplace
        and residual.is_contiguous()
        and not residual.requires_grad
        and residual.shape == out_c.shape
        and (
            not isinstance(scale_c, torch.Tensor)
            or (
                scale_c.ndim <= residual.ndim
                and all(s in (1, r) for s, r in zip(reversed(scale_c.shape), reversed(residual.shape)))
            )
        )
    )
    if can_ip:
        return residual.addcmul_(out_c, scale_c)
    return torch.addcmul(residual, out_c, scale_c)


def int8_lora_down(x_int8: torch.Tensor, x_sc: torch.Tensor, down_t: torch.Tensor) -> torch.Tensor:
    """Compute bf16((x_int8[:M] * x_sc[:, None]) @ down_t) with x_sc factored outside the K-loop."""
    M = x_sc.shape[0]
    K, R = down_t.shape
    if M == 0 or R == 0:
        return torch.empty((M, R), device=x_int8.device, dtype=torch.bfloat16)

    if x_int8.stride(1) != 1:
        x_int8 = x_int8.contiguous()
    if not x_sc.is_contiguous():
        x_sc = x_sc.contiguous()
    if down_t.dtype != torch.bfloat16 or not down_t.is_contiguous():
        down_t = down_t.to(torch.bfloat16).contiguous()

    out = torch.empty((M, R), device=x_int8.device, dtype=torch.bfloat16)
    block_r = _select_down_block_r(R)
    m_bucket = min(8192, triton.next_power_of_2(max(16, M)))
    r_bucket = min(128, triton.next_power_of_2(max(16, R)))
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]), triton.cdiv(R, block_r))
    _int8_lora_down_kernel[grid](
        x_int8, x_sc, down_t, out,
        M, K, R, m_bucket, r_bucket,
        x_int8.stride(0), down_t.stride(0), out.stride(0),
        BLOCK_R=block_r,
        EVEN_K=(K % 256 == 0),
    )
    return out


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


def _supports_waves_per_eu() -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        from triton.backends.amd.compiler import HIPOptions
        return "waves_per_eu" in getattr(HIPOptions, "__dataclass_fields__", {})
    except Exception:
        return False


def _build_w8a8_configs():
    use_wpe = _supports_waves_per_eu()
    base = [
        (16, 64, 128, 4, 4, 1, [0, 2]),
        (16, 128, 64, 4, 4, 1, [0, 2]),
        (16, 64, 256, 4, 4, 1, [0, 2]),
        (32, 128, 64, 4, 4, 1, [0, 2]),
        (32, 64, 128, 4, 4, 1, [0, 2]),
        (64, 64, 128, 4, 4, 1, [0, 2]),
        (64, 64, 128, 8, 4, 2, [0, 2]),
        (64, 128, 64, 4, 4, 1, [0, 2]),
        (64, 128, 128, 4, 4, 1, [0, 2]),
        (64, 128, 128, 8, 4, 2, [0, 2]),
        (128, 64, 64, 4, 4, 1, [0, 2]),
        (128, 64, 128, 8, 4, 1, [0, 2]),
        (128, 128, 64, 8, 8, 1, [0, 2]),
    ]
    configs = []
    for bm, bn, bk, gsm, nw, ns, wpes in base:
        if use_wpe:
            for wpe in wpes:
                configs.append(
                    triton.Config(
                        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_SIZE_M": gsm, "waves_per_eu": wpe},
                        num_warps=nw,
                        num_stages=ns,
                    )
                )
        else:
            configs.append(
                triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "GROUP_SIZE_M": gsm},
                    num_warps=nw,
                    num_stages=ns,
                )
            )
    return configs


@triton.autotune(
    configs=_build_w8a8_configs(),
    key=["M_BUCKET", "N", "K", "HAS_LORA", "HAS_RESIDUAL", "BLOCK_R"],
    prune_configs_by={"early_config_prune": _prune_w8a8_configs},
    restore_value=["out_ptr"],
    **_AUTOTUNE_KW,
)
@triton.jit
def _w8a8_fused_gemm_kernel(
    x_ptr, w_ptr, x_sc_ptr, w_sc_ptr, bias_ptr, out_ptr,
    h_ptr, up_t_ptr, dora_ptr,
    res_ptr, gate_ptr,
    M, N, K, R, M_BUCKET,
    gate_seq_len,
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    stride_hm, stride_hr,
    stride_upr, stride_upn,
    stride_rm, stride_rn,
    stride_gm, stride_gn,
    HAS_BIAS: tl.constexpr,
    PER_CHANNEL: tl.constexpr,
    HAS_LORA: tl.constexpr = False,
    HAS_DORA: tl.constexpr = False,
    HAS_RESIDUAL: tl.constexpr = False,
    EVEN_K: tl.constexpr = False,
    EVEN_N: tl.constexpr = False,
    BLOCK_R: tl.constexpr = 16,
    BLOCK_M: tl.constexpr = 64,
    BLOCK_N: tl.constexpr = 64,
    BLOCK_K: tl.constexpr = 128,
    GROUP_SIZE_M: tl.constexpr = 4,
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
        if EVEN_K:
            a = tl.load(x_ptrs, mask=m_mask[:, None], other=0)
            if EVEN_N:
                b = tl.load(w_ptrs)
            else:
                b = tl.load(w_ptrs, mask=n_mask[None, :], other=0)
        else:
            k_mask = offs_k < (K - k)
            a = tl.load(x_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0)
            if EVEN_N:
                b = tl.load(w_ptrs, mask=k_mask[:, None], other=0)
            else:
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

    if HAS_LORA:
        offs_r = tl.arange(0, BLOCK_R)
        for r in range(0, R, BLOCK_R):
            cur_r = r + offs_r
            r_mask = cur_r < R
            h_tile = tl.load(
                h_ptr + offs_m[:, None] * stride_hm + cur_r[None, :] * stride_hr,
                mask=m_mask[:, None] & r_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            up_tile = tl.load(
                up_t_ptr + cur_r[:, None] * stride_upr + offs_n[None, :] * stride_upn,
                mask=r_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.bfloat16)
            out = tl.dot(h_tile, up_tile, acc=out, out_dtype=tl.float32)

    if HAS_DORA:
        dora_sc = tl.load(dora_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        out = out * dora_sc[None, :]

    if HAS_BIAS:
        out += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    if HAS_RESIDUAL:
        res_tile = tl.load(
            res_ptr + offs_m[:, None] * stride_rm + offs_n[None, :] * stride_rn,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        gate_row = offs_m // gate_seq_len
        gate_tile = tl.load(
            gate_ptr + gate_row[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=m_mask[:, None] & n_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        out = res_tile + out * gate_tile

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

    @staticmethod
    def _forward_cuda_int8(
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
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        block_r: int | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
        orig_shape=None,
    ) -> torch.Tensor | None:
        if not w_sc.is_contiguous():
            w_sc = w_sc.contiguous()
        if bias is not None and not bias.is_contiguous():
            bias = bias.contiguous()

        has_lora = lora_h is not None and lora_up_t is not None
        has_dora = dora_scale is not None
        has_residual = residual is not None and residual_scale is not None
        if _USE_TRITON_W8A8:
            try:
                res_info = (
                    _prepare_residual_gate(residual, residual_scale, M, N, x_int8.device, out_dtype, residual_inplace)
                    if has_residual
                    else None
                )
                fuse_res = res_info is not None
                if fuse_res:
                    res_2d, gate_2d, gate_seq_len, sgm, sgn, can_inplace = res_info
                    out = res_2d if can_inplace else torch.empty((M, N), device=x_int8.device, dtype=out_dtype)
                    res_arg, gate_arg = res_2d, gate_2d
                    srm, srn = res_2d.stride(0), res_2d.stride(1)
                else:
                    out = torch.empty((M, N), device=x_int8.device, dtype=out_dtype)
                    res_arg = gate_arg = out
                    gate_seq_len, srm, srn, sgm, sgn = 1, 0, 0, 0, 0

                m_bucket = _m_bucket(M)
                if has_lora:
                    if not lora_h.is_contiguous():
                        lora_h = lora_h.contiguous()
                    if not lora_up_t.is_contiguous():
                        lora_up_t = lora_up_t.contiguous()
                    R = lora_h.shape[1]
                    br = block_r if block_r is not None else _select_block_r(R)
                    h_arg, up_arg = lora_h, lora_up_t
                    shm, shr = lora_h.stride(0), lora_h.stride(1)
                    supr, supn = lora_up_t.stride(0), lora_up_t.stride(1)
                else:
                    R = 0
                    br = 16
                    h_arg = up_arg = out
                    shm = shr = supr = supn = 0

                if has_dora:
                    if dora_scale.device != x_int8.device:
                        dora_scale = dora_scale.to(x_int8.device, non_blocking=True)
                    dora_arg = dora_scale.reshape(-1)
                    if not dora_arg.is_contiguous():
                        dora_arg = dora_arg.contiguous()
                else:
                    dora_arg = out

                grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
                _w8a8_fused_gemm_kernel[grid](
                    x_int8, w, x_sc, w_sc,
                    bias if bias is not None else out, out,
                    h_arg, up_arg, dora_arg,
                    res_arg, gate_arg,
                    M, N, K, R, m_bucket,
                    gate_seq_len,
                    x_int8.stride(0), x_int8.stride(1),
                    w.stride(0), w.stride(1),
                    out.stride(0), out.stride(1),
                    shm, shr, supr, supn,
                    srm, srn, sgm, sgn,
                    HAS_BIAS=bias is not None,
                    PER_CHANNEL=(w_sc.numel() > 1),
                    HAS_LORA=has_lora,
                    HAS_DORA=has_dora,
                    HAS_RESIDUAL=fuse_res,
                    EVEN_K=((K % 256 == 0) if m_bucket <= 16 else (K % 128 == 0)),
                    EVEN_N=(N % 128 == 0),
                    BLOCK_R=br,
                )
                if has_residual and not fuse_res:
                    if residual.numel() == M * N:
                        out_r = out.reshape(residual.shape)
                    elif orig_shape is not None:
                        out_r = out.reshape(*orig_shape, N)
                    else:
                        out_r = out
                    return _apply_residual_torch(
                        out_r, residual, residual_scale, residual_inplace
                    ).reshape(M, N)
                return out
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError:
                if has_lora or has_dora or has_residual:
                    return None

        if has_lora or has_dora or has_residual:
            return None

        if (K % 8 != 0) or (N % 8 != 0):
            return None
        shape_key = (M_pad, N, K)
        if shape_key in _UNSUPPORTED_INT_MM_SHAPES:
            return None
        if not w.is_contiguous():
            w = w.contiguous()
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

    def can_fuse_epilogue(self, M: int, R: int, is_cuda: bool = True) -> bool:
        return (
            _FUSED_LORA_EPILOGUE
            and _USE_TRITON_W8A8
            and is_cuda
            and M > 0
            and R <= _W8A8_LORA_EPILOGUE_MAX_RANK
        )

    def forward_prequant_with_epilogue(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        orig_shape,
        out_dtype: torch.dtype,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        block_r: int | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        M = x_sc.shape[0]
        R = lora_h.shape[1] if lora_h is not None else 0
        if not self.can_fuse_epilogue(M, R, x_int8.is_cuda):
            return self.forward_prequant(x_int8, x_sc, orig_shape, out_dtype), False
        K, N = self.in_features, self.out_features
        dev = x_int8.device
        if self.weight.device != dev:
            w = self.weight.to(dev, non_blocking=True)
            w_sc = self.weight_scale.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            w, w_sc, bias = self.weight, self.weight_scale, self.bias
        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M
        eff_dtype = residual.dtype if (residual is not None and residual_scale is not None) else out_dtype
        out = self._forward_cuda_int8(
            x_int8, x_sc, w, w_sc, bias, M, N, K, M_pad, eff_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale, block_r=block_r,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
            orig_shape=orig_shape,
        )
        if out is not None:
            return out.reshape(*orig_shape, N), True
        return self.forward_prequant(x_int8, x_sc, orig_shape, out_dtype), False

    def forward_with_epilogue(
        self,
        x: torch.Tensor,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        block_r: int | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        orig_shape, orig_dtype = x.shape, x.dtype
        M = x.numel() // self.in_features if x.numel() > 0 else 0
        R = lora_h.shape[1] if lora_h is not None else 0
        if not self.can_fuse_epilogue(M, R, x.is_cuda):
            return self.forward(x), False

        x_2d = x.reshape(M, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        dev = x_2d.device
        K, N = self.in_features, self.out_features
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        eff_dtype = residual.dtype if (residual is not None and residual_scale is not None) else out_dtype
        if self.weight.device != dev:
            w = self.weight.to(dev, non_blocking=True)
            w_sc = self.weight_scale.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            w, w_sc, bias = self.weight, self.weight_scale, self.bias
        x_int8, x_sc = quantize_row_int8(x_2d, M_pad=None)
        out = self._forward_cuda_int8(
            x_int8, x_sc, w, w_sc, bias, M, N, K, M, eff_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale, block_r=block_r,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
            orig_shape=orig_shape[:-1],
        )
        if out is not None:
            return out.reshape(*orig_shape[:-1], N), True
        return self.forward(x), False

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
