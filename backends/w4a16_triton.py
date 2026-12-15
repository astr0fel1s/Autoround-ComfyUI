import atexit
import inspect
import os
import torch
import torch.nn.functional as F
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

try:
    from .w8a8_hip import (
        _FUSED_LORA_EPILOGUE,
        _USE_TRITON_W8A8,
        HipW8A8Linear,
        _apply_residual_torch,
        _prepare_residual_gate,
        _supports_waves_per_eu,
        quantize_row_int8,
    )
except ImportError:
    from backends.w8a8_hip import (
        _FUSED_LORA_EPILOGUE,
        _USE_TRITON_W8A8,
        HipW8A8Linear,
        _apply_residual_torch,
        _prepare_residual_gate,
        _supports_waves_per_eu,
        quantize_row_int8,
    )

_W4A8_LORA_EPILOGUE_MAX_RANK = 128

_ENABLE_W4A8 = os.environ.get("AUTOROUND_W4A8", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

_ENABLE_W4_TO_W8 = os.environ.get("AUTOROUND_W4_TO_W8", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)

_PROFILE_ACT_OUTLIERS = os.environ.get("AUTOROUND_PROFILE_ACT_OUTLIERS", "0").strip().lower() not in (
    "",
    "0",
    "false",
    "no",
    "off",
)

_W8_SCRATCH: dict[torch.device, torch.Tensor] = {}
_W8_SCALE_SCRATCH: dict[torch.device, torch.Tensor] = {}
_ACT_OUTLIER_STATS: dict[str, dict] = {}


def _get_w8_scratch(device: torch.device, N: int, K: int) -> tuple[torch.Tensor, torch.Tensor]:
    need_w = N * K
    buf = _W8_SCRATCH.get(device)
    if buf is None or buf.numel() < need_w:
        buf = torch.empty((need_w,), device=device, dtype=torch.int8)
        _W8_SCRATCH[device] = buf
    sc_buf = _W8_SCALE_SCRATCH.get(device)
    if sc_buf is None or sc_buf.numel() < N:
        sc_buf = torch.empty((N,), device=device, dtype=torch.float32)
        _W8_SCALE_SCRATCH[device] = sc_buf
    return buf[:need_w].view(N, K), sc_buf[:N]


def clear_w8_scratch() -> None:
    _W8_SCRATCH.clear()
    _W8_SCALE_SCRATCH.clear()


def _get_w4_to_w8_exclude_patterns() -> tuple[str, ...]:
    raw = os.environ.get("AUTOROUND_W4_TO_W8_EXCLUDE", "")
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(",") if p.strip())


def reset_act_outlier_profiler() -> None:
    _ACT_OUTLIER_STATS.clear()


def get_act_outlier_stats() -> dict[str, dict]:
    return {k: dict(v) for k, v in _ACT_OUTLIER_STATS.items()}


def format_act_outlier_summary(top_n: int = 20) -> str:
    if not _ACT_OUTLIER_STATS:
        return "[AutoRoundW4Profiler] No samples recorded."
    rows = []
    for name, s in _ACT_OUTLIER_STATS.items():
        calls = max(1, int(s["calls"]))
        rows.append((
            name,
            s["shape"],
            calls,
            s["crest_max"],
            s["crest_p99_max"],
            s["crest_p99_sum"] / calls,
            s["rel_l2_max"],
            s["cos_min"],
            s["max_err_max"],
            s.get("sc_max_ratio", 0.0),
        ))

    lines = [f"[AutoRoundW4Profiler] Recorded {len(rows)} layers (top {min(top_n, len(rows))}):"]
    lines.append("  Top by input crest factor (max(|x|)/rms(x)):")
    for r in sorted(rows, key=lambda t: t[3], reverse=True)[:top_n]:
        lines.append(
            f"    {r[0]:45s} {r[1]:12s} calls={r[2]:3d} crest_max={r[3]:6.2f} crest_p99_max={r[4]:6.2f} "
            f"rel_l2={r[6]:.4f} cos_min={r[7]:.6f} max_err={r[8]:.4f} sc_ratio={r[9]:.1f}"
        )
    lines.append("  Top by W4->W8 vs W4A16 rel_l2 drift:")
    for r in sorted(rows, key=lambda t: t[6], reverse=True)[:top_n]:
        lines.append(
            f"    {r[0]:45s} {r[1]:12s} calls={r[2]:3d} rel_l2={r[6]:.4f} cos_min={r[7]:.6f} "
            f"max_err={r[8]:.4f} crest_max={r[3]:6.2f} sc_ratio={r[9]:.1f}"
        )
    return "\n".join(lines)


def print_act_outlier_summary(top_n: int = 20) -> str:
    summary = format_act_outlier_summary(top_n=top_n)
    if _ACT_OUTLIER_STATS:
        print(summary, flush=True)
    return summary


def _atexit_print_act_outliers() -> None:
    if _PROFILE_ACT_OUTLIERS and _ACT_OUTLIER_STATS:
        print_act_outlier_summary()


atexit.register(_atexit_print_act_outliers)


def _build_w4a16_configs():
    use_wpe = _supports_waves_per_eu()
    base = [
        # Small-M tiles (conditioning / text projections)
        (16, 64, 64, 4, 1, [0, 2, 4]),
        (16, 128, 64, 4, 1, [0, 2]),
        (32, 64, 64, 4, 1, [0, 2, 4]),
        (32, 64, 128, 4, 1, [0, 2]),
        (32, 32, 64, 4, 1, [0, 2]),
        # Standard / large-M tiles
        (64, 64, 64, 4, 1, [0, 2, 4]),
        (64, 64, 64, 4, 2, [0, 2]),
        (64, 64, 128, 4, 1, [0, 2]),
        (128, 64, 64, 4, 1, [0, 2]),
        (128, 64, 64, 8, 1, [0, 2]),
        (64, 128, 64, 4, 1, [0, 2]),
        (64, 128, 64, 8, 2, [0, 2]),
        # Fallback for group_size == 32
        (64, 64, 32, 4, 1, [0, 2]),
        (32, 64, 32, 4, 1, [0, 2]),
    ]
    configs = []
    for bm, bn, bk, nw, ns, wpes in base:
        if use_wpe:
            for wpe in wpes:
                configs.append(
                    triton.Config(
                        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "waves_per_eu": wpe},
                        num_warps=nw,
                        num_stages=ns,
                    )
                )
        else:
            configs.append(
                triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                    num_warps=nw,
                    num_stages=ns,
                )
            )
    return configs


def _build_w4a8_configs():
    use_wpe = _supports_waves_per_eu()
    base = [
        (64, 64, 64, 4, 1, [0, 2, 4]),
        (64, 64, 128, 4, 1, [0, 2]),
        (64, 64, 128, 4, 2, [0, 2]),
        (64, 128, 64, 4, 1, [0, 2]),
        (64, 128, 128, 8, 1, [0, 2]),
        (128, 64, 64, 4, 1, [0, 2]),
        (128, 64, 64, 8, 1, [0, 2]),
        (128, 64, 128, 8, 1, [0, 2]),
        (128, 128, 64, 8, 1, [0, 2]),
    ]
    configs = []
    for bm, bn, bk, nw, ns, wpes in base:
        if use_wpe:
            for wpe in wpes:
                configs.append(
                    triton.Config(
                        {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "waves_per_eu": wpe},
                        num_warps=nw,
                        num_stages=ns,
                    )
                )
        else:
            configs.append(
                triton.Config(
                    {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
                    num_warps=nw,
                    num_stages=ns,
                )
            )
    return configs


def _bucket_m(m: int) -> int:
    for b in (16, 32, 64, 128, 256, 512, 1024):
        if m <= b:
            return b
    return 4096


def _prune_w4a16_configs(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    group_size = values.get("GROUP_SIZE", 128)
    m = values.get("M_BUCKET", values.get("M", 64))

    valid = [
        c for c in configs
        if c.kwargs["BLOCK_K"] <= group_size
        and (group_size % c.kwargs["BLOCK_K"] == 0)
    ]
    if not valid:
        raise ValueError(f"No valid W4A16 Triton config for group_size={group_size}")

    if group_size >= 64:
        large_k = [c for c in valid if c.kwargs["BLOCK_K"] >= 64]
        pruned = large_k or valid
    else:
        pruned = valid

    if m <= 32:
        small_m = [c for c in pruned if c.kwargs["BLOCK_M"] <= 32]
        if small_m:
            pruned = small_m
    else:
        large_m = [c for c in pruned if c.kwargs["BLOCK_M"] >= 32]
        if large_m:
            pruned = large_m

    return pruned


def _prune_w4a8_configs(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    group_size = values.get("GROUP_SIZE", 128)
    pruned = [
        c for c in configs
        if c.kwargs["BLOCK_K"] <= group_size
        and (group_size % c.kwargs["BLOCK_K"] == 0)
    ]
    if not pruned:
        raise ValueError(f"No valid W4A8 Triton config for group_size={group_size}")
    return pruned


@triton.autotune(
    configs=_build_w4a16_configs(),
    key=["M_BUCKET", "N", "K", "GROUP_SIZE", "SYM_ZP"],
    prune_configs_by={"early_config_prune": _prune_w4a16_configs},
    **_AUTOTUNE_KW,
)
@triton.jit
def _w4a16_gemm_kernel(
    a_ptr, qw_ptr, qz_ptr, scales_ptr, bias_ptr, c_ptr,
    M, N, K, M_BUCKET,
    stride_am, stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_cm, stride_cn,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr, SYM_ZP: tl.constexpr,
    EVEN_K: tl.constexpr = False, EVEN_N: tl.constexpr = False,
    BLOCK_M: tl.constexpr = 64, BLOCK_N: tl.constexpr = 64, BLOCK_K: tl.constexpr = 64,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = 8 * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * 8
    group_size_m = tl.minimum(num_pid_m - first_pid_m, 8)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k8 = tl.arange(0, BLOCK_K // 8)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    K8 = K // 8

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    n_mask = offs_n < N
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for group_idx in range(0, tl.cdiv(K, GROUP_SIZE)):
        scale_bf = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.bfloat16)
        if not SYM_ZP:
            qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF

        for sub in tl.static_range(GROUP_SIZE // BLOCK_K):
            k_start = group_idx * GROUP_SIZE + sub * BLOCK_K
            p_idx = (k_start // 8) + offs_k8
            if EVEN_K:
                a = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                if EVEN_N:
                    qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn)
                else:
                    qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
            else:
                cur_k = k_start + offs_k
                a = tl.load(a_ptrs, mask=m_mask[:, None] & (cur_k[None, :] < K), other=0.0)
                qw = tl.load(
                    qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn,
                    mask=(p_idx[:, None] < K8) & n_mask[None, :],
                    other=0,
                )
            w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(BLOCK_K, BLOCK_N)
            if SYM_ZP:
                w = (w_int - 8).to(tl.bfloat16) * scale_bf[None, :]
            else:
                w = (w_int - zp[None, :]).to(tl.bfloat16) * scale_bf[None, :]
            acc = tl.dot(a, w, acc)
            a_ptrs += BLOCK_K * stride_ak

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=_build_w4a8_configs(),
    key=["M_BUCKET", "N", "K", "GROUP_SIZE", "SYM_ZP", "HAS_LORA", "HAS_RESIDUAL"],
    prune_configs_by={"early_config_prune": _prune_w4a8_configs},
    restore_value=["c_ptr"],
    **_AUTOTUNE_KW,
)
@triton.jit
def _w4a8_gemm_kernel(
    a_ptr, x_sc_ptr, qw_ptr, qz_ptr, scales_ptr, bias_ptr, c_ptr,
    h_ptr, up_t_ptr, dora_ptr,
    res_ptr, gate_ptr,
    M, N, K, R, M_BUCKET,
    gate_seq_len,
    stride_am, stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_cm, stride_cn,
    stride_hm, stride_hr, stride_upr, stride_upn,
    stride_rm, stride_rn, stride_gm, stride_gn,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr, SYM_ZP: tl.constexpr,
    HAS_LORA: tl.constexpr = False, HAS_DORA: tl.constexpr = False, HAS_RESIDUAL: tl.constexpr = False,
    EVEN_K: tl.constexpr = False, EVEN_N: tl.constexpr = False,
    BLOCK_R: tl.constexpr = 16,
    BLOCK_M: tl.constexpr = 64, BLOCK_N: tl.constexpr = 64, BLOCK_K: tl.constexpr = 64,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = 8 * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * 8
    group_size_m = tl.minimum(num_pid_m - first_pid_m, 8)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k8 = tl.arange(0, BLOCK_K // 8)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    K8 = K // 8

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    n_mask = offs_n < N
    m_mask = offs_m < M

    acc_f32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for group_idx in range(0, tl.cdiv(K, GROUP_SIZE)):
        if not SYM_ZP:
            qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for sub in tl.static_range(GROUP_SIZE // BLOCK_K):
            k_start = group_idx * GROUP_SIZE + sub * BLOCK_K
            p_idx = (k_start // 8) + offs_k8
            if EVEN_K:
                a_i8 = tl.load(a_ptrs, mask=m_mask[:, None], other=0).to(tl.int8)
                if EVEN_N:
                    qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn)
                else:
                    qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
            else:
                cur_k = k_start + offs_k
                a_i8 = tl.load(a_ptrs, mask=m_mask[:, None] & (cur_k[None, :] < K), other=0).to(tl.int8)
                qw = tl.load(
                    qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn,
                    mask=(p_idx[:, None] < K8) & n_mask[None, :],
                    other=0,
                )
            w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(BLOCK_K, BLOCK_N)
            if SYM_ZP:
                w_i8 = (w_int - 8).to(tl.int8)
            else:
                w_i8 = (w_int - zp[None, :]).to(tl.int8)

            acc_g = tl.dot(a_i8, w_i8, acc_g)
            a_ptrs += BLOCK_K * stride_ak

        scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc_f32 += acc_g.to(tl.float32) * scale[None, :]

    x_sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=1.0).to(tl.float32)
    acc_f32 = acc_f32 * x_sc[:, None]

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
            acc_f32 = tl.dot(h_tile, up_tile, acc=acc_f32, out_dtype=tl.float32)

    if HAS_DORA:
        dora_sc = tl.load(dora_ptr + offs_n, mask=n_mask, other=1.0).to(tl.float32)
        acc_f32 = acc_f32 * dora_sc[None, :]

    if HAS_BIAS:
        acc_f32 += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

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
        acc_f32 = res_tile + acc_f32 * gate_tile

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc_f32.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _w4a16_gemv_direct_kernel(
    a_ptr, qw_ptr, qz_ptr, scales_ptr, bias_ptr, out_ptr,
    N, K,
    stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    GROUP_SIZE: tl.constexpr, SYM_ZP: tl.constexpr, HAS_BIAS: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k8 = tl.arange(0, BLOCK_K // 8)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    n_mask = offs_n < N

    num_groups = tl.cdiv(K, GROUP_SIZE)
    acc_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for group_idx in range(0, num_groups):
        scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        if not SYM_ZP:
            qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF

        for sub in tl.static_range(GROUP_SIZE // BLOCK_K):
            k_start = group_idx * GROUP_SIZE + sub * BLOCK_K
            cur_k = k_start + offs_k
            p_idx = (k_start // 8) + offs_k8
            a_k = tl.load(a_ptr + cur_k * stride_ak).to(tl.float32)
            qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
            w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(BLOCK_K, BLOCK_N)
            if SYM_ZP:
                w_f = (w_int - 8).to(tl.float32) * scale[None, :]
            else:
                w_f = (w_int - zp[None, :]).to(tl.float32) * scale[None, :]
            acc_vec += tl.sum(a_k[:, None] * w_f, axis=0)

    if HAS_BIAS:
        acc_vec += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs_n, acc_vec.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _w4a16_splitk_kernel(
    a_ptr, qw_ptr, qz_ptr, scales_ptr, partial_ptr,
    N, K,
    stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_ps, stride_pn,
    GROUP_SIZE: tl.constexpr, SYM_ZP: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k8 = tl.arange(0, BLOCK_K // 8)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    n_mask = offs_n < N

    num_groups = tl.cdiv(K, GROUP_SIZE)
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.maximum(g_start, tl.minimum(g_start + groups_per_split, num_groups))

    acc_vec = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if g_start < g_end:
        for group_idx in range(g_start, g_end):
            scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
            if not SYM_ZP:
                qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
                zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF

            for sub in tl.static_range(GROUP_SIZE // BLOCK_K):
                k_start = group_idx * GROUP_SIZE + sub * BLOCK_K
                cur_k = k_start + offs_k
                p_idx = (k_start // 8) + offs_k8
                a_k = tl.load(a_ptr + cur_k * stride_ak).to(tl.float32)
                qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
                w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(BLOCK_K, BLOCK_N)
                if SYM_ZP:
                    w_f = (w_int - 8).to(tl.float32) * scale[None, :]
                else:
                    w_f = (w_int - zp[None, :]).to(tl.float32) * scale[None, :]
                acc_vec += tl.sum(a_k[:, None] * w_f, axis=0)

    p_ptrs = partial_ptr + pid_k * stride_ps + offs_n * stride_pn
    tl.store(p_ptrs, acc_vec, mask=n_mask)


@triton.jit
def _w4a16_splitk_gemm_kernel(
    a_ptr, qw_ptr, qz_ptr, scales_ptr, partial_ptr,
    M, N, K,
    stride_am, stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_ps, stride_pm, stride_pn,
    GROUP_SIZE: tl.constexpr, SYM_ZP: tl.constexpr,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k8 = tl.arange(0, BLOCK_K // 8)
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    m_mask = offs_m < M
    n_mask = offs_n < N

    num_groups = tl.cdiv(K, GROUP_SIZE)
    groups_per_split = tl.cdiv(num_groups, SPLIT_K)
    g_start = pid_k * groups_per_split
    g_end = tl.maximum(g_start, tl.minimum(g_start + groups_per_split, num_groups))

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if g_start < g_end:
        for group_idx in range(g_start, g_end):
            scale_bf = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.bfloat16)
            if not SYM_ZP:
                qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
                zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF

            for sub in tl.static_range(GROUP_SIZE // BLOCK_K):
                k_start = group_idx * GROUP_SIZE + sub * BLOCK_K
                cur_k = k_start + offs_k
                p_idx = (k_start // 8) + offs_k8
                a = tl.load(a_ptr + offs_m[:, None] * stride_am + cur_k[None, :] * stride_ak, mask=m_mask[:, None], other=0.0)
                qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
                w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(BLOCK_K, BLOCK_N)
                if SYM_ZP:
                    w = (w_int - 8).to(tl.bfloat16) * scale_bf[None, :]
                else:
                    w = (w_int - zp[None, :]).to(tl.bfloat16) * scale_bf[None, :]
                acc = tl.dot(a, w, acc)

    p_ptrs = partial_ptr + pid_k * stride_ps + offs_m[:, None] * stride_pm + offs_n[None, :] * stride_pn
    tl.store(p_ptrs, acc, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _dequant_w4_to_kn_kernel(
    qw_ptr, qz_ptr, sc_ptr, out_ptr,
    K, N,
    stride_qwk, stride_qwn,
    stride_qzg, stride_qzn,
    stride_sg, stride_sn,
    stride_ok, stride_on,
    GROUP_SIZE: tl.constexpr,
    BLOCK_K8: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SYM_ZP: tl.constexpr = False,
):
    pid_k8 = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_k8 = pid_k8 * BLOCK_K8 + tl.arange(0, BLOCK_K8)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k8_mask = offs_k8 < (K // 8)
    n_mask = offs_n < N
    mask = k8_mask[:, None] & n_mask[None, :]

    qw = tl.load(qw_ptr + offs_k8[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=mask, other=0)

    group_idx = (offs_k8 * 8) // GROUP_SIZE
    sc = tl.load(sc_ptr + group_idx[:, None] * stride_sg + offs_n[None, :] * stride_sn, mask=mask, other=0.0).to(tl.bfloat16)
    if not SYM_ZP:
        qz = tl.load(qz_ptr + group_idx[:, None] * stride_qzg + (offs_n[None, :] // 8) * stride_qzn, mask=mask, other=0)
        zp = (((qz >> ((offs_n[None, :] % 8) * 4)) & 0xF) + 1) & 0xF

    for bit_idx in tl.static_range(8):
        w_int = (qw >> (bit_idx * 4)) & 0xF
        if SYM_ZP:
            w_bf = (w_int - 8).to(tl.bfloat16) * sc
        else:
            w_bf = (w_int - zp).to(tl.bfloat16) * sc
        offs_k = offs_k8 * 8 + bit_idx
        tl.store(
            out_ptr + offs_k[:, None] * stride_ok + offs_n[None, :] * stride_on,
            w_bf,
            mask=(offs_k[:, None] < K) & n_mask[None, :],
        )


@triton.jit
def _w4_to_w8_nk_kernel(
    qw_ptr, qz_ptr, sc_ptr,
    w8_ptr, wsc_ptr,
    K, N, NUM_GROUPS,
    stride_qwk, stride_qwn,
    stride_qzg, stride_qzn,
    stride_sg, stride_sn,
    stride_w8n, stride_w8k,
    GROUP_SIZE: tl.constexpr,
    SYM_ZP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < N

    # Pass 1: find tight per-column upper bound across K-groups
    col_max = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for g in range(0, NUM_GROUPS):
        s = tl.abs(tl.load(sc_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32))
        if SYM_ZP:
            col_max = tl.maximum(col_max, 8.0 * s)
        else:
            qz = tl.load(qz_ptr + g * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF
            max_q = tl.maximum(zp.to(tl.float32), (15 - zp).to(tl.float32))
            col_max = tl.maximum(col_max, max_q * s)

    w_sc = tl.maximum(col_max / 127.0, 1e-8)
    inv_w_sc = 1.0 / w_sc
    tl.store(wsc_ptr + offs_n, w_sc, mask=n_mask)

    # Pass 2: unpack W4 -> INT8 and transpose 32xBLOCK_N tiles into coalesced (N, K) layout
    shifts = (tl.arange(0, 8) * 4)[None, :, None]
    offs_p4 = tl.arange(0, 4)
    offs_k32 = tl.arange(0, 32)
    CHUNKS_PER_GROUP: tl.constexpr = GROUP_SIZE // 32

    for g in range(0, NUM_GROUPS):
        s = tl.load(sc_ptr + g * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        ratio = s * inv_w_sc
        if not SYM_ZP:
            qz = tl.load(qz_ptr + g * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = ((((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF).to(tl.float32)

        for c in tl.static_range(CHUNKS_PER_GROUP):
            p_idx = g * (GROUP_SIZE // 8) + c * 4 + offs_p4
            qw = tl.load(qw_ptr + p_idx[:, None] * stride_qwk + offs_n[None, :] * stride_qwn, mask=n_mask[None, :], other=0)
            w_int = ((qw[:, None, :] >> shifts) & 0xF).reshape(32, BLOCK_N).to(tl.float32)
            if SYM_ZP:
                w_scaled = (w_int - 8.0) * ratio[None, :]
            else:
                w_scaled = (w_int - zp[None, :]) * ratio[None, :]
            w_r = tl.where(w_scaled >= 0.0, w_scaled + 0.5, w_scaled - 0.5).to(tl.int32)
            w_i8 = tl.minimum(tl.maximum(w_r, -127), 127).to(tl.int8)
            w_i8_nk = tl.trans(w_i8)
            cur_k = g * GROUP_SIZE + c * 32 + offs_k32
            tl.store(
                w8_ptr + offs_n[:, None] * stride_w8n + cur_k[None, :] * stride_w8k,
                w_i8_nk,
                mask=n_mask[:, None],
            )


class TritonW4A16Linear(torch.nn.Module):
    """Autotuned Triton W4A16 linear layer (+ hybrid W4A8 / dequant+rocBLAS) compatible with AutoRound."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = True,
        empty_init: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self._sym_zp_cache = None
        self._w4_to_w8_safe_cache = None
        self._last_sc_max_ratio = 0.0
        self._layer_name = ""
        self.force_w4a16 = False
        self.disable_w4_to_w8 = False
        if empty_init:
            self.register_buffer("qweight", None)
            self.register_buffer("qzeros", None)
            self.register_buffer("scales", None)
            self.register_buffer("bias", None)
        else:
            self.register_buffer("qweight", torch.zeros((in_features // 8, out_features), dtype=torch.int32))
            self.register_buffer("qzeros", torch.zeros((in_features // group_size, out_features // 8), dtype=torch.int32))
            self.register_buffer("scales", torch.zeros((in_features // group_size, out_features), dtype=torch.bfloat16))
            if bias:
                self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
            else:
                self.bias = None

    def invalidate_caches(self):
        self._sym_zp_cache = None
        self._w4_to_w8_safe_cache = None
        clear_w8_scratch()

    def _is_excluded_from_w4_to_w8(self) -> bool:
        if self.force_w4a16:
            return True
        if not self._layer_name:
            return False
        for pat in _get_w4_to_w8_exclude_patterns():
            if pat in self._layer_name:
                return True
        return False

    def _is_w4_to_w8_safe(self, sc: torch.Tensor) -> bool:
        ref = self.scales if (self.scales is not None and sc.shape == self.scales.shape) else sc
        key = (ref.data_ptr(), -1 if ref.is_inference() else ref._version)
        if self._w4_to_w8_safe_cache is not None and self._w4_to_w8_safe_cache[0] == key:
            return self._w4_to_w8_safe_cache[1]
        if sc.shape[0] <= 1:
            safe = True
            self._last_sc_max_ratio = 1.0
        else:
            sc_abs = sc.float().abs()
            col_max = sc_abs.max(dim=0).values
            if sc.shape[0] <= 2:
                col_ref = sc_abs.min(dim=0).values.clamp(min=1e-8)
            else:
                col_ref = sc_abs.median(dim=0).values.clamp(min=1e-8)
            ratios = col_max / col_ref
            outlier_frac = (ratios > 16.0).float().mean().item()
            max_ratio = float(ratios.max().item())
            self._last_sc_max_ratio = max_ratio
            safe = bool((outlier_frac < 0.02) and (max_ratio <= 64.0))
        self._w4_to_w8_safe_cache = (key, safe)
        return safe

    def _dequant_w4_to_w8_nk(self, qw: torch.Tensor, qz: torch.Tensor, sc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        K, N = self.in_features, self.out_features
        w8, wsc = _get_w8_scratch(qw.device, N, K)
        num_groups = K // self.group_size
        block_n = 64
        _w4_to_w8_nk_kernel[(triton.cdiv(N, block_n),)](
            qw, qz, sc, w8, wsc,
            K, N, num_groups,
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            w8.stride(0), w8.stride(1),
            GROUP_SIZE=self.group_size,
            SYM_ZP=self._is_sym_zp(qz),
            BLOCK_N=block_n,
            num_warps=4,
        )
        return w8, wsc

    def _is_sym_zp(self, qz: torch.Tensor | None) -> bool:
        if qz is None:
            return True
        ref = self.qzeros if (self.qzeros is not None and qz.shape == self.qzeros.shape) else qz
        key = (ref.data_ptr(), -1 if ref.is_inference() else ref._version)
        if self._sym_zp_cache is not None and self._sym_zp_cache[0] == key:
            return self._sym_zp_cache[1]
        is_sym = bool((qz == 0x77777777).all().item())
        self._sym_zp_cache = (key, is_sym)
        return is_sym

    def _dequant_kn(self, qw: torch.Tensor, qz: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
        K, N = self.in_features, self.out_features
        w_kn = torch.empty((K, N), device=qw.device, dtype=torch.bfloat16)
        grid_dq = (triton.cdiv(K // 8, 8), triton.cdiv(N, 128))
        _dequant_w4_to_kn_kernel[grid_dq](
            qw, qz, sc, w_kn, K, N,
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            w_kn.stride(0), w_kn.stride(1),
            GROUP_SIZE=self.group_size,
            BLOCK_K8=8,
            BLOCK_N=128,
            SYM_ZP=self._is_sym_zp(qz),
            num_warps=4,
        )
        return w_kn

    def _forward_w4a8(
        self,
        x_2d: torch.Tensor,
        qw: torch.Tensor,
        qz: torch.Tensor,
        sc: torch.Tensor,
        bias: torch.Tensor | None,
        orig_shape,
        out_dtype: torch.dtype,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> torch.Tensor:
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M, K = x_2d.shape
        N = self.out_features
        x_int8, x_sc = quantize_row_int8(x_2d, M_pad=None)

        out = self._launch_w4a8_gemm(
            x_int8, x_sc, qw, qz, sc, bias, M, N, K, out_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
            x_bf16_for_profile=x_2d if _PROFILE_ACT_OUTLIERS else None,
            orig_shape=orig_shape[:-1],
        )
        return out.reshape(*orig_shape[:-1], N)

    def _record_act_outlier_sample(
        self,
        x_bf16: torch.Tensor,
        y_fast: torch.Tensor,
        qw: torch.Tensor,
        qz: torch.Tensor,
        sc: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        if x_bf16 is None or x_bf16.numel() == 0:
            return
        with torch.no_grad():
            x_f = x_bf16.detach().float().reshape(-1, self.in_features)
            rms = x_f.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
            crest = x_f.abs().amax(dim=-1) / rms
            crest_max = float(crest.max().item())
            crest_p99 = float(torch.quantile(crest, 0.99).item()) if crest.numel() > 1 else crest_max

            w_ref = self._dequant_kn(qw, qz, sc)
            x_bf = x_bf16.detach().reshape(-1, self.in_features)
            if x_bf.dtype != torch.bfloat16:
                x_bf = x_bf.to(torch.bfloat16)
            y_ref = torch.matmul(x_bf, w_ref)
            if bias is not None:
                y_ref = y_ref + bias.to(device=y_ref.device, dtype=y_ref.dtype)

            y_ref_f = y_ref.float()
            y_fast_f = y_fast.detach().float().reshape(-1, self.out_features)
            diff = y_fast_f - y_ref_f
            cos = float(F.cosine_similarity(y_ref_f.flatten(), y_fast_f.flatten(), dim=0).item())
            rel_l2 = float((diff.norm() / y_ref_f.norm().clamp(min=1e-8)).item())
            max_err = float(diff.abs().max().item())

            key = self._layer_name or f"w4_{self.in_features}x{self.out_features}_{id(self):x}"
            entry = _ACT_OUTLIER_STATS.get(key)
            if entry is None:
                _ACT_OUTLIER_STATS[key] = {
                    "shape": f"{self.in_features}x{self.out_features}",
                    "calls": 1,
                    "crest_max": crest_max,
                    "crest_p99_max": crest_p99,
                    "crest_p99_sum": crest_p99,
                    "cos_min": cos,
                    "rel_l2_max": rel_l2,
                    "max_err_max": max_err,
                    "sc_max_ratio": float(self._last_sc_max_ratio),
                }
            else:
                entry["calls"] += 1
                entry["crest_max"] = max(entry["crest_max"], crest_max)
                entry["crest_p99_max"] = max(entry["crest_p99_max"], crest_p99)
                entry["crest_p99_sum"] += crest_p99
                entry["cos_min"] = min(entry["cos_min"], cos)
                entry["rel_l2_max"] = max(entry["rel_l2_max"], rel_l2)
                entry["max_err_max"] = max(entry["max_err_max"], max_err)
                entry["sc_max_ratio"] = max(entry["sc_max_ratio"], float(self._last_sc_max_ratio))

    def _launch_w4a8_gemm(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        qw: torch.Tensor,
        qz: torch.Tensor,
        sc: torch.Tensor,
        bias: torch.Tensor | None,
        M: int,
        N: int,
        K: int,
        out_dtype: torch.dtype,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
        x_bf16_for_profile: torch.Tensor | None = None,
        orig_shape=None,
    ) -> torch.Tensor:
        dev = x_int8.device
        if (
            _ENABLE_W4_TO_W8
            and _USE_TRITON_W8A8
            and not self.disable_w4_to_w8
            and not self._is_excluded_from_w4_to_w8()
            and (M >= 512)
            and (self.group_size >= 32)
            and (self.group_size % 32 == 0)
            and (K % self.group_size == 0)
            and self._is_w4_to_w8_safe(sc)
        ):
            w8, wsc = self._dequant_w4_to_w8_nk(qw, qz, sc)
            out = HipW8A8Linear._forward_cuda_int8(
                x_int8, x_sc, w8, wsc, bias, M, N, K, M, out_dtype,
                lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale,
                residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
                orig_shape=orig_shape,
            )
            if out is not None:
                if _PROFILE_ACT_OUTLIERS and x_bf16_for_profile is not None:
                    has_ep = (
                        (lora_h is not None and lora_up_t is not None)
                        or dora_scale is not None
                        or (residual is not None and residual_scale is not None)
                    )
                    y_prof = (
                        HipW8A8Linear._forward_cuda_int8(x_int8, x_sc, w8, wsc, bias, M, N, K, M, out_dtype)
                        if has_ep
                        else out
                    )
                    if y_prof is not None:
                        self._record_act_outlier_sample(x_bf16_for_profile, y_prof, qw, qz, sc, bias)
                return out

        has_residual = residual is not None and residual_scale is not None
        res_info = (
            _prepare_residual_gate(residual, residual_scale, M, N, dev, out_dtype, residual_inplace)
            if has_residual
            else None
        )
        fuse_res = res_info is not None
        if fuse_res:
            res_2d, gate_2d, gate_seq_len, sgm, sgn, can_inplace = res_info
            out = res_2d if can_inplace else torch.empty((M, N), device=dev, dtype=out_dtype)
            res_arg, gate_arg = res_2d, gate_2d
            srm, srn = res_2d.stride(0), res_2d.stride(1)
        else:
            out = torch.empty((M, N), device=dev, dtype=out_dtype)
            res_arg = gate_arg = out
            gate_seq_len, srm, srn, sgm, sgn = 1, 0, 0, 0, 0

        has_lora = lora_h is not None and lora_up_t is not None
        has_dora = dora_scale is not None
        if has_lora:
            if not lora_h.is_contiguous():
                lora_h = lora_h.contiguous()
            if not lora_up_t.is_contiguous():
                lora_up_t = lora_up_t.contiguous()
            R = lora_h.shape[1]
            h_arg, up_arg = lora_h, lora_up_t
            shm, shr = lora_h.stride(0), lora_h.stride(1)
            supr, supn = lora_up_t.stride(0), lora_up_t.stride(1)
        else:
            R = 0
            h_arg = up_arg = out
            shm = shr = supr = supn = 0

        if has_dora:
            if dora_scale.device != dev:
                dora_scale = dora_scale.to(dev, non_blocking=True)
            dora_arg = dora_scale.reshape(-1)
            if not dora_arg.is_contiguous():
                dora_arg = dora_arg.contiguous()
        else:
            dora_arg = out

        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
        _w4a8_gemm_kernel[grid](
            x_int8, x_sc, qw, qz, sc,
            bias if bias is not None else out, out,
            h_arg, up_arg, dora_arg,
            res_arg, gate_arg,
            M, N, K, R, _bucket_m(M),
            gate_seq_len,
            x_int8.stride(0), x_int8.stride(1),
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            out.stride(0), out.stride(1),
            shm, shr, supr, supn,
            srm, srn, sgm, sgn,
            GROUP_SIZE=self.group_size,
            HAS_BIAS=(bias is not None),
            SYM_ZP=self._is_sym_zp(qz),
            HAS_LORA=has_lora,
            HAS_DORA=has_dora,
            HAS_RESIDUAL=fuse_res,
            EVEN_K=(K % self.group_size == 0),
            EVEN_N=(N % 128 == 0),
        )
        if has_residual and not fuse_res:
            if residual.numel() == M * N:
                out_r = out.reshape(residual.shape)
            elif orig_shape is not None:
                out_r = out.reshape(*orig_shape, N)
            else:
                out_r = out
            return _apply_residual_torch(out_r, residual, residual_scale, residual_inplace).reshape(M, N)
        return out

    def _forward_splitk(
        self,
        x_2d: torch.Tensor,
        qw: torch.Tensor,
        qz: torch.Tensor,
        sc: torch.Tensor,
        bias: torch.Tensor | None,
        orig_shape,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        M, K = x_2d.shape
        N = self.out_features
        dev = x_2d.device
        block_n = 64
        block_k = 64 if self.group_size % 64 == 0 else 32
        num_n = triton.cdiv(N, block_n)
        num_groups = K // self.group_size
        split_k = min(num_groups, max(1, (48 + num_n - 1) // num_n), 8)
        if split_k < 2 and num_groups >= 4 and num_n < 48:
            split_k = min(4, num_groups)

        if split_k == 1:
            out = torch.empty((1, N), device=dev, dtype=out_dtype)
            _w4a16_gemv_direct_kernel[(num_n,)](
                x_2d, qw, qz, sc,
                bias if bias is not None else x_2d,
                out,
                N, K,
                x_2d.stride(1),
                qw.stride(0), qw.stride(1),
                qz.stride(0), qz.stride(1),
                sc.stride(0), sc.stride(1),
                GROUP_SIZE=self.group_size,
                SYM_ZP=self._is_sym_zp(qz),
                HAS_BIAS=bias is not None,
                BLOCK_N=block_n,
                BLOCK_K=block_k,
                num_warps=4,
            )
            return out.reshape(*orig_shape[:-1], N)

        partial = torch.empty((split_k, N), device=dev, dtype=torch.float32)
        _w4a16_splitk_kernel[(num_n, split_k)](
            x_2d, qw, qz, sc, partial,
            N, K,
            x_2d.stride(1),
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            partial.stride(0), partial.stride(1),
            GROUP_SIZE=self.group_size,
            SYM_ZP=self._is_sym_zp(qz),
            SPLIT_K=split_k,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
        )
        out = partial.sum(dim=0).unsqueeze(0)
        if bias is not None:
            out = out + bias.to(torch.float32)
        if out.dtype != out_dtype:
            out = out.to(out_dtype)
        return out.reshape(*orig_shape[:-1], N)

    def _forward_splitk_small_m(
        self,
        x_2d: torch.Tensor,
        qw: torch.Tensor,
        qz: torch.Tensor,
        sc: torch.Tensor,
        bias: torch.Tensor | None,
        orig_shape,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        x_bf = x_2d if x_2d.dtype == torch.bfloat16 else x_2d.to(torch.bfloat16)
        M, K = x_bf.shape
        N = self.out_features
        dev = x_bf.device
        block_m, block_n = 16, 64
        block_k = 64 if self.group_size % 64 == 0 else 32
        num_n = triton.cdiv(N, block_n)
        num_groups = K // self.group_size
        split_k = max(2, min(4, num_groups)) if num_groups >= 2 else 1

        partial = torch.empty((split_k, M, N), device=dev, dtype=torch.float32)
        wpe_kw = {"waves_per_eu": 2} if _supports_waves_per_eu() else {}
        _w4a16_splitk_gemm_kernel[(num_n, split_k)](
            x_bf, qw, qz, sc, partial,
            M, N, K,
            x_bf.stride(0), x_bf.stride(1),
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            partial.stride(0), partial.stride(1), partial.stride(2),
            GROUP_SIZE=self.group_size,
            SYM_ZP=self._is_sym_zp(qz),
            SPLIT_K=split_k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            **wpe_kw,
        )
        out = partial.sum(dim=0)
        if bias is not None:
            out = out + bias.to(torch.float32)
        if out.dtype != out_dtype:
            out = out.to(out_dtype)
        return out.reshape(*orig_shape[:-1], N)

    def dequantize_weight(self) -> torch.Tensor:
        if self.qweight.is_cuda:
            return self._dequant_kn(self.qweight, self.qzeros, self.scales).t().contiguous()
        shifts = torch.arange(0, 32, 4, device=self.qweight.device, dtype=torch.int32)
        w = ((self.qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF).reshape(
            self.in_features, self.out_features
        )
        zp = ((((self.qzeros.unsqueeze(-1) >> shifts.view(1, 1, 8)) & 0xF) + 1) & 0xF).reshape(
            -1, self.out_features
        )
        zp_expanded = zp.repeat_interleave(self.group_size, dim=0)
        scales_expanded = self.scales.repeat_interleave(self.group_size, dim=0)
        w_bf16 = (w.to(torch.bfloat16) - zp_expanded.to(torch.bfloat16)) * scales_expanded
        return w_bf16.t().contiguous()

    def can_use_prequant(self, M: int, is_cuda: bool = True) -> bool:
        if self._is_excluded_from_w4_to_w8():
            return False
        K, N = self.in_features, self.out_features
        return (
            _ENABLE_W4A8
            and is_cuda
            and M >= 512
            and (K % 8 == 0)
            and (N % 8 == 0)
            and self.group_size in (64, 128)
            and (K % self.group_size == 0)
        )

    def get_m_pad(self, M: int) -> int | None:
        return None

    def can_fuse_epilogue(self, M: int, R: int, is_cuda: bool = True) -> bool:
        return _FUSED_LORA_EPILOGUE and self.can_use_prequant(M, is_cuda) and R <= _W4A8_LORA_EPILOGUE_MAX_RANK

    def forward_prequant_with_epilogue(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        orig_shape,
        out_dtype: torch.dtype,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
        x_bf16_for_profile: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, bool]:
        M = x_sc.shape[0]
        R = lora_h.shape[1] if lora_h is not None else 0
        if not self.can_fuse_epilogue(M, R, x_int8.is_cuda):
            return self.forward_prequant(x_int8, x_sc, orig_shape, out_dtype, x_bf16_for_profile=x_bf16_for_profile), False
        K, N = self.in_features, self.out_features
        dev = x_int8.device
        if self.qweight.device != dev:
            qw = self.qweight.to(dev, non_blocking=True)
            qz = self.qzeros.to(dev, non_blocking=True)
            sc = self.scales.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias
        eff_dtype = residual.dtype if (residual is not None and residual_scale is not None) else out_dtype
        out = self._launch_w4a8_gemm(
            x_int8, x_sc, qw, qz, sc, bias, M, N, K, eff_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
            x_bf16_for_profile=x_bf16_for_profile,
            orig_shape=orig_shape,
        )
        return out.reshape(*orig_shape, N), True

    def forward_with_epilogue(
        self,
        x: torch.Tensor,
        lora_h: torch.Tensor | None = None,
        lora_up_t: torch.Tensor | None = None,
        dora_scale: torch.Tensor | None = None,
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
        dev = x_2d.device
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        eff_dtype = residual.dtype if (residual is not None and residual_scale is not None) else out_dtype
        if self.qweight.device != dev:
            qw = self.qweight.to(dev, non_blocking=True)
            qz = self.qzeros.to(dev, non_blocking=True)
            sc = self.scales.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias
        out = self._forward_w4a8(
            x_2d, qw, qz, sc, bias, orig_shape, eff_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
        )
        return out, True

    def forward_prequant(
        self,
        x_int8: torch.Tensor,
        x_sc: torch.Tensor,
        orig_shape,
        out_dtype: torch.dtype,
        x_bf16_for_profile: torch.Tensor | None = None,
    ) -> torch.Tensor:
        M = x_sc.shape[0]
        K, N = self.in_features, self.out_features
        dev = x_int8.device
        if self.qweight.device != dev:
            qw = self.qweight.to(dev, non_blocking=True)
            qz = self.qzeros.to(dev, non_blocking=True)
            sc = self.scales.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias

        out = self._launch_w4a8_gemm(
            x_int8, x_sc, qw, qz, sc, bias, M, N, K, out_dtype,
            x_bf16_for_profile=x_bf16_for_profile,
        )
        return out.reshape(*orig_shape, N)

    def forward_situ(self, x: torch.Tensor) -> torch.Tensor:
        expected_in = 2 * self.in_features
        if x.shape[-1] != expected_in:
            raise ValueError(f"Expected last dim {expected_in} for fused situ, got {x.shape[-1]}")
        orig_shape, orig_dtype = x.shape, x.dtype
        x_2d = x.reshape(-1, expected_in)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        M = x_2d.shape[0]
        N = self.out_features
        dev = x_2d.device
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=dev, dtype=out_dtype)

        if self.can_use_prequant(M, x_2d.is_cuda):
            from .fused_ops import situ_quant_int8
            x_int8, x_sc, x_bf = situ_quant_int8(x_2d, return_bf16=_PROFILE_ACT_OUTLIERS, M_pad=None)
            return self.forward_prequant(
                x_int8, x_sc, orig_shape[:-1], out_dtype,
                x_bf16_for_profile=x_bf if _PROFILE_ACT_OUTLIERS else None,
            )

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
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            w_deq = self.dequantize_weight()
            if w_deq.device != dev:
                w_deq = w_deq.to(dev)
            b_cpu = self.bias.to(device=dev, dtype=torch.bfloat16) if self.bias is not None else None
            out = torch.nn.functional.linear(x_2d, w_deq.to(torch.bfloat16), b_cpu)
            if out.dtype != out_dtype:
                out = out.to(out_dtype)
            return out.reshape(*orig_shape[:-1], N)

        if self.qweight.device != dev:
            qw = self.qweight.to(dev, non_blocking=True)
            qz = self.qzeros.to(dev, non_blocking=True)
            sc = self.scales.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias

        if M == 1 and (K % self.group_size == 0):
            return self._forward_splitk(x_2d, qw, qz, sc, bias, orig_shape, out_dtype)

        if 2 <= M <= 16 and (K % self.group_size == 0) and K >= 4096 and N < 3072:
            return self._forward_splitk_small_m(x_2d, qw, qz, sc, bias, orig_shape, out_dtype)

        if (
            not self._is_excluded_from_w4_to_w8()
            and _ENABLE_W4A8
            and M >= 512
            and (K % 8 == 0)
            and (N % 8 == 0)
            and self.group_size in (64, 128)
            and (K % self.group_size == 0)
        ):
            return self._forward_w4a8(x_2d, qw, qz, sc, bias, orig_shape, out_dtype)

        if M >= 1024 and (K * N) <= 30_000_000 and (K % 8 == 0):
            if x_2d.dtype != torch.bfloat16:
                x_2d = x_2d.to(torch.bfloat16)
            w_kn = self._dequant_kn(qw, qz, sc)
            out = torch.addmm(bias.to(torch.bfloat16), x_2d, w_kn) if bias is not None else torch.matmul(x_2d, w_kn)
            if out.dtype != out_dtype:
                out = out.to(out_dtype)
            return out.reshape(*orig_shape[:-1], N)

        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        out = torch.empty((M, N), device=dev, dtype=out_dtype)
        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
        _w4a16_gemm_kernel[grid](
            x_2d, qw, qz, sc,
            bias if bias is not None else x_2d, out,
            M, N, K, _bucket_m(M),
            x_2d.stride(0), x_2d.stride(1), qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1), sc.stride(0), sc.stride(1),
            out.stride(0), out.stride(1),
            GROUP_SIZE=self.group_size,
            HAS_BIAS=bias is not None,
            SYM_ZP=self._is_sym_zp(qz),
            EVEN_K=(K % self.group_size == 0),
            EVEN_N=(N % 128 == 0),
        )
        return out.reshape(*orig_shape[:-1], N)
