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

try:
    from .w8a8_hip import (
        _FUSED_LORA_EPILOGUE,
        _apply_residual_torch,
        _prepare_residual_gate,
        _quant_row_int8_single_pass_kernel,
        _quant_row_int8_two_pass_kernel,
        _select_block_r,
        quantize_situ_int8,
    )
except ImportError:
    from backends.w8a8_hip import (
        _FUSED_LORA_EPILOGUE,
        _apply_residual_torch,
        _prepare_residual_gate,
        _quant_row_int8_single_pass_kernel,
        _quant_row_int8_two_pass_kernel,
        _select_block_r,
        quantize_situ_int8,
    )

_W4A8_LORA_EPILOGUE_MAX_RANK = 128

_ENABLE_W4A8 = os.environ.get("AUTOROUND_W4A8", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _supports_waves_per_eu() -> bool:
    if getattr(torch.version, "hip", None) is None:
        return False
    try:
        from triton.backends.amd.compiler import HIPOptions
        return "waves_per_eu" in getattr(HIPOptions, "__dataclass_fields__", {})
    except Exception:
        return False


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
        (32, 64, 64, 4, 1, [0, 2]),
        (64, 64, 64, 4, 1, [0, 2, 4]),
        (64, 64, 128, 4, 1, [0, 2]),
        (64, 128, 64, 4, 1, [0, 2]),
        (64, 128, 128, 8, 1, [0, 2]),
        (128, 64, 64, 4, 1, [0, 2]),
        (128, 64, 64, 8, 1, [0, 2]),
        (128, 64, 128, 8, 1, [0, 2]),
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
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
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

    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    n_mask = offs_n < N
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_iter in range(0, tl.cdiv(K, BLOCK_K)):
        k_start = k_iter * BLOCK_K
        cur_k = k_start + offs_k
        k_mask = cur_k < K

        a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
        qw_ptrs = qw_ptr + (cur_k[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn
        qw = tl.load(qw_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        w_int = (qw >> (((cur_k % 8) * 4)[:, None])) & 0xF

        group_idx = k_start // GROUP_SIZE
        scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0)
        if SYM_ZP:
            w = (w_int - 8).to(tl.bfloat16) * scale.to(tl.bfloat16)[None, :]
        else:
            qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
            zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF
            w = (w_int - zp[None, :]).to(tl.bfloat16) * scale.to(tl.bfloat16)[None, :]
        acc = tl.dot(a, w, acc)
        a_ptrs += BLOCK_K * stride_ak

    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=_build_w4a8_configs(),
    key=["M_BUCKET", "N", "K", "GROUP_SIZE", "SYM_ZP", "HAS_LORA", "BLOCK_R"],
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
            cur_k = k_start + offs_k
            k_mask = cur_k < K

            a_i8 = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0).to(tl.int8)
            qw_ptrs = qw_ptr + (cur_k[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn
            qw = tl.load(qw_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
            w_int = (qw >> (((cur_k % 8) * 4)[:, None])) & 0xF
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
                cur_k = group_idx * GROUP_SIZE + sub * BLOCK_K + offs_k
                k_mask = cur_k < K
                a_k = tl.load(a_ptr + cur_k * stride_ak, mask=k_mask, other=0.0).to(tl.float32)
                qw_ptrs = qw_ptr + (cur_k[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn
                qw = tl.load(qw_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
                w_int = (qw >> (((cur_k % 8) * 4)[:, None])) & 0xF
                if SYM_ZP:
                    w_f = (w_int - 8).to(tl.float32) * scale[None, :]
                else:
                    w_f = (w_int - zp[None, :]).to(tl.float32) * scale[None, :]
                acc_vec += tl.sum(a_k[:, None] * w_f, axis=0)

    p_ptrs = partial_ptr + pid_k * stride_ps + offs_n * stride_pn
    tl.store(p_ptrs, acc_vec, mask=n_mask)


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

    def _is_sym_zp(self, qz: torch.Tensor) -> bool:
        if qz is None:
            return True
        ptr = qz.data_ptr()
        if self._sym_zp_cache is not None and self._sym_zp_cache[0] == ptr:
            return self._sym_zp_cache[1]
        is_sym = bool((qz == 0x77777777).all().item())
        self._sym_zp_cache = (ptr, is_sym)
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
        block_r: int | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> torch.Tensor:
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        M, K = x_2d.shape
        N = self.out_features
        dev = x_2d.device

        x_int8 = torch.empty((M, K), device=dev, dtype=torch.int8)
        x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

        if K <= 8192:
            block_k = max(256, triton.next_power_of_2(K))
            _quant_row_int8_single_pass_kernel[(M,)](
                x_2d, x_int8, x_sc,
                M, K, x_2d.stride(0), x_int8.stride(0),
                BLOCK_K=block_k,
                num_warps=4 if K <= 4096 else 8,
            )
        else:
            _quant_row_int8_two_pass_kernel[(M,)](
                x_2d, x_int8, x_sc,
                M, K, x_2d.stride(0), x_int8.stride(0),
                BLOCK_K=2048,
                num_warps=4,
            )

        out = self._launch_w4a8_gemm(
            x_int8, x_sc, qw, qz, sc, bias, M, N, K, out_dtype,
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale, block_r=block_r,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
        )
        return out.reshape(*orig_shape[:-1], N)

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
        block_r: int | None = None,
        residual: torch.Tensor | None = None,
        residual_scale=None,
        residual_inplace: bool = False,
    ) -> torch.Tensor:
        dev = x_int8.device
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
            BLOCK_R=br,
        )
        if has_residual and not fuse_res:
            return _apply_residual_torch(
                out.reshape(residual.shape), residual, residual_scale, residual_inplace
            ).reshape(M, N)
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
        block_k = 32 if self.group_size == 32 else 64
        num_n = triton.cdiv(N, block_n)
        num_groups = K // self.group_size
        split_k = min(num_groups, max(1, (48 + num_n - 1) // num_n), 8)
        if split_k < 2 and num_groups >= 4 and num_n < 48:
            split_k = min(4, num_groups)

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
        K, N = self.in_features, self.out_features
        return (
            _ENABLE_W4A8
            and is_cuda
            and M >= 1024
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
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale, block_r=block_r,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
        )
        return out.reshape(*orig_shape, N), True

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
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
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
            lora_h=lora_h, lora_up_t=lora_up_t, dora_scale=dora_scale, block_r=block_r,
            residual=residual, residual_scale=residual_scale, residual_inplace=residual_inplace,
        )
        return out, True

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
        if self.qweight.device != dev:
            qw = self.qweight.to(dev, non_blocking=True)
            qz = self.qzeros.to(dev, non_blocking=True)
            sc = self.scales.to(dev, non_blocking=True)
            bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias

        out = self._launch_w4a8_gemm(x_int8, x_sc, qw, qz, sc, bias, M, N, K, out_dtype)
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
            x_int8, x_sc, _ = situ_quant_int8(x_2d, return_bf16=False, M_pad=None)
            return self.forward_prequant(x_int8, x_sc, orig_shape[:-1], out_dtype)

        hidden, gate = x_2d.chunk(2, dim=-1)
        act = (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))
        return self.forward(act).reshape(*orig_shape[:-1], N)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape, orig_dtype = x.shape, x.dtype
        x_2d = x.reshape(-1, self.in_features)
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        dev = x_2d.device

        M, K = x_2d.shape
        N = self.out_features
        out_dtype = orig_dtype if orig_dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
        if M == 0:
            return torch.empty((*orig_shape[:-1], N), device=dev, dtype=out_dtype)

        if not x_2d.is_cuda:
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

        if (
            _ENABLE_W4A8
            and M >= 1024
            and (K % 8 == 0)
            and (N % 8 == 0)
            and self.group_size in (64, 128)
            and (K % self.group_size == 0)
        ):
            return self._forward_w4a8(x_2d, qw, qz, sc, bias, orig_shape, out_dtype)

        if M >= 1024 and (K * N) <= 30_000_000 and (K % 8 == 0):
            w_kn = self._dequant_kn(qw, qz, sc)
            out = torch.addmm(bias, x_2d, w_kn) if bias is not None else torch.matmul(x_2d, w_kn)
            if out.dtype != out_dtype:
                out = out.to(out_dtype)
            return out.reshape(*orig_shape[:-1], N)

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
        )
        return out.reshape(*orig_shape[:-1], N)
