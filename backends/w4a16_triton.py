import os
import torch
import triton
import triton.language as tl
import comfy.model_management

try:
    from .w8a8_hip import _quant_row_int8_single_pass_kernel
except ImportError:
    from backends.w8a8_hip import _quant_row_int8_single_pass_kernel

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

    pruned = [
        c for c in configs
        if c.kwargs["BLOCK_K"] <= group_size
        and (group_size % c.kwargs["BLOCK_K"] == 0)
        and (group_size < 64 or c.kwargs["BLOCK_K"] >= 64)
    ]
    if m <= 32:
        small_m = [c for c in pruned if c.kwargs["BLOCK_M"] <= 32]
        if small_m:
            pruned = small_m
    else:
        large_m = [c for c in pruned if c.kwargs["BLOCK_M"] >= 32]
        if large_m:
            pruned = large_m

    return pruned or configs[:1]


def _prune_w4a8_configs(configs, named_args, **kwargs):
    values = {**named_args, **kwargs}
    group_size = values.get("GROUP_SIZE", 128)
    pruned = [
        c for c in configs
        if c.kwargs["BLOCK_K"] <= group_size
        and (group_size % c.kwargs["BLOCK_K"] == 0)
    ]
    return pruned or configs[:1]


@triton.autotune(
    configs=_build_w4a16_configs(),
    key=["M_BUCKET", "N", "K", "GROUP_SIZE"],
    prune_configs_by={"early_config_prune": _prune_w4a16_configs},
)
@triton.jit
def _w4a16_gemm_kernel(
    a_ptr, qw_ptr, qz_ptr, scales_ptr, bias_ptr, c_ptr,
    M, N, K, M_BUCKET,
    stride_am, stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_cm, stride_cn,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr,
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
    key=["M_BUCKET", "N", "K", "GROUP_SIZE"],
    prune_configs_by={"early_config_prune": _prune_w4a8_configs},
)
@triton.jit
def _w4a8_gemm_kernel(
    a_ptr, x_sc_ptr, qw_ptr, qz_ptr, scales_ptr, bias_ptr, c_ptr,
    M, N, K, M_BUCKET,
    stride_am, stride_ak, stride_qwk, stride_qwn,
    stride_qzg, stride_qzn, stride_sg, stride_sn,
    stride_cm, stride_cn,
    GROUP_SIZE: tl.constexpr, HAS_BIAS: tl.constexpr,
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

    acc_f32 = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for group_idx in range(0, tl.cdiv(K, GROUP_SIZE)):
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
            w_i8 = (w_int - zp[None, :]).to(tl.int8)

            acc_g = tl.dot(a_i8, w_i8, acc_g)
            a_ptrs += BLOCK_K * stride_ak

        scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc_f32 += acc_g.to(tl.float32) * scale[None, :]

    x_sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=1.0).to(tl.float32)
    acc_f32 = acc_f32 * x_sc[:, None]

    if HAS_BIAS:
        acc_f32 += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc_f32.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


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
    qz = tl.load(qz_ptr + group_idx[:, None] * stride_qzg + (offs_n[None, :] // 8) * stride_qzn, mask=mask, other=0)
    zp = (((qz >> ((offs_n[None, :] % 8) * 4)) & 0xF) + 1) & 0xF

    for bit_idx in tl.static_range(8):
        w_int = (qw >> (bit_idx * 4)) & 0xF
        w_bf = (w_int - zp).to(tl.bfloat16) * sc
        offs_k = offs_k8 * 8 + bit_idx
        tl.store(
            out_ptr + offs_k[:, None] * stride_ok + offs_n[None, :] * stride_on,
            w_bf,
            mask=(offs_k[:, None] < K) & n_mask[None, :],
        )


class TritonW4A16Linear(torch.nn.Module):
    """Layer W4A16 Triton autotuned (+ hybrid W4A8 v2 / dequant+rocBLAS) compatibile con AutoRound."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.zeros((in_features // 8, out_features), dtype=torch.int32))
        self.register_buffer("qzeros", torch.zeros((in_features // group_size, out_features // 8), dtype=torch.int32))
        self.register_buffer("scales", torch.zeros((in_features // group_size, out_features), dtype=torch.bfloat16))
        if bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=torch.bfloat16))
        else:
            self.bias = None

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
    ) -> torch.Tensor:
        M, K = x_2d.shape
        N = self.out_features
        dev = x_2d.device
        M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M

        x_int8 = torch.empty((M_pad, K), device=dev, dtype=torch.int8)
        x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

        block_k = max(256, triton.next_power_of_2(K))
        _quant_row_int8_single_pass_kernel[(M_pad,)](
            x_2d, x_int8, x_sc,
            M, K, x_2d.stride(0), x_int8.stride(0),
            BLOCK_K=block_k,
            num_warps=4 if K <= 4096 else 8,
        )

        out = torch.empty((M, N), device=dev, dtype=out_dtype)
        grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
        _w4a8_gemm_kernel[grid](
            x_int8, x_sc, qw, qz, sc,
            bias if bias is not None else x_2d, out,
            M, N, K, _bucket_m(M),
            x_int8.stride(0), x_int8.stride(1),
            qw.stride(0), qw.stride(1),
            qz.stride(0), qz.stride(1),
            sc.stride(0), sc.stride(1),
            out.stride(0), out.stride(1),
            GROUP_SIZE=self.group_size,
            HAS_BIAS=(bias is not None),
        )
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
            headroom = max(512 * 1024 * 1024, comfy.model_management.minimum_inference_memory())
            needed_bytes = (
                self.qweight.numel() * self.qweight.element_size()
                + self.qzeros.numel() * self.qzeros.element_size()
                + self.scales.numel() * self.scales.element_size()
                + headroom
            )
            if comfy.model_management.get_free_memory(dev) > needed_bytes:
                self.to(dev)
                qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias
            else:
                qw = self.qweight.to(dev, non_blocking=True)
                qz = self.qzeros.to(dev, non_blocking=True)
                sc = self.scales.to(dev, non_blocking=True)
                bias = self.bias.to(dev, non_blocking=True) if self.bias is not None else None
        else:
            qw, qz, sc, bias = self.qweight, self.qzeros, self.scales, self.bias

        if (
            _ENABLE_W4A8
            and x_2d.is_cuda
            and M >= 1024
            and K <= 8192
            and (K % 8 == 0)
            and (N % 8 == 0)
            and self.group_size in (64, 128)
            and (K % self.group_size == 0)
        ):
            return self._forward_w4a8(x_2d, qw, qz, sc, bias, orig_shape, out_dtype)

        if x_2d.is_cuda and M >= 1024 and (K * N) <= 30_000_000 and (K % 8 == 0):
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
            GROUP_SIZE=self.group_size, HAS_BIAS=bias is not None,
        )
        return out.reshape(*orig_shape[:-1], N)
