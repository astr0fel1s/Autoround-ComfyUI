import os
import sys
import types
import torch
import triton
import triton.language as tl

# Stub minimal comfy.model_management so backends/* import cleanly standalone
if "comfy" not in sys.modules:
    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.minimum_inference_memory = lambda: 512 * 1024 * 1024
    mm_mod.get_free_memory = lambda dev: torch.cuda.mem_get_info(dev)[0]
    comfy_mod.model_management = mm_mod
    sys.modules["comfy"] = comfy_mod
    sys.modules["comfy.model_management"] = mm_mod

from backends.w4a16_triton import TritonW4A16Linear, _bucket_m, _supports_waves_per_eu
from backends.w8a8_hip import (
    HipW8A8Linear,
    _quant_row_int8_single_pass_kernel,
    _quant_row_int8_two_pass_kernel,
)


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


@triton.autotune(
    configs=_build_w4a8_configs(),
    key=["M_BUCKET", "N", "K", "GROUP_SIZE"],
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

    for k_iter in range(0, tl.cdiv(K, BLOCK_K)):
        k_start = k_iter * BLOCK_K
        cur_k = k_start + offs_k
        k_mask = cur_k < K

        a_i8 = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0).to(tl.int8)

        qw_ptrs = qw_ptr + (cur_k[:, None] // 8) * stride_qwk + offs_n[None, :] * stride_qwn
        qw = tl.load(qw_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0)
        w_int = (qw >> (((cur_k % 8) * 4)[:, None])) & 0xF

        group_idx = k_start // GROUP_SIZE
        qz = tl.load(qz_ptr + group_idx * stride_qzg + (offs_n // 8) * stride_qzn, mask=n_mask, other=0)
        zp = (((qz >> ((offs_n % 8) * 4)) & 0xF) + 1) & 0xF
        w_i8 = (w_int - zp[None, :]).to(tl.int8)

        acc_g = tl.dot(a_i8, w_i8, tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32))
        scale = tl.load(scales_ptr + group_idx * stride_sg + offs_n * stride_sn, mask=n_mask, other=0.0).to(tl.float32)
        acc_f32 += acc_g.to(tl.float32) * scale[None, :]

        a_ptrs += BLOCK_K * stride_ak

    x_sc = tl.load(x_sc_ptr + offs_m, mask=m_mask, other=1.0).to(tl.float32)
    acc_f32 = acc_f32 * x_sc[:, None]

    if HAS_BIAS:
        acc_f32 += tl.load(bias_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32)[None, :]

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc_f32.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def run_w4a8(x_2d: torch.Tensor, layer: TritonW4A16Linear) -> torch.Tensor:
    M, K = x_2d.shape
    N = layer.out_features
    dev = x_2d.device
    M_pad = max(32, triton.cdiv(M, 8) * 8) if (M <= 16 or M % 8 != 0) else M

    x_int8 = torch.empty((M_pad, K), device=dev, dtype=torch.int8)
    x_sc = torch.empty((M,), device=dev, dtype=torch.float32)

    if K <= 4096:
        block_k = max(256, triton.next_power_of_2(K))
        _quant_row_int8_single_pass_kernel[(M_pad,)](
            x_2d, x_int8, x_sc,
            M, K, x_2d.stride(0), x_int8.stride(0),
            BLOCK_K=block_k, num_warps=4,
        )
    else:
        _quant_row_int8_two_pass_kernel[(M_pad,)](
            x_2d, x_int8, x_sc,
            M, K, x_2d.stride(0), x_int8.stride(0),
            BLOCK_K=2048, num_warps=4,
        )

    out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    _w4a8_gemm_kernel[grid](
        x_int8, x_sc, layer.qweight, layer.qzeros, layer.scales,
        layer.bias if layer.bias is not None else x_2d, out,
        M, N, K, _bucket_m(M),
        x_int8.stride(0), x_int8.stride(1),
        layer.qweight.stride(0), layer.qweight.stride(1),
        layer.qzeros.stride(0), layer.qzeros.stride(1),
        layer.scales.stride(0), layer.scales.stride(1),
        out.stride(0), out.stride(1),
        GROUP_SIZE=layer.group_size, HAS_BIAS=(layer.bias is not None),
    )
    return out


def bench_fn(fn, warmup=4, iters=15):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    shapes = [
        ("Attn QKV/Proj (1824x768)", 5472, 3072, 3072),
        ("MLP Up/Gate   (1824x768)", 5472, 3072, 12288),
        ("MLP Down      (1824x768)", 5472, 12288, 3072),
        ("Text/Cond     (small M) ", 256, 3072, 3072),
    ]

    for name, M, K, N in shapes:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5

        w4a16 = TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4a16.qweight.random_(-(2**31), 2**31 - 1)
        w4a16.qzeros.fill_(0x77777777)  # sym zp = 8
        w4a16.scales.copy_(torch.randn_like(w4a16.scales) * 0.02)
        w4a16.bias.normal_(0, 0.01)

        w8a8 = HipW8A8Linear(K, N, bias=True).to(dev)
        w8a8.weight.random_(-127, 127)
        w8a8.weight_scale.copy_(torch.rand_like(w8a8.weight_scale) * 0.02)
        w8a8.bias.normal_(0, 0.01)

        ref = w4a16(x)
        out_w4a8 = run_w4a8(x, w4a16)
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out_w4a8.float().flatten(), dim=0).item()
        rel_l2 = (ref.float() - out_w4a8.float()).norm().item() / (ref.float().norm().item() + 1e-8)

        t_w4a16 = bench_fn(lambda: w4a16(x))
        t_w4a8 = bench_fn(lambda: run_w4a8(x, w4a16))
        t_w8a8 = bench_fn(lambda: w8a8(x))

        print(f"\n[{name}] M={M}, K={K}, N={N}")
        print(f"  W4A16 (current): {t_w4a16:7.2f} ms")
        print(f"  W4A8  (triton):  {t_w4a8:7.2f} ms  ({t_w4a16/t_w4a8:.2f}x) | cos={cos:.5f}, rel_L2={rel_l2:.4f}")
        print(f"  W8A8  (hipblas): {t_w8a8:7.2f} ms  ({t_w4a16/t_w8a8:.2f}x)")


if __name__ == "__main__":
    main()
