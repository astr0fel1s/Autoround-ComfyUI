import os
import sys
import time
import types
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

if "comfy" not in sys.modules:
    sys.modules["comfy"] = types.ModuleType("comfy")

from backends.w4a16_triton import TritonW4A16Linear
from backends.w8a8_hip import HipW8A8Linear


def bench_fn(fn, warmup=3, iters=10):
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


def _metrics(ref: torch.Tensor, got: torch.Tensor, M: int, K: int, N: int, ms: float, w_bytes_per_elem: float):
    tflops = (2.0 * M * N * K) / (ms * 1e9)
    bw_gbs = (K * N * w_bytes_per_elem + M * K * 2.0 + M * N * 2.0) / (ms * 1e6)
    diff = (ref.float() - got.float()).abs()
    max_err = diff.max().item()
    cos = F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item()
    return tflops, bw_gbs, max_err, cos


def _make_w4(K: int, N: int, dev: torch.device, sym_zp: bool = True, group_size: int = 128):
    w4 = TritonW4A16Linear(K, N, group_size=group_size, bias=True).to(dev)
    w4.qweight.random_(-(2**31), 2**31 - 1)
    if sym_zp:
        w4.qzeros.fill_(0x77777777)
    else:
        w4.qzeros.random_(-(2**31), 2**31 - 1)
    w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
    w4.bias.normal_(0, 0.01)
    return w4


def _make_w8(K: int, N: int, dev: torch.device):
    w8 = HipW8A8Linear(K, N, bias=True).to(dev)
    w8.weight.random_(-127, 127)
    w8.weight_scale.copy_(torch.rand_like(w8.weight_scale) * 0.02)
    w8.bias.normal_(0, 0.01)
    return w8


def _situ_eager(x: torch.Tensor) -> torch.Tensor:
    hidden, gate = x.chunk(2, dim=-1)
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(dev)}", flush=True)

    shapes = [
        ("Small-M Decode", 1, 3072, 3072),
        ("Small-M Decode", 4, 3072, 3072),
        ("Small-M Decode", 16, 3072, 3072),
        ("Small-M Large-N", 1, 6144, 16384),
        ("Anima adaLN", 1, 2048, 6144),
        ("Cond / Text", 256, 3072, 3072),
        ("DiT Medium", 1024, 3072, 3072),
        ("Anima SpatialC", 2048, 2048, 8192),
        ("Anima MLP Up", 4096, 2048, 8192),
        ("Anima MLP Down", 4096, 8192, 2048),
        ("Krea2 Attn Q/O", 4000, 6144, 6144),
        ("MOSS FFN Down", 4096, 8192, 3072),
        ("Large MLP Down", 4096, 12288, 3072),
    ]

    print("\n=== Main Shape Sweep (SYM_ZP=True) ===", flush=True)
    for tag, M, K, N in shapes:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
        w4 = _make_w4(K, N, dev, sym_zp=True)
        w8 = _make_w8(K, N, dev)

        ref_w4 = F.linear(x, w4.dequantize_weight(), w4.bias)
        ref_w8 = F.linear(x, w8.dequantize_weight(), w8.bias)

        out_w4 = w4(x)
        out_w8 = w8(x)

        iters = 15 if M <= 256 else 6
        t_w4 = bench_fn(lambda: w4(x), iters=iters)
        t_w8 = bench_fn(lambda: w8(x), iters=iters)

        tf4, bw4, err4, cos4 = _metrics(ref_w4, out_w4, M, K, N, t_w4, 0.5)
        tf8, bw8, err8, cos8 = _metrics(ref_w8, out_w8, M, K, N, t_w8, 1.0)
        print(f"[{tag:16s}] M={M:4d}, K={K:5d}, N={N:5d}", flush=True)
        print(f"  W4: {t_w4:7.3f} ms | {tf4:6.2f} TFLOPS | {bw4:6.1f} GB/s | max_err={err4:.4f} | cos={cos4:.5f}", flush=True)
        print(f"  W8: {t_w8:7.3f} ms | {tf8:6.2f} TFLOPS | {bw8:6.1f} GB/s | max_err={err8:.4f} | cos={cos8:.5f}", flush=True)
        del x, w4, w8, ref_w4, ref_w8, out_w4, out_w8
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        time.sleep(0.05)

    print("\n=== SYM_ZP=True vs SYM_ZP=False ===", flush=True)
    for M, K, N in [(256, 3072, 3072), (4000, 6144, 6144)]:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
        w4_sym = _make_w4(K, N, dev, sym_zp=True)
        w4_asym = _make_w4(K, N, dev, sym_zp=False)
        t_sym = bench_fn(lambda: w4_sym(x), iters=8)
        t_asym = bench_fn(lambda: w4_asym(x), iters=8)
        print(f"M={M:4d}, K={K:4d}, N={N:4d} -> SYM={t_sym:7.3f} ms | ASYM={t_asym:7.3f} ms ({t_asym / t_sym:.2f}x)", flush=True)
        del x, w4_sym, w4_asym
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        time.sleep(0.05)

    print("\n=== MOSS situ -> Linear (M=4096, K=8192, N=3072) ===", flush=True)
    M, K, N = 4096, 8192, 3072
    x_2k = torch.randn((M, 2 * K), device=dev, dtype=torch.bfloat16) * 0.5
    w8_situ = _make_w8(K, N, dev)
    w4_situ = _make_w4(K, N, dev, sym_zp=True)

    ref_act = _situ_eager(x_2k)
    ref_w8_out = F.linear(ref_act, w8_situ.dequantize_weight(), w8_situ.bias)
    ref_w4_out = F.linear(ref_act, w4_situ.dequantize_weight(), w4_situ.bias)
    del ref_act

    t_w8_eager = bench_fn(lambda: w8_situ(_situ_eager(x_2k)), iters=6)
    t_w4_eager = bench_fn(lambda: w4_situ(_situ_eager(x_2k)), iters=6)
    print(f"  W8 eager situ + forward: {t_w8_eager:7.3f} ms", flush=True)
    if hasattr(w8_situ, "forward_situ"):
        out_w8_fused = w8_situ.forward_situ(x_2k)
        t_w8_fused = bench_fn(lambda: w8_situ.forward_situ(x_2k), iters=6)
        _, _, err, cos = _metrics(ref_w8_out, out_w8_fused, M, K, N, t_w8_fused, 1.0)
        print(f"  W8 fused forward_situ:   {t_w8_fused:7.3f} ms ({t_w8_eager / t_w8_fused:.2f}x) | max_err={err:.4f} | cos={cos:.5f}", flush=True)
        del out_w8_fused

    print(f"  W4 eager situ + forward: {t_w4_eager:7.3f} ms", flush=True)
    if hasattr(w4_situ, "forward_situ"):
        out_w4_fused = w4_situ.forward_situ(x_2k)
        t_w4_fused = bench_fn(lambda: w4_situ.forward_situ(x_2k), iters=6)
        _, _, err, cos = _metrics(ref_w4_out, out_w4_fused, M, K, N, t_w4_fused, 0.5)
        print(f"  W4 fused forward_situ:   {t_w4_fused:7.3f} ms ({t_w4_eager / t_w4_fused:.2f}x) | max_err={err:.4f} | cos={cos:.5f}", flush=True)
        del out_w4_fused

    del x_2k, w8_situ, w4_situ, ref_w8_out, ref_w4_out
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
