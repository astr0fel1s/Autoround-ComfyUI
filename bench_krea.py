import os
import sys
import types

os.environ["AUTOROUND_W4A8"] = "0"

import torch

if "comfy" not in sys.modules:
    comfy_mod = types.ModuleType("comfy")
    mm_mod = types.ModuleType("comfy.model_management")
    mm_mod.minimum_inference_memory = lambda: 512 * 1024 * 1024
    mm_mod.get_free_memory = lambda dev: torch.cuda.mem_get_info(dev)[0]
    comfy_mod.model_management = mm_mod
    sys.modules["comfy"] = comfy_mod
    sys.modules["comfy.model_management"] = mm_mod

from backends.w4a16_triton import TritonW4A16Linear


def bench_fn(fn, warmup=4, iters=12):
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
        ("Krea2 Attn Q/O/Gate (6144->6144)",  4000, 6144, 6144),
        ("Krea2 Attn K/V      (6144->1536)",  4000, 6144, 1536),
        ("Krea2 MLP Up/Gate   (6144->16384)", 4000, 6144, 16384),
    ]

    for name, M, K, N in shapes:
        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
        layer = TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        layer.qweight.random_(-(2**31), 2**31 - 1)
        layer.qzeros.fill_(0x77777777)
        layer.scales.copy_(torch.randn_like(layer.scales) * 0.02)
        layer.bias.normal_(0, 0.01)

        ref = layer(x)
        out_v2 = layer._forward_w4a8(
            x, layer.qweight, layer.qzeros, layer.scales, layer.bias, x.shape, torch.bfloat16
        )
        cos = torch.nn.functional.cosine_similarity(ref.float().flatten(), out_v2.float().flatten(), dim=0).item()

        t_w4a16 = bench_fn(lambda: layer(x))
        t_w4a8 = bench_fn(
            lambda: layer._forward_w4a8(
                x, layer.qweight, layer.qzeros, layer.scales, layer.bias, x.shape, torch.bfloat16
            )
        )

        print(f"\n[{name}] M={M}, K={K}, N={N}")
        print(f"  W4A16:   {t_w4a16:7.2f} ms")
        print(f"  W4A8 v2: {t_w4a8:7.2f} ms  ({t_w4a16/t_w4a8:.2f}x) | cos={cos:.5f}")


if __name__ == "__main__":
    main()
