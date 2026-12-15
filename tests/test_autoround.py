import importlib
import os
import sys
import types
import unittest
from unittest import mock
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CUSTOM_NODES_DIR = os.path.dirname(_REPO_ROOT)
_COMFY_ROOT = os.path.dirname(_CUSTOM_NODES_DIR)
_PKG_NAME = os.path.basename(_REPO_ROOT)

for _p in (_COMFY_ROOT, _CUSTOM_NODES_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

if "folder_paths" not in sys.modules:
    _fp = types.ModuleType("folder_paths")
    _fp.get_filename_list = lambda *_a, **_kw: []
    _fp.get_folder_paths = lambda *_a, **_kw: []
    _fp.get_full_path_or_raise = lambda *_a, **_kw: ""
    _fp.get_output_directory = lambda: "/tmp"
    _fp.get_input_directory = lambda: "/tmp"
    _fp.get_save_image_path = lambda prefix, out_dir, w=0, h=0: (out_dir, prefix, 1, "", prefix)
    _fp.get_annotated_filepath = lambda x: x
    _fp.exists_annotated_filepath = lambda x: False
    sys.modules["folder_paths"] = _fp

if "comfy.cli_args" not in sys.modules:
    try:
        import comfy.cli_args  # noqa: F401
    except Exception:
        _cli = types.ModuleType("comfy.cli_args")
        _cli.args = SimpleNamespace(disable_metadata=False)
        sys.modules["comfy.cli_args"] = _cli

import comfy.lora
import comfy.model_management
import comfy.model_sampling
import comfy.patcher_extension
import comfy.utils
import comfy.weight_adapter

pkg = importlib.import_module(_PKG_NAME)
w4_mod = importlib.import_module(f"{_PKG_NAME}.backends.w4a16_triton")
w8_mod = importlib.import_module(f"{_PKG_NAME}.backends.w8a8_hip")
patcher_mod = importlib.import_module(f"{_PKG_NAME}.patcher")
loader_mod = importlib.import_module(f"{_PKG_NAME}.loader")
quirks_mod = importlib.import_module(f"{_PKG_NAME}.quirks")
encoder_mod = importlib.import_module(f"{_PKG_NAME}.encoder")
nag_common = importlib.import_module(f"{_PKG_NAME}.nag.common")
nag_anima = importlib.import_module(f"{_PKG_NAME}.nag.anima")
nag_krea2 = importlib.import_module(f"{_PKG_NAME}.nag.krea2")
nag_moss = importlib.import_module(f"{_PKG_NAME}.nag.moss")
samtok_init = importlib.import_module(f"{_PKG_NAME}.samtok")
samtok_codec = importlib.import_module(f"{_PKG_NAME}.samtok.codec")
samtok_vlm = importlib.import_module(f"{_PKG_NAME}.samtok.vlm")
samtok_xattn = importlib.import_module(f"{_PKG_NAME}.samtok.regional_xattn")
q35_triton = importlib.import_module(f"{_PKG_NAME}.backends.qwen35_triton")
spatial_init = importlib.import_module(f"{_PKG_NAME}.spatial_cache")
spatial_anima = importlib.import_module(f"{_PKG_NAME}.spatial_cache.anima")
spatial_common = importlib.import_module(f"{_PKG_NAME}.spatial_cache.common")
spatial_moss = importlib.import_module(f"{_PKG_NAME}.spatial_cache.moss")
spatial_krea2 = importlib.import_module(f"{_PKG_NAME}.spatial_cache.krea2")
block_patch_mod = importlib.import_module(f"{_PKG_NAME}.block_patch")
higs_mod = importlib.import_module(f"{_PKG_NAME}.guidance.higs")
dype_mod = importlib.import_module(f"{_PKG_NAME}.guidance.dype")
cfg_cache_mod = importlib.import_module(f"{_PKG_NAME}.guidance.cfg_cache")
seedvr_mod = importlib.import_module(f"{_PKG_NAME}.seedvr2d")
dmd2_mod = importlib.import_module(f"{_PKG_NAME}.samplers.dmd2")
foveated_mod = importlib.import_module(f"{_PKG_NAME}.samplers.foveated")
noise_mod = importlib.import_module(f"{_PKG_NAME}.samplers.noise")


def _make_dummy_config(block_k, block_m=64):
    return SimpleNamespace(kwargs={"BLOCK_K": block_k, "BLOCK_M": block_m})


class TestBackends(unittest.TestCase):
    def test_prune_w4a16_configs_all_valid_group_sizes(self):
        configs = [
            _make_dummy_config(32, 32),
            _make_dummy_config(64, 64),
            _make_dummy_config(128, 64),
        ]
        for gs in (32, 64, 96, 128, 160):
            pruned = w4_mod._prune_w4a16_configs(configs, {"GROUP_SIZE": gs, "M_BUCKET": 64})
            self.assertTrue(len(pruned) > 0)
            for c in pruned:
                bk = c.kwargs["BLOCK_K"]
                self.assertLessEqual(bk, gs)
                self.assertEqual(gs % bk, 0)

        with self.assertRaises(ValueError):
            w4_mod._prune_w4a16_configs(configs, {"GROUP_SIZE": 48, "M_BUCKET": 64})

    def test_prune_w4a8_configs_raises_on_invalid_group_size(self):
        configs = [_make_dummy_config(64, 64), _make_dummy_config(128, 64)]
        with self.assertRaises(ValueError):
            w4_mod._prune_w4a8_configs(configs, {"GROUP_SIZE": 32})

    def test_w4a16_empty_init_and_zero_batch(self):
        empty = w4_mod.TritonW4A16Linear(64, 32, group_size=32, bias=True, empty_init=True)
        self.assertIsNone(empty.qweight)
        self.assertIsNone(empty.qzeros)
        self.assertIsNone(empty.scales)
        self.assertIsNone(empty.bias)

        layer = w4_mod.TritonW4A16Linear(64, 32, group_size=32, bias=True)
        x0 = torch.empty((0, 64), dtype=torch.bfloat16)
        out0 = layer(x0)
        self.assertEqual(out0.shape, (0, 32))

        w8_meta = w8_mod.HipW8A8Linear(64, 32, bias=True, empty_init=True)
        self.assertTrue(w8_meta.weight.is_meta)
        self.assertTrue(w8_meta.weight_scale.is_meta)
        self.assertTrue(w8_meta.bias.is_meta)
        w8_real = w8_mod.HipW8A8Linear(64, 32, bias=False)
        self.assertEqual(w8_real(x0).shape, (0, 32))

    def test_requantize_round_trip_w4_and_w8(self):
        torch.manual_seed(0)
        w = torch.randn((32, 64), dtype=torch.float32) * 0.2

        w4 = w4_mod.TritonW4A16Linear(64, 32, group_size=32, bias=False)
        patcher_mod._re_quantize_qlinear(w4, w)
        w4_deq = w4.dequantize_weight().float()
        cos4 = F.cosine_similarity(w.flatten(), w4_deq.flatten(), dim=0).item()
        self.assertGreater(cos4, 0.99)

        w8 = w8_mod.HipW8A8Linear(64, 32, bias=False)
        patcher_mod._re_quantize_qlinear(w8, w)
        w8_deq = w8.dequantize_weight().float()
        cos8 = F.cosine_similarity(w.flatten(), w8_deq.flatten(), dim=0).item()
        self.assertGreater(cos8, 0.999)

        # Per-tensor (1,) weight_scale re-quantization
        w8_scalar = w8_mod.HipW8A8Linear(64, 32, bias=False)
        w8_scalar.weight_scale = torch.nn.Buffer(torch.ones((1,), dtype=torch.float32))
        patcher_mod._re_quantize_qlinear(w8_scalar, w)
        self.assertEqual(w8_scalar.weight_scale.shape, (1,))
        cos8_s = F.cosine_similarity(w.flatten(), w8_scalar.dequantize_weight().float().flatten(), dim=0).item()
        self.assertGreater(cos8_s, 0.99)

        x = torch.randn((4, 64), dtype=torch.bfloat16)
        y_w4 = w4(x)
        y_w8 = w8(x)
        self.assertEqual(y_w4.shape, (4, 32))
        self.assertEqual(y_w8.shape, (4, 32))
        x0 = torch.empty((0, 64), dtype=torch.bfloat16)
        self.assertEqual(w8(x0).shape, (0, 32))

    def test_sym_zp_cache_invalidation(self):
        w4 = w4_mod.TritonW4A16Linear(64, 32, group_size=32, bias=False)
        w4.qzeros.fill_(0x77777777)
        self.assertTrue(w4._is_sym_zp(w4.qzeros))
        # In-place mutation without invalidate_caches keeps old ptr; invalidate_caches refreshes
        w4.qzeros.fill_(0x12345678)
        w4.invalidate_caches()
        self.assertFalse(w4._is_sym_zp(w4.qzeros))

        ar = patcher_mod.AutoRoundLinear(w4)
        ar._backup_quant_state()
        w = torch.randn((32, 64), dtype=torch.float32) * 0.2
        patcher_mod._re_quantize_qlinear(w4, w)
        ar.restore_quant_state()
        self.assertIsNone(w4._sym_zp_cache)

    def test_w4_metadata_caches_ignore_buffer_copies(self):
        w4 = w4_mod.TritonW4A16Linear(128, 32, group_size=32, bias=False)
        w4.scales.copy_(torch.rand_like(w4.scales) + 0.5)
        w4.qzeros.fill_(0x77777777)
        self.assertTrue(w4._is_sym_zp(w4.qzeros))
        sym_key = w4._sym_zp_cache[0]
        self.assertTrue(w4._is_sym_zp(w4.qzeros.clone()))
        self.assertEqual(w4._sym_zp_cache[0], sym_key)
        w4.qzeros.fill_(0x12345678)
        self.assertFalse(w4._is_sym_zp(w4.qzeros.clone()))

        self.assertTrue(w4._is_w4_to_w8_safe(w4.scales))
        safe_key = w4._w4_to_w8_safe_cache[0]
        self.assertTrue(w4._is_w4_to_w8_safe(w4.scales.clone()))
        self.assertEqual(w4._w4_to_w8_safe_cache[0], safe_key)

    def test_lora_down_cpu_fallback_without_bf16_input(self):
        torch.manual_seed(0)
        w8 = w8_mod.HipW8A8Linear(64, 32, bias=False)
        patcher_mod._re_quantize_qlinear(w8, torch.randn((32, 64)) * 0.2)
        ar = patcher_mod.AutoRoundLinear(w8)
        ar.patches = [(torch.randn((32, 4), dtype=torch.bfloat16) * 0.1, torch.randn((4, 64), dtype=torch.bfloat16) * 0.1, 4.0, 1.0)]
        ar.merge_patches()
        x_i8 = torch.randint(-127, 128, (5, 64), dtype=torch.int8)
        x_sc = torch.rand((5,), dtype=torch.float32) * 0.01 + 0.001
        x_bf = x_i8.to(torch.bfloat16) * x_sc.to(torch.bfloat16).view(-1, 1)
        lora_h, up_t, _ = ar._prepare_epilogue_args(None, torch.device("cpu"), x_int8=x_i8, x_sc=x_sc)
        ref_h, _, _ = ar._prepare_epilogue_args(x_bf, torch.device("cpu"))
        self.assertTrue(torch.allclose(lora_h.float(), ref_h.float(), atol=2e-2, rtol=2e-2))
        out = torch.zeros((5, 32), dtype=torch.bfloat16)
        out = ar._apply_runtime_adapters(out, None, x_int8=x_i8, x_sc=x_sc)
        self.assertTrue(torch.allclose(out.float(), (ref_h @ up_t).float(), atol=2e-2, rtol=2e-2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_w4_splitk_group96_and_fp32_bias_addmm(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        w4 = w4_mod.TritonW4A16Linear(192, 64, group_size=96, bias=False).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.random_(-(2**31), 2**31 - 1)
        w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
        x = torch.randn((1, 192), device=dev, dtype=torch.bfloat16)
        ref = F.linear(x.float(), w4.dequantize_weight().float())
        got = w4(x)
        self.assertGreater(F.cosine_similarity(ref.flatten(), got.float().flatten(), dim=0).item(), 0.999)

        w4 = w4_mod.TritonW4A16Linear(256, 128, group_size=128, bias=True).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.random_(-(2**31), 2**31 - 1)
        w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
        w4.bias = torch.randn((128,), device=dev, dtype=torch.float32)
        w4.force_w4a16 = True
        x = torch.randn((1024, 256), device=dev, dtype=torch.bfloat16)
        ref = F.linear(x.float(), w4.dequantize_weight().float(), w4.bias)
        got = w4(x)
        self.assertGreater(F.cosine_similarity(ref.flatten(), got.float().flatten(), dim=0).item(), 0.999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_residual_scalar_tensor_gate_and_broadcast_residual(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        w8 = w8_mod.HipW8A8Linear(64, 32, bias=False).to(dev)
        patcher_mod._re_quantize_qlinear(w8, torch.randn((32, 64), device=dev) * 0.2)
        w4 = w4_mod.TritonW4A16Linear(256, 128, group_size=128, bias=False).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.fill_(0x77777777)
        w4.scales.copy_(torch.randn_like(w4.scales).abs() * 0.02 + 0.01)
        for layer, M, K, N in ((w8, 4, 64, 32), (w4, 1024, 256, 128)):
            x = torch.randn((M, K), device=dev, dtype=torch.bfloat16)
            base = layer(x).float()
            gate = torch.tensor(0.5, device=dev, dtype=torch.bfloat16)
            res = torch.randn((M, N), device=dev, dtype=torch.bfloat16)
            expected = res.float() + 0.5 * base
            got, applied = layer.forward_with_epilogue(x, residual=res, residual_scale=gate, residual_inplace=True)
            self.assertTrue(applied)
            self.assertTrue(torch.allclose(got.float(), expected, atol=5e-2, rtol=5e-2))

            res_b = torch.randn((1, N), device=dev, dtype=torch.bfloat16)
            expected = res_b.float() + 0.5 * base
            got, applied = layer.forward_with_epilogue(x, residual=res_b, residual_scale=gate, residual_inplace=True)
            self.assertTrue(applied)
            self.assertTrue(torch.allclose(got.float(), expected, atol=5e-2, rtol=5e-2))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_w4_splitk_small_m(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        for sym_zp in (True, False):
            for has_bias in (True, False):
                w4 = w4_mod.TritonW4A16Linear(4096, 2048, group_size=128, bias=has_bias).to(dev)
                w4.qweight.random_(-(2**31), 2**31 - 1)
                if sym_zp:
                    w4.qzeros.fill_(0x77777777)
                else:
                    w4.qzeros.random_(-(2**31), 2**31 - 1)
                w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
                if has_bias:
                    w4.bias.normal_(0, 0.05)
                w_ref = w4.dequantize_weight().float()
                b_ref = w4.bias.float() if has_bias else None
                for m in (2, 4, 16):
                    x = torch.randn((m, 4096), device=dev, dtype=torch.bfloat16) * 0.5
                    ref = F.linear(x.float(), w_ref, b_ref)
                    got = w4(x)
                    self.assertGreater(F.cosine_similarity(ref.flatten(), got.float().flatten(), dim=0).item(), 0.999)

        w4_96 = w4_mod.TritonW4A16Linear(4608, 2048, group_size=96, bias=True).to(dev)
        w4_96.qweight.random_(-(2**31), 2**31 - 1)
        w4_96.qzeros.random_(-(2**31), 2**31 - 1)
        w4_96.scales.copy_(torch.randn_like(w4_96.scales) * 0.02)
        w4_96.bias.normal_(0, 0.05)
        x_96 = torch.randn((4, 4608), device=dev, dtype=torch.bfloat16) * 0.5
        ref_96 = F.linear(x_96.float(), w4_96.dequantize_weight().float(), w4_96.bias.float())
        got_96 = w4_96(x_96)
        self.assertGreater(F.cosine_similarity(ref_96.flatten(), got_96.float().flatten(), dim=0).item(), 0.999)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_kernels_sym_zp_small_m_k12288_and_situ(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")

        # 1. SYM_ZP=True vs False & Small-M (M=1, 3, 4, 16) with and without bias
        for sym_zp in (True, False):
            for has_bias in (True, False):
                w4 = w4_mod.TritonW4A16Linear(256, 128, group_size=128, bias=has_bias).to(dev)
                w4.qweight.random_(-(2**31), 2**31 - 1)
                if sym_zp:
                    w4.qzeros.fill_(0x77777777)
                else:
                    w4.qzeros.random_(-(2**31), 2**31 - 1)
                w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
                if has_bias:
                    w4.bias.normal_(0, 0.01)

                w_ref = w4.dequantize_weight()
                for M in (1, 3, 4, 16):
                    x = torch.randn((M, 256), device=dev, dtype=torch.bfloat16) * 0.5
                    ref = F.linear(x, w_ref, w4.bias)
                    got = w4(x)
                    self.assertTrue(
                        torch.allclose(ref, got, atol=5e-2, rtol=5e-2),
                        f"Mismatch for sym_zp={sym_zp}, has_bias={has_bias}, M={M}",
                    )

        # 2. K > 8192 (K=12288) W4A8 two-pass accuracy
        w4_big = w4_mod.TritonW4A16Linear(12288, 256, group_size=128, bias=True).to(dev)
        w4_big.qweight.random_(-(2**31), 2**31 - 1)
        w4_big.qzeros.fill_(0x77777777)
        w4_big.scales.copy_(torch.randn_like(w4_big.scales) * 0.02)
        w4_big.bias.normal_(0, 0.01)
        x_big = torch.randn((1024, 12288), device=dev, dtype=torch.bfloat16) * 0.5
        ref_big = F.linear(x_big, w4_big.dequantize_weight(), w4_big.bias)
        got_big = w4_big(x_big)
        cos_big = F.cosine_similarity(ref_big.float().flatten(), got_big.float().flatten(), dim=0).item()
        self.assertGreater(cos_big, 0.999)

        # 3. Fused situ -> INT8 on HipW8A8Linear & TritonW4A16Linear + _autoround_linear_input_act
        K, N = 256, 128
        x_2k = torch.randn((1024, 2 * K), device=dev, dtype=torch.bfloat16) * 0.5
        h, g = x_2k.chunk(2, dim=-1)
        act_ref = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))

        w8 = w8_mod.HipW8A8Linear(K, N, bias=True).to(dev)
        w8.weight.random_(-127, 127)
        w8.weight_scale.copy_(torch.rand_like(w8.weight_scale) * 0.02)
        w8.bias.normal_(0, 0.01)
        ref_w8 = F.linear(act_ref, w8.dequantize_weight(), w8.bias)
        got_w8 = w8.forward_situ(x_2k)
        self.assertGreater(F.cosine_similarity(ref_w8.float().flatten(), got_w8.float().flatten(), dim=0).item(), 0.999)

        w4_s = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4_s.qweight.random_(-(2**31), 2**31 - 1)
        w4_s.qzeros.fill_(0x77777777)
        w4_s.scales.copy_(torch.randn_like(w4_s.scales) * 0.02)
        w4_s.bias.normal_(0, 0.01)
        ref_w4s = F.linear(act_ref, w4_s.dequantize_weight(), w4_s.bias)
        got_w4s = w4_s.forward_situ(x_2k)
        self.assertGreater(F.cosine_similarity(ref_w4s.float().flatten(), got_w4s.float().flatten(), dim=0).item(), 0.999)

        # _autoround_linear_input_act with residual + DoRA post-scale + LoRA fallback
        ar_w8 = patcher_mod.AutoRoundLinear(w8).to(dev)
        residual = torch.randn((1024, N), device=dev, dtype=torch.bfloat16)
        res_scale = torch.full((1, N), 0.5, device=dev, dtype=torch.bfloat16)
        out_res = comfy.ops.linear_input_act(ar_w8, x_2k, "situ", residual=residual, residual_scale=res_scale)
        self.assertGreater(
            F.cosine_similarity((residual + 0.5 * ref_w8).float().flatten(), out_res.float().flatten(), dim=0).item(),
            0.999,
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_w8a8_fused_and_fallback(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")
        prev_flag = w8_mod._USE_TRITON_W8A8
        try:
            for M, K, N, has_bias, per_channel in [
                (1, 256, 128, True, True),
                (4, 256, 128, False, False),
                (16, 256, 128, True, True),
                (37, 256, 128, True, True),
                (512, 1024, 2048, True, True),
                (128, 8192, 256, True, True),
                (64, 12288, 256, False, True),
            ]:
                w8 = w8_mod.HipW8A8Linear(K, N, bias=has_bias).to(dev)
                w8.weight.random_(-127, 127)
                if per_channel:
                    w8.weight_scale.copy_(torch.rand_like(w8.weight_scale) * 0.02 + 0.001)
                else:
                    w8.weight_scale = torch.nn.Buffer(torch.tensor([0.015], device=dev, dtype=torch.float32))
                if has_bias:
                    w8.bias.normal_(0, 0.01)

                x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
                ref_fp = F.linear(x, w8.dequantize_weight(), w8.bias)

                w8_mod._USE_TRITON_W8A8 = True
                out_triton = w8(x)
                w8_mod._USE_TRITON_W8A8 = False
                out_hip = w8(x)

                cos = F.cosine_similarity(ref_fp.float().flatten(), out_triton.float().flatten(), dim=0).item()
                self.assertGreater(cos, 0.999, f"Fused W8A8 low cos for {(M, K, N)}")
                max_diff = (out_triton.float() - out_hip.float()).abs().max().item()
                self.assertLessEqual(max_diff, 1e-2, f"Fused vs _int_mm diff {max_diff} for {(M, K, N)}")

            # K=8192 single-pass forward_situ
            w8_s = w8_mod.HipW8A8Linear(8192, 256, bias=True).to(dev)
            w8_s.weight.random_(-127, 127)
            w8_s.weight_scale.copy_(torch.rand_like(w8_s.weight_scale) * 0.02 + 0.001)
            w8_s.bias.normal_(0, 0.01)
            x_2k = torch.randn((128, 16384), device=dev, dtype=torch.bfloat16) * 0.5
            h, g = x_2k.float().chunk(2, dim=-1)
            act_ref = ((4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))).to(torch.bfloat16)
            ref_s = F.linear(act_ref, w8_s.dequantize_weight(), w8_s.bias)
            w8_mod._USE_TRITON_W8A8 = True
            got_s = w8_s.forward_situ(x_2k)
            self.assertGreater(F.cosine_similarity(ref_s.float().flatten(), got_s.float().flatten(), dim=0).item(), 0.999)
        finally:
            w8_mod._USE_TRITON_W8A8 = prev_flag


class _TinyQuantModel(torch.nn.Module):
    def __init__(self, qlinear):
        super().__init__()
        self.proj = patcher_mod.AutoRoundLinear(qlinear)
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.model_lowvram = False
        self.lowvram_patch_counter = 0
        self.current_weight_patches_uuid = None
        self.device = torch.device("cpu")

    def forward(self, x):
        return self.proj(x)


class TestPatcher(unittest.TestCase):
    def _make_patcher(self):
        torch.manual_seed(1)
        w = torch.randn((32, 64), dtype=torch.float32) * 0.2
        qlinear = w8_mod.HipW8A8Linear(64, 32, bias=True)
        patcher_mod._re_quantize_qlinear(qlinear, w)
        qlinear.bias.copy_(torch.randn(32, dtype=torch.bfloat16) * 0.05)
        model = _TinyQuantModel(qlinear)
        model.register_state_dict_post_hook(quirks_mod.expose_virtual_weight_keys)
        mp = patcher_mod.AutoRoundModelPatcher(
            model, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
        )
        return mp, model

    def test_lora_locon_loha_lokr_dora_and_strength_model(self):
        mp, model = self._make_patcher()
        x = torch.randn((3, 64), dtype=torch.bfloat16)

        # 1. LoCon mid (square 4x4 against ComfyUI calculate_weight + asymmetric 4x8 against dense math)
        up = torch.randn((32, 4, 1, 1), dtype=torch.bfloat16) * 0.1
        mid = torch.randn((4, 4, 1, 1), dtype=torch.bfloat16) * 0.1
        down = torch.randn((4, 64, 1, 1), dtype=torch.bfloat16) * 0.1
        lora_adapter = comfy.weight_adapter.LoRAAdapter(set(), (up, down, 16.0, mid, None, None))
        mp.add_patches({"proj.weight": lora_adapter}, strength_patch=0.75, strength_model=1.0)
        mp.patch_model()
        out_fast = model(x)

        w_dense = model.proj.qlinear.dequantize_weight().float()
        w_expected = comfy.lora.calculate_weight(
            [(0.75, lora_adapter, 1.0, None, None)], w_dense.clone(), "proj.weight"
        ).to(torch.bfloat16)
        out_ref = F.linear(x, w_expected, model.proj.bias)
        self.assertTrue(torch.allclose(out_fast, out_ref, atol=2e-2, rtol=2e-2))

        mid_asym = torch.randn((4, 8, 1, 1), dtype=torch.bfloat16) * 0.1
        down_asym = torch.randn((8, 64, 1, 1), dtype=torch.bfloat16) * 0.1
        asym_adapter = comfy.weight_adapter.LoRAAdapter(set(), (up, down_asym, 16.0, mid_asym, None, None))
        extracted = mp._try_extract_lora(asym_adapter, in_features=64, out_features=32)
        self.assertIsNotNone(extracted)
        e_up, e_down, e_alpha, _ = extracted
        self.assertAlmostEqual(e_alpha / e_down.shape[0], 16.0 / 8.0, places=5)

        # 2. unpatch_model(unpatch_weights=False) preserves patches; True clears them
        mp.unpatch_model(unpatch_weights=False)
        self.assertIsNotNone(model.proj._merged_lora)
        mp.unpatch_model(unpatch_weights=True)
        self.assertIsNone(model.proj._merged_lora)

        # 3. DoRA with 0 < strength < 1.0 takes the fast path and matches calculate_weight
        mp.patches.clear()
        dora_scale = torch.rand((32, 1), dtype=torch.bfloat16) * 0.4 + 0.8
        dora_adapter = comfy.weight_adapter.LoRAAdapter(set(), (up.squeeze(-1).squeeze(-1), torch.randn((4, 64), dtype=torch.bfloat16) * 0.1, 4.0, None, dora_scale, None))
        mp.add_patches({"proj.weight": dora_adapter}, strength_patch=0.5, strength_model=1.0)
        mp.patch_model()
        self.assertEqual(len(model.proj.dense_patches), 0)
        self.assertIsNotNone(model.proj._dora_scale)
        out_dora = model(x)
        w_dora_ref = comfy.lora.calculate_weight(
            [(0.5, dora_adapter, 1.0, None, None)], w_dense.clone(), "proj.weight"
        ).to(torch.bfloat16)
        self.assertTrue(torch.allclose(model.proj.weight.float(), w_dora_ref.float(), atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(out_dora, F.linear(x, w_dora_ref, model.proj.bias), atol=3e-2, rtol=3e-2))

        # 3b. DoRA with strength > 1.0 falls back to dense_patches and matches calculate_weight
        mp.unpatch_model(unpatch_weights=True)
        mp.patches.clear()
        mp.add_patches({"proj.weight": dora_adapter}, strength_patch=1.5, strength_model=1.0)
        mp.patch_model()
        self.assertEqual(len(model.proj.dense_patches), 1)
        self.assertIsNone(model.proj._dora_scale)
        w_dora_15 = comfy.lora.calculate_weight(
            [(1.5, dora_adapter, 1.0, None, None)], w_dense.clone(), "proj.weight"
        ).to(torch.bfloat16)
        self.assertTrue(torch.allclose(model(x), F.linear(x, w_dora_15, model.proj.bias), atol=3e-2, rtol=3e-2))

        # 3c. 4D (..., 1, 1) LoHa extraction + 2D LoHa + 4D (..., 1, 1) LoKr take the fast path
        mp.unpatch_model(unpatch_weights=True)
        mp.patches.clear()
        loha_4d = comfy.weight_adapter.LoHaAdapter(set(), (
            torch.randn((32, 2, 1, 1), dtype=torch.bfloat16) * 0.1,
            torch.randn((2, 64, 1, 1), dtype=torch.bfloat16) * 0.1,
            4.0,
            torch.randn((32, 2, 1, 1), dtype=torch.bfloat16) * 0.1,
            torch.randn((2, 64, 1, 1), dtype=torch.bfloat16) * 0.1,
            None, None, None,
        ))
        self.assertIsNotNone(mp._try_extract_loha(loha_4d, 64, 32))
        loha_2d = comfy.weight_adapter.LoHaAdapter(set(), tuple(
            t.squeeze(-1).squeeze(-1) if torch.is_tensor(t) else t for t in loha_4d.weights
        ))
        mp.add_patches({"proj.weight": loha_2d}, strength_patch=0.75, strength_model=1.0)
        mp.patch_model()
        self.assertEqual(len(model.proj.dense_patches), 0)
        w_loha_ref = comfy.lora.calculate_weight(
            [(0.75, loha_2d, 1.0, None, None)], w_dense.clone(), "proj.weight"
        ).to(torch.bfloat16)
        self.assertTrue(torch.allclose(model(x), F.linear(x, w_loha_ref, model.proj.bias), atol=3e-2, rtol=3e-2))

        mp.unpatch_model(unpatch_weights=True)
        mp.patches.clear()
        lokr_4d = comfy.weight_adapter.LoKrAdapter(set(), (
            torch.randn((4, 4, 1, 1), dtype=torch.bfloat16) * 0.1,
            None, 4.0, None, None,
            torch.randn((8, 4, 1, 1), dtype=torch.bfloat16) * 0.1,
            torch.randn((4, 16, 1, 1), dtype=torch.bfloat16) * 0.1,
            None, None,
        ))
        self.assertIsNotNone(mp._try_extract_lokr(lokr_4d, 64, 32))
        lokr_2d = comfy.weight_adapter.LoKrAdapter(set(), tuple(
            t.squeeze(-1).squeeze(-1) if torch.is_tensor(t) else t for t in lokr_4d.weights
        ))
        mp.add_patches({"proj.weight": lokr_2d}, strength_patch=0.6, strength_model=1.0)
        mp.patch_model()
        self.assertEqual(len(model.proj.dense_patches), 0)
        self.assertEqual(len(model.proj.lokr_patches), 1)
        w_lokr_ref = comfy.lora.calculate_weight(
            [(0.6, lokr_2d, 1.0, None, None)], w_dense.clone(), "proj.weight"
        ).to(torch.bfloat16)
        self.assertTrue(torch.allclose(model(x), F.linear(x, w_lokr_ref, model.proj.bias), atol=3e-2, rtol=3e-2))

        # 4. strength_model == 0.0 (weight replacement / zeroing) is not skipped
        mp.unpatch_model(unpatch_weights=True)
        mp.patches.clear()
        diff_w = torch.ones((32, 64), dtype=torch.bfloat16) * 0.05
        mp.add_patches({"proj.weight": ("diff", (diff_w,))}, strength_patch=1.0, strength_model=0.0)
        mp.patch_model()
        out_sm0 = model(x)
        expected_sm0 = F.linear(x, diff_w, model.proj.bias)
        self.assertTrue(torch.allclose(out_sm0, expected_sm0, atol=2e-2, rtol=2e-2))


class _TinyQKVModel(torch.nn.Module):
    def __init__(self, bias=False):
        super().__init__()
        torch.manual_seed(2)
        self.attn = torch.nn.Module()
        for name in ("q", "k", "v"):
            qlinear = w8_mod.HipW8A8Linear(64, 16, bias=bias)
            patcher_mod._re_quantize_qlinear(qlinear, torch.randn((16, 64)) * 0.2)
            setattr(self.attn, name, patcher_mod.AutoRoundLinear(qlinear))
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.model_lowvram = False
        self.lowvram_patch_counter = 0
        self.current_weight_patches_uuid = None
        self.device = torch.device("cpu")

    def forward(self, x):
        return torch.cat([self.attn.q(x), self.attn.k(x), self.attn.v(x)], dim=-1)


class TestPatcherLifecycle(unittest.TestCase):
    def _make_patcher(self, model):
        model.register_state_dict_post_hook(quirks_mod.expose_virtual_weight_keys)
        return patcher_mod.AutoRoundModelPatcher(model, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    def test_overlapping_fused_qkv_lora_and_dense_branch_keep_patch_order(self):
        model = _TinyQKVModel()
        x = torch.randn((3, 64), dtype=torch.bfloat16)
        w_ref = torch.cat([m.qlinear.dequantize_weight().float() for m in (model.attn.q, model.attn.k, model.attn.v)], dim=0)
        mp = self._make_patcher(model)
        lora = comfy.weight_adapter.LoRAAdapter(
            set(), (torch.randn((48, 4), dtype=torch.bfloat16) * 0.1, torch.randn((4, 64), dtype=torch.bfloat16) * 0.1, 4.0, None, None, None)
        )
        mp.add_patches({"attn.qkv.weight": lora}, strength_patch=1.0, strength_model=1.0)
        mp.add_patches({"attn.q.weight": ("diff", (torch.ones((16, 64), dtype=torch.bfloat16) * 0.05,))}, strength_patch=1.0, strength_model=0.5)
        mp.patch_model()

        w_ref = comfy.lora.calculate_weight(mp.patches["attn.qkv.weight"], w_ref, "attn.qkv.weight")
        w_ref[:16] = comfy.lora.calculate_weight(mp.patches["attn.q.weight"], w_ref[:16], "attn.q.weight")
        out = model(x).float()
        self.assertGreater(F.cosine_similarity(out.flatten(), F.linear(x.float(), w_ref).flatten(), dim=0).item(), 0.999)
        self.assertTrue(torch.allclose(out, F.linear(x.float(), w_ref), atol=5e-2, rtol=5e-2))

    def test_bias_patches_single_and_fused_qkv_restore_on_unpatch(self):
        qlinear = w8_mod.HipW8A8Linear(64, 32, bias=True)
        patcher_mod._re_quantize_qlinear(qlinear, torch.randn((32, 64)) * 0.2)
        model = _TinyQuantModel(qlinear)
        orig_bias = model.proj.bias.clone()
        mp = self._make_patcher(model)
        delta = torch.ones((32,), dtype=torch.bfloat16) * 0.25
        mp.add_patches({"proj.bias": ("diff", (delta,))}, strength_patch=1.0, strength_model=1.0)
        mp.patch_model()
        self.assertTrue(torch.allclose(model.proj.bias.float(), (orig_bias + delta).float(), atol=1e-2))
        mp.unpatch_model(unpatch_weights=True)
        self.assertTrue(torch.equal(model.proj.bias, orig_bias))

        qkv = _TinyQKVModel(bias=True)
        mp = self._make_patcher(qkv)
        mp.add_patches({"attn.qkv.bias": ("diff", (torch.arange(48, dtype=torch.bfloat16),))}, strength_patch=1.0, strength_model=1.0)
        mp.patch_model()
        self.assertTrue(torch.equal(qkv.attn.k.bias, torch.arange(16, 32, dtype=torch.bfloat16)))
        mp.unpatch_model(unpatch_weights=True)
        self.assertTrue(torch.equal(qkv.attn.k.bias, torch.zeros((16,), dtype=torch.bfloat16)))

    def test_load_is_idempotent_and_unpatch_without_weights_keeps_adapters(self):
        qlinear = w8_mod.HipW8A8Linear(64, 32, bias=True)
        patcher_mod._re_quantize_qlinear(qlinear, torch.randn((32, 64)) * 0.2)
        model = _TinyQuantModel(qlinear)
        mp = self._make_patcher(model)
        up = torch.randn((32, 4), dtype=torch.bfloat16) * 0.1
        lora = comfy.weight_adapter.LoRAAdapter(set(), (up, torch.randn((4, 64), dtype=torch.bfloat16) * 0.1, 4.0, None, None, None))
        mp.add_patches({"proj.weight": lora}, strength_patch=1.0, strength_model=1.0)
        with mock.patch.object(mp, "_apply_autoround_loras", wraps=mp._apply_autoround_loras) as apply_loras:
            mp.patch_model()
            mp.load(torch.device("cpu"), full_load=True)
            self.assertEqual(apply_loras.call_count, 1)
            mp.load(torch.device("cpu"), full_load=True, force_patch_weights=True)
            self.assertEqual(apply_loras.call_count, 2)
        mp.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=False)
        self.assertIsNotNone(model.proj._merged_lora)
        mp.unpatch_model(unpatch_weights=True)
        self.assertIsNone(model.proj._merged_lora)

    def test_loader_empty_init_w4_missing_qzeros_and_w8_missing_scale(self):
        class _DummyDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(64, 32, bias=False)

        class _DummyBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.diffusion_model = _DummyDM()

        class _DummyCfg:
            def set_inference_dtype(self, *_a):
                pass

            def get_model(self, *_a):
                return _DummyBase()

        sd_w4 = {
            "lin.qweight": torch.zeros((8, 32), dtype=torch.int32),
            "lin.scales": torch.ones((1, 32), dtype=torch.float32),
        }
        with mock.patch.object(loader_mod, "load_file", return_value=sd_w4), \
             mock.patch.object(loader_mod.comfy.model_detection, "model_config_from_unet", return_value=_DummyCfg()):
            base = loader_mod.load_autoround_base_model("/tmp/fake.safetensors", "fake_w4.safetensors")
        self.assertIsInstance(base.diffusion_model.lin, patcher_mod.AutoRoundLinear)
        self.assertTrue(torch.all(base.diffusion_model.lin.qlinear.qzeros == 0x77777777))
        self.assertEqual(base.diffusion_model.lin.qlinear.scales.dtype, torch.bfloat16)

        sd_w8_bad = {"lin.weight": torch.zeros((32, 64), dtype=torch.int8)}
        with mock.patch.object(loader_mod, "load_file", return_value=sd_w8_bad), \
             mock.patch.object(loader_mod.comfy.model_detection, "model_config_from_unet", return_value=_DummyCfg()):
            with self.assertRaises(ValueError):
                loader_mod.load_autoround_base_model("/tmp/fake.safetensors", "fake_w8.safetensors")


    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
    def test_gpu_fast_dora_partial_strength_epilogue(self):
        torch.manual_seed(7)
        dev = torch.device("cuda")
        M, K, N = 512, 256, 128
        x = torch.randn((1, M, K), device=dev, dtype=torch.bfloat16) * 0.3
        w8 = w8_mod.HipW8A8Linear(K, N, bias=True).to(dev)
        patcher_mod._re_quantize_qlinear(w8, torch.randn((N, K), device=dev) * 0.2)
        w8.bias.normal_(0, 0.02)
        w4 = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.fill_(0x77777777)
        w4.scales.copy_(torch.rand_like(w4.scales) * 0.02 + 0.005)
        w4.bias.normal_(0, 0.02)

        for ql in (w8, w4):
            model = _TinyQuantModel(ql).to(dev)
            model.register_state_dict_post_hook(quirks_mod.expose_virtual_weight_keys)
            mp = patcher_mod.AutoRoundModelPatcher(model, load_device=dev, offload_device=torch.device("cpu"))
            dora_sc = (torch.rand((N, 1), device=dev, dtype=torch.bfloat16) * 0.4 + 0.8)
            dora = comfy.weight_adapter.LoRAAdapter(set(), (
                torch.randn((N, 8), device=dev, dtype=torch.bfloat16) * 0.05,
                torch.randn((8, K), device=dev, dtype=torch.bfloat16) * 0.05,
                8.0, None, dora_sc, None,
            ))
            w_base = ql.dequantize_weight().float()
            mp.add_patches({"proj.weight": dora}, strength_patch=0.6, strength_model=1.0)
            mp.patch_model()
            self.assertEqual(len(model.proj.dense_patches), 0)
            self.assertIsNotNone(model.proj._dora_scale)
            w_ref = comfy.lora.calculate_weight([(0.6, dora, 1.0, None, None)], w_base.clone(), "proj.weight")
            ref = F.linear(x.float(), w_ref, ql.bias.float())
            got = model(x).float()
            self.assertGreater(F.cosine_similarity(ref.flatten(), got.flatten(), dim=0).item(), 0.999)


class TestEncoderHelpers(unittest.TestCase):
    def test_find_krea2_prompt_start(self):
        im_start = 151644
        user_hdr = [872, 198]
        # System + user + assistant
        ids_full = [im_start, 999, 10, im_start, 872, 198, 42, 43, 151645, im_start, 77091, 198]
        self.assertEqual(encoder_mod._find_krea2_prompt_start(ids_full, im_start, user_hdr), 6)
        # User-only (no system block)
        ids_user = [im_start, 872, 198, 42, 43, 151645, im_start, 77091, 198]
        self.assertEqual(encoder_mod._find_krea2_prompt_start(ids_user, im_start, user_hdr), 3)
        # Missing header falls back to 0
        self.assertEqual(encoder_mod._find_krea2_prompt_start([1, 2, 3], im_start, user_hdr), 0)


class _DummyAnimaBlock(torch.nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.self_attn = torch.nn.Identity()
        self.cross_attn = torch.nn.Identity()
        self.calls = 0

    def forward(self, x_B_T_H_W_D, *args, **kwargs):
        self.calls += 1
        return x_B_T_H_W_D + 0.1


class _DummyAnimaDM(torch.nn.Module):
    def __init__(self, n_blocks=6):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_DummyAnimaBlock() for _ in range(n_blocks)])
        self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

    def forward(self, x, t, **kwargs):
        for blk in self.blocks:
            x = blk(x)
        return x


class _DummyAnimaPatcher:
    def __init__(self, dm):
        self.model = SimpleNamespace(diffusion_model=dm, model_sampling=dm.model_sampling)
        self.wrappers = {}
        self.callbacks = {}
        self.object_patches = {}

    def clone(self):
        return self

    def get_model_object(self, name):
        return getattr(self.model, name)

    def add_wrapper_with_key(self, wtype, key, fn):
        self.wrappers.setdefault(wtype, {}).setdefault(key, []).append(fn)

    def add_callback_with_key(self, ctype, key, fn):
        self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

    def add_object_patch(self, path, fn):
        parts = path.split(".")
        obj = self.model
        for p in parts[:-1]:
            obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
        setattr(obj, parts[-1], fn)
        self.object_patches[path] = fn


class TestSpatialCacheAndHiGS(unittest.TestCase):
    def test_spatial_cache_reset_cfg_isolation_and_cleanup(self):
        dm = _DummyAnimaDM(n_blocks=6)
        mp = _DummyAnimaPatcher(dm)
        ok = spatial_anima.apply_anima_spatial_cache(
            mp, warmup_steps=1, skip_first_blocks=1, skip_last_blocks=1, final_step_full=False
        )
        self.assertTrue(ok)
        self.assertIn(comfy.patcher_extension.WrappersMP.APPLY_MODEL, mp.wrappers)
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_spatial_cache"][0]

        def run_step(x, sigma, cond_type):
            t = torch.tensor([sigma])
            to = {"cond_or_uncond": [cond_type]}
            return wrapper(lambda x_, t_, *_a, **_kw: dm(x_, t_), x, t, transformer_options=to)

        x = torch.randn((1, 1, 8, 8, 16))
        # Step 0 (warmup) for cond (0) and uncond (1)
        run_step(x, 1.0, 0)
        run_step(x + 1.0, 1.0, 1)
        # Step 1 (cached)
        run_step(x + 0.01, 0.5, 0)
        run_step(x + 1.01, 0.5, 1)

        # New pass (higher sigma): step 0 must run full on step 0 without skipping
        calls_before = dm.blocks[1].calls
        run_step(x, 1.0, 0)
        self.assertEqual(dm.blocks[1].calls, calls_before + 1)

        # Cleanup callback releases tensors
        for cb in mp.callbacks[comfy.patcher_extension.CallbacksMP.ON_CLEANUP]["autoround_spatial_cache"]:
            cb(mp)

    def test_spatial_cache_taylorseer_extrapolation_and_decay(self):
        class _LinearStepBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.step_val = 0.0

            def forward(self, x, *args, **kwargs):
                return x + self.step_val

        class _LinearStepDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [_LinearStepBlock(), _LinearStepBlock(), _LinearStepBlock()]
                )
                for b in self.blocks:
                    b.self_attn = SimpleNamespace()
                    b.cross_attn = SimpleNamespace()
                self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

            def forward(self, x, t, **kwargs):
                return self.blocks[1](x)

        dm = _LinearStepDM()
        mp = _DummyAnimaPatcher(dm)
        ok = spatial_anima.apply_anima_spatial_cache(
            mp,
            threshold=0.1,
            min_ratio=0.5,
            max_ratio=0.5,
            warmup_steps=2,
            skip_first_blocks=1,
            skip_last_blocks=1,
            final_step_full=False,
            taylor_scale=0.5,
            taylor_decay=0.5,
        )
        self.assertTrue(ok)
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_spatial_cache"][0]

        def run_step(x_in, sigma, delta_val):
            dm.blocks[1].step_val = delta_val
            t = torch.tensor([sigma])
            to = {"cond_or_uncond": [0]}
            return wrapper(lambda x_, t_, *_a, **_kw: dm(x_, t_), x_in, t, transformer_options=to)

        x_base = torch.zeros((1, 1, 8, 8, 16), dtype=torch.float32)
        # Warmup steps 0 and 1: full deltas 1.0 and 2.0 -> d_delta = 1.0
        out0 = run_step(x_base, 1.0, 1.0)
        self.assertTrue(torch.allclose(out0, torch.full_like(out0, 1.0)))
        out1 = run_step(x_base, 0.8, 2.0)
        self.assertTrue(torch.allclose(out1, torch.full_like(out1, 2.0)))

        # Step 2: perturb top 4 rows so rows 0..3 are hot, bottom rows stay cold
        x2 = x_base.clone()
        x2[:, :, :4, :, :] = 10.0
        out2 = run_step(x2, 0.6, 3.0)
        bstate = wrapper._state["branches"][(0,)]
        act2 = bstate["active_idx"]
        cold2 = torch.tensor([i for i in range(64) if i not in set(act2.tolist())], dtype=torch.long)
        out2_flat = out2.reshape(1, 64, 16)
        x2_flat = x2.reshape(1, 64, 16)
        # Hot tokens get exact x2 + 3.0; cold tokens get x2 + (2.0 + 0.5 * (0.5 * 1.0)) = x2 + 2.25
        self.assertTrue(torch.allclose(out2_flat[:, act2], x2_flat[:, act2] + 3.0, atol=1e-5))
        self.assertTrue(torch.allclose(out2_flat[:, cold2], x2_flat[:, cold2] + 2.25, atol=1e-5))

        # Step 3: perturb top 4 rows again so bottom rows stay cold for a 2nd consecutive step
        x3 = x2.clone()
        x3[:, :, :4, :, :] = 20.0
        out3 = run_step(x3, 0.4, 4.0)
        act3 = bstate["active_idx"]
        cold_both = torch.tensor(
            [i for i in cold2.tolist() if i not in set(act3.tolist())], dtype=torch.long
        )
        self.assertGreater(cold_both.numel(), 0)
        out3_flat = out3.reshape(1, 64, 16)
        x3_flat = x3.reshape(1, 64, 16)
        # Hot tokens get exact x3 + 4.0; consecutive cold tokens get x3 + (2.25 + 0.5 * (0.5 * 0.5)) = x3 + 2.375
        self.assertTrue(torch.allclose(out3_flat[:, act3], x3_flat[:, act3] + 4.0, atol=1e-5))
        self.assertTrue(torch.allclose(out3_flat[:, cold_both], x3_flat[:, cold_both] + 2.375, atol=1e-5))

        # Also verify warmup_steps=1 initializes d_delta_cache cleanly on first sparse step
        dm1 = _LinearStepDM()
        mp1 = _DummyAnimaPatcher(dm1)
        spatial_anima.apply_anima_spatial_cache(
            mp1,
            threshold=0.1,
            min_ratio=0.5,
            max_ratio=0.5,
            warmup_steps=1,
            skip_first_blocks=1,
            skip_last_blocks=1,
            final_step_full=False,
            taylor_scale=0.5,
            taylor_decay=0.5,
        )
        w1 = mp1.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_spatial_cache"][0]
        dm1.blocks[1].step_val = 1.0
        w1(lambda x_, t_, *_a, **_kw: dm1(x_, t_), x_base, torch.tensor([1.0]), transformer_options={"cond_or_uncond": [0]})
        dm1.blocks[1].step_val = 2.0
        out_w1 = w1(lambda x_, t_, *_a, **_kw: dm1(x_, t_), x2, torch.tensor([0.5]), transformer_options={"cond_or_uncond": [0]})
        self.assertIn(1, w1._state["branches"][(0,)]["d_delta_cache"])
        self.assertEqual(out_w1.shape, x2.shape)

    def test_spatial_cache_taylor_zero_order_and_cleanup(self):
        class _ConstStepBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.step_val = 0.0

            def forward(self, x, *args, **kwargs):
                return x + self.step_val

        class _ConstStepDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList(
                    [_ConstStepBlock(), _ConstStepBlock(), _ConstStepBlock()]
                )
                for b in self.blocks:
                    b.self_attn = SimpleNamespace()
                    b.cross_attn = SimpleNamespace()
                self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

            def forward(self, x, t, **kwargs):
                return self.blocks[1](x)

        dm = _ConstStepDM()
        mp = _DummyAnimaPatcher(dm)
        spatial_anima.apply_anima_spatial_cache(
            mp,
            threshold=0.1,
            min_ratio=0.5,
            max_ratio=0.5,
            warmup_steps=2,
            skip_first_blocks=1,
            skip_last_blocks=1,
            final_step_full=False,
            taylor_scale=0.0,
            taylor_decay=0.5,
        )
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_spatial_cache"][0]

        x0 = torch.zeros((1, 1, 8, 8, 16), dtype=torch.float32)
        dm.blocks[1].step_val = 1.0
        wrapper(lambda x_, t_, *_a, **_kw: dm(x_, t_), x0, torch.tensor([1.0]), transformer_options={"cond_or_uncond": [0]})
        dm.blocks[1].step_val = 2.0
        wrapper(lambda x_, t_, *_a, **_kw: dm(x_, t_), x0, torch.tensor([0.8]), transformer_options={"cond_or_uncond": [0]})

        x2 = x0.clone()
        x2[:, :, :4, :, :] = 10.0
        dm.blocks[1].step_val = 3.0
        out2 = wrapper(lambda x_, t_, *_a, **_kw: dm(x_, t_), x2, torch.tensor([0.6]), transformer_options={"cond_or_uncond": [0]})

        bstate = wrapper._state["branches"][(0,)]
        self.assertEqual(bstate["d_delta_cache"], {})
        act2 = bstate["active_idx"]
        cold2 = torch.tensor([i for i in range(64) if i not in set(act2.tolist())], dtype=torch.long)
        self.assertTrue(
            torch.allclose(out2.reshape(1, 64, 16)[:, cold2], x2.reshape(1, 64, 16)[:, cold2] + 2.0, atol=1e-5)
        )

        # _reset_branch and ON_CLEANUP release d_delta_cache
        bstate["d_delta_cache"][1] = torch.zeros((1, 64, 16))
        spatial_anima._reset_branch(bstate)
        self.assertEqual(bstate["d_delta_cache"], {})

        for cb in mp.callbacks[comfy.patcher_extension.CallbacksMP.ON_CLEANUP]["autoround_spatial_cache"]:
            cb(mp)
        self.assertEqual(wrapper._state["branches"], {})

    def test_higs_noop_and_cleanup(self):
        mp_orig = SimpleNamespace(
            model=SimpleNamespace(model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow()),
            clone=lambda: None,
        )
        node = higs_mod.AutoRoundHiGS()
        self.assertIs(node.patch(mp_orig, w_higs=0.0, eta=0.5, start_percent=0.0, end_percent=0.85)[0], mp_orig)
        self.assertIs(node.patch(mp_orig, w_higs=0.35, eta=0.5, start_percent=0.9, end_percent=0.5)[0], mp_orig)
        self.assertIs(
            node.patch(
                mp_orig,
                w_higs=0.35,
                eta=0.5,
                start_percent=0.0,
                end_percent=0.85,
                w_low_mult=0.0,
                w_high_mult=0.0,
            )[0],
            mp_orig,
        )

    def test_higs_frequency_split_and_norm_clamp(self):
        ones_4d = torch.ones((1, 4, 8, 8), dtype=torch.float32)
        self.assertTrue(torch.allclose(higs_mod._gaussian_blur_2d(ones_4d), ones_4d, atol=1e-6))

        ones_5d = torch.ones((1, 4, 2, 8, 8), dtype=torch.float32)
        blur_5d = higs_mod._gaussian_blur_2d(ones_5d)
        self.assertEqual(blur_5d.shape, ones_5d.shape)
        self.assertTrue(torch.allclose(blur_5d, ones_5d, atol=1e-6))

        small_2x2 = torch.randn((1, 4, 2, 2), dtype=torch.float32)
        self.assertEqual(higs_mod._gaussian_blur_2d(small_2x2).shape, small_2x2.shape)

        post_cfg_fns = []

        class _HiGSPatcher:
            def __init__(self):
                self.model = SimpleNamespace(model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow())
                self.callbacks = {}

            def get_model_object(self, name):
                return getattr(self.model, name)

            def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
                post_cfg_fns.append(fn)

            def add_callback_with_key(self, ctype, key, fn):
                self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

        mp = _HiGSPatcher()
        higs_mod.apply_higs(
            mp,
            w_higs=2.0,
            eta=0.5,
            start_percent=0.0,
            end_percent=1.0,
            w_low_mult=0.5,
            w_high_mult=1.5,
            max_norm_ratio=0.1,
        )
        fn = post_cfg_fns[0]
        d0 = torch.ones((2, 4, 8, 8), dtype=torch.float32)
        fn({"denoised": d0, "sigma": torch.tensor([1.0])})
        torch.manual_seed(0)
        d1 = torch.randn((2, 4, 8, 8), dtype=torch.float32) * 2.0 + 3.0
        out = fn({"denoised": d1, "sigma": torch.tensor([0.5])})
        update_norms = torch.linalg.vector_norm((out - d1).flatten(1), dim=1)
        d1_norms = torch.linalg.vector_norm(d1.flatten(1), dim=1)
        self.assertTrue(torch.all(update_norms <= 0.1 * d1_norms + 1e-5))


class TestNAG(unittest.TestCase):
    def test_apply_nag_blend(self):
        z_pos = torch.ones((1, 4, 8), dtype=torch.bfloat16)
        z_neg = torch.zeros((1, 4, 8), dtype=torch.bfloat16)
        out = nag_common.apply_nag_blend(z_pos, z_neg, scale=3.0, tau=2.0, alpha=0.5)
        self.assertEqual(out.dtype, torch.bfloat16)
        # z_hat = 3, clamped to tau*1 = 2 -> 0.5*2 + 0.5*1 = 1.5
        self.assertTrue(torch.allclose(out.float(), torch.full_like(out.float(), 1.5), atol=1e-2))

    def test_apply_nag_blend_cfg_zero_star(self):
        z_pos = torch.ones((1, 4, 8), dtype=torch.float32)
        z_neg = torch.full((1, 4, 8), 0.25, dtype=torch.float32)
        # s* = 4.0 clamped to 2.0 -> z_n = 0.5 -> z_hat = 3*1 - 2*0.5 = 2.0
        out = nag_common.apply_nag_blend(z_pos, z_neg, scale=3.0, tau=5.0, alpha=1.0, cfg_zero_star=True)
        self.assertTrue(torch.allclose(out, torch.full_like(out, 2.0), atol=1e-5))

        # Anti-correlated branch: s* clamped to 0.0 -> z_n = 0 -> z_hat = 3.0 clamped by tau=2.0 -> 2.0
        z_neg_opp = -torch.ones((1, 4, 8), dtype=torch.float32)
        out_opp = nag_common.apply_nag_blend(z_pos, z_neg_opp, scale=3.0, tau=2.0, alpha=1.0, cfg_zero_star=True)
        self.assertTrue(torch.allclose(out_opp, torch.full_like(out_opp, 2.0), atol=1e-5))

    def test_block_patch_order_independent_and_moss_krea2_composition(self):
        # Verify both Cache->NAG and NAG->Cache compose outer Cache / inner NAG without clobbering
        for order in ("cache_then_nag", "nag_then_cache"):
            calls = []

            class _SlotPatcher:
                def __init__(self):
                    self.object_patches = {}

                def add_object_patch(self, key, fn):
                    self.object_patches[key] = fn

            mp = _SlotPatcher()

            def base_fn(x, transformer_options=None):
                calls.append(("base", x.shape[1]))
                return x + 1.0

            def cache_fn(inner, x, transformer_options=None):
                calls.append(("cache", x.shape[1]))
                x_sub = x[:, :32]
                to = transformer_options if transformer_options is not None else {}
                to["_autoround_active_img_len"] = 32
                try:
                    out_sub = inner(x_sub, transformer_options=to)
                finally:
                    to.pop("_autoround_active_img_len", None)
                return torch.cat((out_sub, x[:, 32:]), dim=1)

            def nag_fn(inner, x, transformer_options=None):
                calls.append(("nag", transformer_options.get("_autoround_active_img_len")))
                return inner(x, transformer_options=transformer_options)

            if order == "cache_then_nag":
                block_patch_mod.install_block_patch(mp, "k", base_fn, "cache", cache_fn)
                block_patch_mod.install_block_patch(mp, "k", base_fn, "nag", nag_fn)
            else:
                block_patch_mod.install_block_patch(mp, "k", base_fn, "nag", nag_fn)
                block_patch_mod.install_block_patch(mp, "k", base_fn, "cache", cache_fn)

            to = {}
            out = mp.object_patches["k"](torch.zeros((1, 64, 8)), transformer_options=to)
            self.assertEqual(out.shape, (1, 64, 8))
            self.assertEqual(calls, [("cache", 64), ("nag", 32), ("base", 32)])
            self.assertNotIn("_autoround_active_img_len", to)

    def test_moss_spatial_cache_inplace_residual_and_taylorseer(self):
        class _MossInplaceLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.ModuleDict()
                self.q_norm = torch.nn.Identity()
                self.k_norm = torch.nn.Identity()
                self.step_val = 0.0

            def forward(self, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
                # Mirror MOSS gated_residual in-place mutation on x
                x.add_(self.step_val)
                return x

        class _MossCacheDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 1
                self.text_embedder = SimpleNamespace()
                self.rope = lambda *a, **kw: None
                self.shared_block_modulation = SimpleNamespace()
                self.layers = torch.nn.ModuleList([_MossInplaceLayer() for _ in range(3)])
                self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

            def forward(self, x, t, context, transformer_options=None, **kwargs):
                B, C, H, W = x.shape
                seq = torch.cat((x.reshape(B, H * W, C), context), dim=1)
                return self.layers[1](seq, None, None, transformer_options=transformer_options)

        dm = _MossCacheDM()
        mp = _DummyAnimaPatcher(dm)
        ok = spatial_moss.apply_moss_spatial_cache(
            mp,
            threshold=0.1,
            min_ratio=0.5,
            max_ratio=0.5,
            warmup_steps=2,
            skip_first_blocks=1,
            skip_last_blocks=1,
            final_step_full=False,
            taylor_scale=0.5,
            taylor_decay=0.5,
        )
        self.assertTrue(ok)
        app_w = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_spatial_cache"][0]
        dm_w = mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]["autoround_spatial_cache"][0]

        def run_step(x_img, sigma, val):
            dm.layers[1].step_val = val
            ctx = torch.zeros((1, 4, 16))
            return app_w(
                lambda x_, t_, *a, **kw: dm_w(
                    lambda xx, tt, context, **k2: dm(xx, tt, context, **k2),
                    x_,
                    t_,
                    context=ctx,
                    transformer_options=kw.get("transformer_options", {}),
                ),
                x_img,
                torch.tensor([sigma]),
                transformer_options={"cond_or_uncond": [0]},
            )

        x0 = torch.zeros((1, 16, 8, 8))
        out0 = run_step(x0, 1.0, 1.0)
        self.assertTrue(torch.allclose(out0[:, :64], torch.full((1, 64, 16), 1.0)))
        out1 = run_step(x0, 0.8, 2.0)
        self.assertTrue(torch.allclose(out1[:, :64], torch.full((1, 64, 16), 2.0)))

        x2 = x0.clone()
        x2[:, :, :4, :] = 10.0
        out2 = run_step(x2, 0.6, 3.0)
        bstate = app_w._state["branches"][(0,)]
        act2 = bstate["active_idx"]
        cold2 = torch.tensor([i for i in range(64) if i not in set(act2.tolist())], dtype=torch.long)
        x2_flat = x2.reshape(1, 64, 16)
        self.assertTrue(torch.allclose(out2[:, act2], x2_flat[:, act2] + 3.0, atol=1e-5))
        self.assertTrue(torch.allclose(out2[:, cold2], x2_flat[:, cold2] + 2.25, atol=1e-5))

    def test_moss_nag_regional_masks_and_sparse_query_slicing(self):
        # 1. Spatial mask builder for ConditioningSetMask + ConditioningSetArea
        m_mask = torch.zeros((1, 8, 8))
        m_mask[:, :2, :] = 1.0  # 16 of 64 tokens active
        sm1 = nag_common.build_nag_spatial_mask({"mask": m_mask, "mask_strength": 0.8}, 8, 8, torch.device("cpu"))
        self.assertEqual(sm1.shape, (1, 64, 1))
        self.assertAlmostEqual(float(sm1[0, 0, 0]), 0.8, places=5)
        self.assertEqual(float(sm1[0, 32, 0]), 0.0)

        sm_area = nag_common.build_nag_spatial_mask({"area": ("percentage", 0.5, 0.5, 0.0, 0.0), "strength": 1.0}, 8, 8, torch.device("cpu"))
        self.assertEqual(int((sm_area > 0).sum().item()), 16)

        # 2. End-to-end MOSS NAG with 2 combined regional negatives + sparse query check
        class _MossNagLayer(torch.nn.Module):
            def __init__(self, dim=16, heads=2):
                super().__init__()
                self.num_heads = heads
                self.fused_qkv = False
                self.comfy_attention = None
                self.norm1 = comfy.ops.disable_weight_init.RMSNorm(dim, eps=1e-6)
                self.norm2 = comfy.ops.disable_weight_init.RMSNorm(dim, eps=1e-6)
                self.q_norm = comfy.ops.disable_weight_init.RMSNorm(dim // heads, eps=1e-6)
                self.k_norm = comfy.ops.disable_weight_init.RMSNorm(dim // heads, eps=1e-6)
                self.proj = torch.nn.ModuleDict({
                    "q": torch.nn.Linear(dim, dim, bias=False),
                    "k": torch.nn.Linear(dim, dim, bias=False),
                    "v": torch.nn.Linear(dim, dim, bias=False),
                    "o": torch.nn.Linear(dim, dim, bias=False),
                    "ffn_up_gate": torch.nn.Linear(dim, 2 * dim, bias=False),
                    "ffn_down": torch.nn.Linear(dim, dim, bias=False),
                })

            def forward(self, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
                return x

        class _MossNagDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 1
                self.text_embedder = lambda ctx, pe, to, tm: ctx
                self.rope = lambda h, w, tlen, dev, to, **kw: torch.ones((1, max(tlen, 1), 2, 4, 2, 2), device=dev)
                self.shared_block_modulation = SimpleNamespace()
                self.layers = torch.nn.ModuleList([_MossNagLayer()])
                self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

        dm = _MossNagDM()
        mp = _DummyAnimaPatcher(dm)
        neg1 = (torch.ones((1, 5, 16)), {"mask": m_mask, "mask_strength": 1.0})
        m_mask2 = torch.zeros((1, 8, 8))
        m_mask2[:, 6:, :] = 1.0
        neg2 = (torch.full((1, 3, 16), -1.0), {"mask": m_mask2, "mask_strength": 1.0})

        ok = nag_moss.apply_moss_nag(mp, [neg1, neg2], nag_scale=3.5, nag_tau=2.5, nag_alpha=0.5, start_percent=0.0, end_percent=1.0)
        self.assertTrue(ok)

        seen_q_lens = []
        orig_opt_attn = nag_moss.optimized_attention

        def _spy_opt_attn(q, k, v, heads, mask=None, transformer_options=None, preferred_attention=None):
            qt = q.tensor if hasattr(q, "tensor") else q
            seen_q_lens.append(qt.shape[1])
            return qt

        nag_moss.optimized_attention = _spy_opt_attn
        try:
            app_w = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_nag"][0]
            dm_w = mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]["autoround_nag"][0]
            mod = [torch.zeros((1, 1, 16)) for _ in range(6)]
            pe = torch.ones((1, 68, 2, 4, 2, 2))
            x_seq = torch.randn((1, 68, 16))

            def _exec_dm(x_in, t_in, context, transformer_options=None, **kw):
                return mp.object_patches["diffusion_model.layers.0.forward"](x_seq, mod, pe, transformer_options=transformer_options)

            app_w(
                lambda x_, t_, *_a, **kw: dm_w(_exec_dm, x_, t_, context=torch.zeros((1, 4, 16)), transformer_options=kw.get("transformer_options", {})),
                torch.zeros((1, 16, 8, 8)),
                torch.tensor([1.0]),
                transformer_options={},
            )
            # First call is full pos (68), next two are sparse neg_img queries (16 each, NOT 64!)
            self.assertEqual(seen_q_lens, [68, 16, 16])
        finally:
            nag_moss.optimized_attention = orig_opt_attn

    def test_moss_nag_context_attention_bias_preservation(self):
        # pos_txt_len=7, neg_len=5, active_img_len=16, ref_len=4 -> total cols = 16 + 7 + 4 = 27 -> neg cols = 16 + 5 + 4 = 25
        pos_mask = torch.zeros((1, 1, 1, 27))
        pos_mask[..., :16] = 1.5
        pos_mask[..., 16:23] = -2.0
        pos_mask[..., 23:] = 3.5
        neg_bias = torch.full((1, 5), -9.0)
        built = nag_moss._build_neg_img_mask(
            pos_mask,
            neg_bias,
            active_img_len=16,
            pos_txt_len=7,
            neg_len=5,
            ref_len=4,
            B=1,
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
        self.assertEqual(built.shape, (1, 1, 1, 25))
        self.assertTrue(torch.allclose(built[..., :16], torch.full((1, 1, 1, 16), 1.5)))
        self.assertTrue(torch.allclose(built[..., 16:21], torch.full((1, 1, 1, 5), -9.0)))
        self.assertTrue(torch.allclose(built[..., 21:], torch.full((1, 1, 1, 4), 3.5)))

    def test_spatial_cache_max_dilated_velocity_score(self):
        # 1-token spike and 2x2 spike on 8x8 grid: halo stays > 1.0 and mean == 1.0
        vel = torch.zeros((8, 8), dtype=torch.float32)
        vel[3, 3] = 10.0
        vel_norm = vel.view(-1) / vel.mean().clamp(min=1e-6)
        score = spatial_common.compute_spatial_velocity_score(vel_norm, 8, 8).view(8, 8)
        self.assertAlmostEqual(float(score.mean().item()), 1.0, places=5)
        self.assertTrue(torch.all(score[2:5, 2:5] > 1.0))
        avg_peak = float(F.avg_pool2d(vel_norm.view(1, 1, 8, 8), 3, 1, 1)[0, 0, 3, 3].item())
        self.assertGreater(float(score[3, 3].item()), avg_peak)

        vel2 = torch.zeros((8, 8), dtype=torch.float32)
        vel2[2:4, 2:4] = 5.0
        vel2_norm = vel2.view(-1) / vel2.mean().clamp(min=1e-6)
        score2 = spatial_common.compute_spatial_velocity_score(vel2_norm, 8, 8).view(8, 8)
        self.assertAlmostEqual(float(score2.mean().item()), 1.0, places=5)
        self.assertTrue(torch.all(score2[1:5, 1:5] > 1.0))

    def test_spatial_cache_nag_transition_forces_refresh_both_orders(self):
        class _MossComboLayer(torch.nn.Module):
            def __init__(self, dim=16, heads=2):
                super().__init__()
                self.num_heads = heads
                self.fused_qkv = False
                self.comfy_attention = None
                self.norm1 = comfy.ops.disable_weight_init.RMSNorm(dim, eps=1e-6)
                self.norm2 = comfy.ops.disable_weight_init.RMSNorm(dim, eps=1e-6)
                self.q_norm = comfy.ops.disable_weight_init.RMSNorm(dim // heads, eps=1e-6)
                self.k_norm = comfy.ops.disable_weight_init.RMSNorm(dim // heads, eps=1e-6)
                self.proj = torch.nn.ModuleDict({
                    "q": torch.nn.Linear(dim, dim, bias=False),
                    "k": torch.nn.Linear(dim, dim, bias=False),
                    "v": torch.nn.Linear(dim, dim, bias=False),
                    "o": torch.nn.Linear(dim, dim, bias=False),
                    "ffn_up_gate": torch.nn.Linear(dim, 2 * dim, bias=False),
                    "ffn_down": torch.nn.Linear(dim, dim, bias=False),
                })

            def forward(self, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
                return x + 0.1

        class _MossComboDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 1
                self.text_embedder = lambda ctx, pe, to, tm: ctx
                self.rope = lambda h, w, tlen, dev, to, **kw: torch.ones((1, max(tlen, 1), 2, 4, 2, 2), device=dev)
                self.shared_block_modulation = SimpleNamespace()
                self.layers = torch.nn.ModuleList([_MossComboLayer() for _ in range(3)])
                self.model_sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()

        orig_opt_attn = nag_moss.optimized_attention
        nag_moss.optimized_attention = lambda q, k, v, heads, **kw: (q.tensor if hasattr(q, "tensor") else q)
        try:
            for order in ("nag_then_cache", "cache_then_nag"):
                dm = _MossComboDM()
                mp = _DummyAnimaPatcher(dm)
                neg = [(torch.ones((1, 4, 16)), {})]
                if order == "nag_then_cache":
                    nag_moss.apply_moss_nag(mp, neg, 3.5, 2.5, 0.5, start_percent=0.0, end_percent=0.5)
                    spatial_moss.apply_moss_spatial_cache(
                        mp, threshold=0.1, min_ratio=0.5, max_ratio=0.5, warmup_steps=2,
                        skip_first_blocks=1, skip_last_blocks=1, final_step_full=False,
                    )
                else:
                    spatial_moss.apply_moss_spatial_cache(
                        mp, threshold=0.1, min_ratio=0.5, max_ratio=0.5, warmup_steps=2,
                        skip_first_blocks=1, skip_last_blocks=1, final_step_full=False,
                    )
                    nag_moss.apply_moss_nag(mp, neg, 3.5, 2.5, 0.5, start_percent=0.0, end_percent=0.5)

                app_wrappers = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]
                dm_wrappers = mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]
                cache_app = app_wrappers["autoround_spatial_cache"][0]
                nag_app = app_wrappers["autoround_nag"][0]
                cache_dm = dm_wrappers["autoround_spatial_cache"][0]
                nag_dm = dm_wrappers["autoround_nag"][0]

                mod = [torch.zeros((1, 1, 16)) for _ in range(6)]
                pe = torch.ones((1, 68, 2, 4, 2, 2))
                ctx = torch.zeros((1, 4, 16))

                def run_combo(x_img, sigma):
                    to = {"cond_or_uncond": [0]}

                    def _dm_inner(xx, tt, context, transformer_options=None, **kw):
                        seq = torch.cat((xx.reshape(1, 64, 16), context), dim=1)
                        return mp.object_patches["diffusion_model.layers.1.forward"](
                            seq, mod, pe, transformer_options=transformer_options
                        )

                    def _dm_chain(xx, tt, _cc=None, _ca=None, _ctrl=None, transformer_options=None, **kw):
                        opts = transformer_options if transformer_options is not None else {}
                        if order == "nag_then_cache":
                            return cache_dm(lambda x1, t1, **k1: nag_dm(_dm_inner, x1, t1, **k1), xx, tt, context=ctx, transformer_options=opts)
                        return nag_dm(lambda x1, t1, **k1: cache_dm(_dm_inner, x1, t1, **k1), xx, tt, context=ctx, transformer_options=opts)

                    if order == "nag_then_cache":
                        out = cache_app(lambda x1, t1, *a, **k1: nag_app(_dm_chain, x1, t1, *a, **k1), x_img, torch.tensor([sigma]), transformer_options=to)
                    else:
                        out = nag_app(lambda x1, t1, *a, **k1: cache_app(_dm_chain, x1, t1, *a, **k1), x_img, torch.tensor([sigma]), transformer_options=to)
                    self.assertNotIn("_autoround_nag_active", to)
                    return out

                x0 = torch.zeros((1, 16, 8, 8))
                run_combo(x0, 1.0)
                run_combo(x0, 0.8)
                bstate = cache_app._state["branches"][(0,)]
                self.assertTrue(bstate["last_nag_active"])
                self.assertIn(1, bstate["d_delta_cache"])

                x2 = x0.clone()
                x2[:, :, :4, :] = 10.0
                run_combo(x2, 0.6)
                self.assertIsNotNone(bstate["active_idx"])

                # Flip NAG True -> False (sigma=0.05 < end_sigma): forces full refresh & clears d_delta_cache
                x3 = x2.clone()
                x3[:, :, :4, :] = 20.0
                run_combo(x3, 0.05)
                self.assertFalse(bstate["last_nag_active"])
                self.assertIsNone(bstate["active_idx"])
                self.assertEqual(bstate["d_delta_cache"], {})
        finally:
            nag_moss.optimized_attention = orig_opt_attn


class TestDyPE(unittest.TestCase):
    def test_compute_dype_ratios_schedules(self):
        # At 2048x1536 (latent 256x192, downscale 8) vs base 1024 -> targets (2.0, 1.5)
        r_h0, r_w0 = dype_mod.compute_dype_ratios(
            cur_sigma=1.0,
            sigma_start=1.0,
            sigma_end=0.0,
            x_shape=(1, 16, 256, 192),
            downscale_ratio=8,
            base_resolution=1024,
            auto_scale=True,
            max_scale=2.0,
            schedule="cosine",
        )
        self.assertAlmostEqual(r_h0, 2.0, places=5)
        self.assertAlmostEqual(r_w0, 1.5, places=5)

        r_h_lin, _ = dype_mod.compute_dype_ratios(
            cur_sigma=0.5,
            sigma_start=1.0,
            sigma_end=0.0,
            x_shape=(1, 16, 256, 192),
            schedule="linear",
        )
        self.assertAlmostEqual(r_h_lin, 1.5, places=5)

        r_h_quad, _ = dype_mod.compute_dype_ratios(
            cur_sigma=0.5,
            sigma_start=1.0,
            sigma_end=0.0,
            x_shape=(1, 16, 256, 192),
            schedule="quadratic",
        )
        self.assertAlmostEqual(r_h_quad, 1.25, places=5)

        # Base resolution 1024x1024 -> (1.0, 1.0)
        self.assertEqual(
            dype_mod.compute_dype_ratios(1.0, 1.0, 0.0, (1, 16, 128, 128)),
            (1.0, 1.0),
        )

    def test_dype_moss_rope_options_and_cleanup(self):
        class _DummyMossPatcher:
            def __init__(self):
                self.model = SimpleNamespace(
                    model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow(),
                    latent_format=SimpleNamespace(spacial_downscale_ratio=8),
                    diffusion_model=SimpleNamespace(),
                )
                self.wrappers = {}
                self.callbacks = {}

            def get_model_object(self, name):
                return getattr(self.model, name)

            def add_wrapper_with_key(self, wtype, key, fn):
                self.wrappers.setdefault(wtype, {}).setdefault(key, []).append(fn)

            def add_callback_with_key(self, ctype, key, fn):
                self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

        mp = _DummyMossPatcher()
        dype_mod.apply_dype(mp, base_resolution=1024, auto_scale=True, max_scale=2.0, start_percent=0.0, end_percent=0.65)
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_dype"][0]

        seen_opts = {}

        def _exec(x, t, transformer_options=None, **_kw):
            seen_opts["rope_options"] = dict(transformer_options.get("rope_options", {}))
            return x

        opts = {"sigmas": torch.tensor([1.0])}
        wrapper(_exec, torch.zeros((1, 16, 256, 256)), torch.tensor([1.0]), transformer_options=opts)
        self.assertAlmostEqual(seen_opts["rope_options"]["scale_x"], 0.5, places=5)
        self.assertAlmostEqual(seen_opts["rope_options"]["scale_y"], 0.5, places=5)
        self.assertNotIn("rope_options", opts)

        # Base res 1024x1024 should short-circuit without setting rope_options
        seen_opts.clear()
        wrapper(_exec, torch.zeros((1, 16, 128, 128)), torch.tensor([1.0]), transformer_options=opts)
        self.assertEqual(seen_opts["rope_options"], {})

        # Restore even on exception
        def _boom(*_a, **_kw):
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            wrapper(_boom, torch.zeros((1, 16, 256, 256)), torch.tensor([1.0]), transformer_options=opts)
        self.assertNotIn("rope_options", opts)

    def test_dype_anima_and_krea2(self):
        # Anima path
        pos_emb = SimpleNamespace(h_ntk_factor=1.0, w_ntk_factor=1.0, dim_spatial_range=torch.arange(16))
        anima_mp = SimpleNamespace(
            model=SimpleNamespace(
                model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow(),
                latent_format=SimpleNamespace(spacial_downscale_ratio=8),
                diffusion_model=SimpleNamespace(pos_embedder=pos_emb),
            ),
            wrappers={},
            callbacks={},
        )
        anima_mp.get_model_object = lambda n: getattr(anima_mp.model, n)
        anima_mp.add_wrapper_with_key = lambda wt, k, fn: anima_mp.wrappers.setdefault(wt, {}).setdefault(k, []).append(fn)
        anima_mp.add_callback_with_key = lambda ct, k, fn: anima_mp.callbacks.setdefault(ct, {}).setdefault(k, []).append(fn)

        dype_mod.apply_dype(anima_mp, base_resolution=1024, auto_scale=True, max_scale=2.0)
        wrapper = anima_mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_dype"][0]
        seen = {}

        def _exec_anima(x, t, **_kw):
            seen["h"] = pos_emb.h_ntk_factor
            seen["w"] = pos_emb.w_ntk_factor
            return x

        wrapper(_exec_anima, torch.zeros((1, 16, 256, 256)), torch.tensor([1.0]), transformer_options={"sigmas": torch.tensor([1.0])})
        self.assertGreater(seen["h"], 2.0)
        self.assertGreater(seen["w"], 2.0)
        self.assertEqual(pos_emb.h_ntk_factor, 1.0)
        self.assertEqual(pos_emb.w_ntk_factor, 1.0)

        # Krea2 EmbedND path
        from comfy.ldm.flux.layers import EmbedND

        pe = EmbedND(dim=128, theta=10000, axes_dim=[16, 56, 56])
        krea_mp = _DummyAnimaPatcher(
            SimpleNamespace(
                pe_embedder=pe,
                model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow(),
            )
        )
        krea_mp.model.latent_format = SimpleNamespace(spacial_downscale_ratio=8)
        krea_mp.get_model_object = lambda n: getattr(krea_mp.model, n)
        dype_mod.apply_dype(krea_mp, base_resolution=1024, auto_scale=True, max_scale=2.0)
        k_wrapper = krea_mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_dype"][0]
        ids = torch.zeros((1, 8, 3))
        out_emb = k_wrapper(lambda x, t, **_kw: pe(ids), torch.zeros((1, 16, 256, 256)), torch.tensor([1.0]), transformer_options={"sigmas": torch.tensor([1.0])})
        self.assertEqual(out_emb.shape, (1, 1, 8, 64, 2, 2))


class TestSeedVR2D(unittest.TestCase):
    def test_conv3d_via_conv2d_matches_conv3d(self):
        torch.manual_seed(0)
        x = torch.randn((2, 4, 5, 8, 8), dtype=torch.float32)
        w = torch.randn((6, 4, 3, 3, 3), dtype=torch.float32)
        b = torch.randn((6,), dtype=torch.float32)
        ref = F.conv3d(x, w, b, stride=(1, 2, 1), padding=(1, 1, 1), dilation=(1, 1, 1))
        got = seedvr_mod._conv3d_via_conv2d(x, w, b, stride=(1, 2, 1), padding=(1, 1, 1), dilation=(1, 1, 1))
        self.assertTrue(torch.allclose(ref, got, atol=1e-5, rtol=1e-5))

        # t_out == 1 and kt == 1 fast paths
        x1 = torch.randn((2, 4, 1, 8, 8), dtype=torch.float32)
        w1 = torch.randn((6, 4, 1, 3, 3), dtype=torch.float32)
        ref1 = F.conv3d(x1, w1, b, stride=(1, 1, 1), padding=(0, 1, 1))
        got1 = seedvr_mod._conv3d_via_conv2d(x1, w1, b, stride=(1, 1, 1), padding=(0, 1, 1))
        self.assertTrue(torch.allclose(ref1, got1, atol=1e-5, rtol=1e-5))

    def test_seedvr2_downsample3d_and_encoder3d_parity(self):
        from comfy.ldm.seedvr.vae import Downsample3D, Encoder3D, MemoryState
        torch.manual_seed(1)

        class _FSM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ds_spatial = Downsample3D(16, temporal_down=False)
                self.ds_temporal = Downsample3D(16, temporal_down=True)
                self.enc = Encoder3D(3, 4, (16, 32), layers_per_block=1, norm_num_groups=8, temporal_down_num=1)

        fsm = _FSM().eval()
        for p in fsm.parameters():
            torch.nn.init.normal_(p, std=0.05)
        self.assertFalse(hasattr(fsm.ds_spatial, "upscale_conv"))
        self.assertFalse(hasattr(fsm.ds_temporal, "upscale_conv"))
        seedvr_mod._patch_seedvr2_vae_module(fsm)

        for ds in (fsm.ds_spatial, fsm.ds_temporal):
            for shape in ((1, 16, 1, 64, 64), (1, 16, 1, 65, 64), (1, 16, 1, 64, 65), (1, 16, 1, 16, 16), (1, 16, 3, 16, 16)):
                x = torch.randn(shape, dtype=torch.float32)
                fsm._seedvr2d_enabled = False
                ref = ds.run([x.clone()], MemoryState.DISABLED, {})
                fsm._seedvr2d_enabled = True
                got = ds.run([x.clone()], MemoryState.DISABLED, {})
                self.assertEqual(ref.shape, got.shape)
                self.assertTrue(torch.allclose(ref, got, atol=1e-4, rtol=1e-4))

        x_enc = torch.randn((1, 3, 1, 32, 32), dtype=torch.float32)
        fsm._seedvr2d_enabled = False
        ref_enc = fsm.enc(x_enc.clone(), MemoryState.DISABLED, {}, head_frames=None)
        fsm._seedvr2d_enabled = True
        got_enc = fsm.enc(x_enc.clone(), MemoryState.DISABLED, {}, head_frames=None)
        self.assertEqual(ref_enc.shape, got_enc.shape)
        self.assertTrue(torch.allclose(ref_enc, got_enc, atol=1e-4, rtol=1e-4))


class TestSamplersAndNoise(unittest.TestCase):
    def test_dmd2_flow_and_nonflow(self):
        x = torch.ones((1, 4, 4, 4))
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        dummy_flow = SimpleNamespace(model_sampling=comfy.model_sampling.CONST())
        model_flow = SimpleNamespace(
            inner_model=dummy_flow,
            __call__=lambda *a, **kw: None,
        )
        out = dmd2_mod.sample_dmd2_flow(
            lambda x_in, s_in, **kw: torch.zeros_like(x_in),
            x,
            sigmas,
            eta=0.0,
            disable=True,
        )
        self.assertTrue(torch.allclose(out, torch.zeros_like(x)))
        self.assertTrue(dmd2_mod._is_flow_model(dummy_flow))
        self.assertFalse(dmd2_mod._is_flow_model(SimpleNamespace()))

    def test_noise_1x1_and_pyramid_batch_inds(self):
        x1 = torch.ones((1, 4, 1, 1))
        norm1 = noise_mod._normalize_channels(x1)
        self.assertFalse(torch.isnan(norm1).any())

        tilted = noise_mod._spectral_tilt(torch.randn((1, 4, 16, 16)), alpha=-0.5)
        self.assertEqual(tilted.shape, (1, 4, 16, 16))
        self.assertFalse(torch.isnan(tilted).any())

        p1 = noise_mod._pyramid_noise(torch.Size([2, 4, 16, 16]), torch.device("cpu"), seed=42, batch_inds=[0, 2])
        p2 = noise_mod._pyramid_noise(torch.Size([1, 4, 16, 16]), torch.device("cpu"), seed=42, batch_inds=[2])
        self.assertTrue(torch.allclose(p1[1], p2[0]))

    def test_dmd2_4step_and_8step_schedules(self):
        x = torch.ones((1, 4, 8, 8))
        for sigmas in (
            torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
            torch.tensor([1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]),
        ):
            out = dmd2_mod.sample_dmd2_flow(
                lambda x_in, s_in, **kw: torch.zeros_like(x_in),
                x,
                sigmas,
                eta=0.45,
                disable=True,
                noise_sampler=lambda s0, s1: torch.zeros_like(x),
            )
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(torch.allclose(out, torch.zeros_like(x), atol=1e-5))

    def test_distilled_detail_scheduler_and_registration(self):
        sched_mod = importlib.import_module(f"{_PKG_NAME}.samplers.scheduler")
        import comfy.samplers

        for sname in ("distilled_detail", "distilled_balanced", "distilled_turbo"):
            self.assertIn(sname, comfy.samplers.SCHEDULER_HANDLERS)
            self.assertIn(sname, comfy.samplers.SCHEDULER_NAMES)
            self.assertIn(sname, comfy.samplers.KSampler.SCHEDULERS)
        self.assertIn("DistilledDetailScheduler", pkg.NODE_CLASS_MAPPINGS)

        ms_flow = comfy.model_sampling.ModelSamplingDiscreteFlow()
        ms_flow.set_parameters(shift=3.0)
        sig_detail = sched_mod.distilled_detail_scheduler(ms_flow, 8, detail_bias=0.70, min_sigma_floor=0.075)
        sig_simple = comfy.samplers.simple_scheduler(ms_flow, 8)
        self.assertEqual(len(sig_detail), 9)
        self.assertAlmostEqual(float(sig_detail[0]), float(ms_flow.sigma_max), places=4)
        self.assertEqual(float(sig_detail[-1]), 0.0)
        self.assertGreaterEqual(float(sig_detail[-2]), 0.074 * float(ms_flow.sigma_max))
        # Strictly decreasing
        self.assertTrue(torch.all(sig_detail[:-1] > sig_detail[1:]))

        # Allocates more steps in the detail band [0.05, 0.55] than simple_scheduler(shift=3)
        in_detail = int(((sig_detail[:-1] >= 0.05) & (sig_detail[:-1] <= 0.55)).sum().item())
        in_simple = int(((sig_simple[:-1] >= 0.05) & (sig_simple[:-1] <= 0.55)).sum().item())
        self.assertGreaterEqual(in_detail, in_simple)

        # V3 DynamicCombo schema + denoise < 1.0 + custom preset + non-flow ModelSamplingDiscrete
        info = sched_mod.DistilledDetailScheduler.GET_NODE_INFO_V1()
        preset_type, preset_meta = info["input"]["required"]["preset"]
        self.assertEqual(preset_type, "COMFY_DYNAMICCOMBO_V3")
        opts = {o["key"]: o["inputs"]["required"] for o in preset_meta["options"]}
        for k in ("8-step detail", "8-step balanced", "4-step turbo"):
            self.assertEqual(opts[k], {})
        self.assertEqual(set(opts["custom"].keys()), {"detail_bias", "min_sigma_floor", "shift_override"})

        mp_flow = SimpleNamespace(get_model_object=lambda name: ms_flow)
        out_denoise = sched_mod.DistilledDetailScheduler.execute(
            mp_flow, {"preset": "8-step detail"}, 4, 0.5
        )
        self.assertEqual(len(out_denoise[0]), 5)

        out_custom = sched_mod.DistilledDetailScheduler.execute(
            mp_flow,
            {
                "preset": "custom",
                "detail_bias": 0.40,
                "min_sigma_floor": 0.12,
                "shift_override": 2.0,
            },
            8,
            1.0,
        )
        self.assertEqual(len(out_custom[0]), 9)
        self.assertGreaterEqual(float(out_custom[0][-2]), 0.119 * float(ms_flow.sigma_max))
        self.assertFalse(torch.allclose(out_custom[0], sig_detail))

        ms_eps = comfy.model_sampling.ModelSamplingDiscrete()
        sig_eps = sched_mod.distilled_detail_scheduler(ms_eps, 8, detail_bias=0.60, min_sigma_floor=0.08)
        self.assertEqual(len(sig_eps), 9)
        self.assertEqual(float(sig_eps[-1]), 0.0)
        self.assertTrue(torch.all(sig_eps[:-1] > sig_eps[1:]))

    def test_foveated_flow_sampler_4d_5d_and_localization(self):
        fov_mod = importlib.import_module(f"{_PKG_NAME}.samplers.foveated")
        import comfy.samplers
        import comfy.k_diffusion.sampling as k_sampling

        for pname in ("foveated_flow", "foveated_flow_detail", "foveated_flow_ode"):
            self.assertIn(pname, comfy.samplers.KSampler.SAMPLERS)
            self.assertTrue(hasattr(k_sampling, f"sample_{pname}"))
        self.assertIn("SamplerFoveatedFlow", pkg.NODE_CLASS_MAPPINGS)

        info = fov_mod.SamplerFoveatedFlow.GET_NODE_INFO_V1()
        preset_type, preset_meta = info["input"]["required"]["preset"]
        self.assertEqual(preset_type, "COMFY_DYNAMICCOMBO_V3")
        opts = {o["key"]: o["inputs"]["required"] for o in preset_meta["options"]}
        for k in ("ode", "balanced", "detail"):
            self.assertEqual(opts[k], {})
        self.assertEqual(
            set(opts["custom"].keys()),
            {"eta", "fovea_detail", "fovea_eta", "multistep_order", "fovea_blur_passes", "fovea_spatial_weight", "fovea_attn_weight"},
        )

        out_ode = fov_mod.SamplerFoveatedFlow.execute({"preset": "ode"})
        self.assertEqual(out_ode[0].extra_options["eta"], 0.0)
        self.assertEqual(out_ode[0].extra_options["fovea_detail"], 0.25)
        self.assertEqual(out_ode[0].extra_options["fovea_spatial_weight"], 0.25)
        self.assertEqual(out_ode[0].extra_options["fovea_attn_weight"], 0.0)

        out_custom = fov_mod.SamplerFoveatedFlow.execute({
            "preset": "custom",
            "eta": 0.12,
            "fovea_detail": 0.22,
            "fovea_eta": 0.5,
            "multistep_order": 0.18,
            "fovea_blur_passes": 3,
            "fovea_spatial_weight": 0.30,
        })
        self.assertEqual(out_custom[0].extra_options["eta"], 0.12)
        self.assertEqual(out_custom[0].extra_options["fovea_blur_passes"], 3)
        self.assertEqual(out_custom[0].extra_options["fovea_spatial_weight"], 0.30)

        # Fovea mask localizes onto high-velocity half and is zero on flat latents
        prev = torch.zeros((1, 4, 16, 16))
        cur = torch.zeros((1, 4, 16, 16))
        cur[:, :, :, :8] = 2.0  # active left half, flat right half
        mask = fov_mod._compute_fovea_mask(cur, prev, blur_passes=2)
        self.assertEqual(mask.shape, (1, 1, 16, 16))
        self.assertGreater(float(mask[:, :, :, :4].mean()), float(mask[:, :, :, 12:].mean()) + 0.5)
        self.assertTrue(torch.allclose(fov_mod._compute_fovea_mask(prev, prev), prev[:, :1]))

        # 4D Flow + 5D Video + non-flow, exact 1 NFE/step, deterministic when eta=0
        sigmas = torch.tensor([1.0, 0.7, 0.45, 0.25, 0.1, 0.0])
        for shape in ((1, 4, 16, 16), (1, 4, 2, 12, 12)):
            nfe = [0]
            target = torch.randn(shape)

            def _model(x_in, s_in, **kw):
                nfe[0] += 1
                return target + 0.1 * x_in

            _model.model_sampling = comfy.model_sampling.CONST()
            x0 = torch.randn(shape)
            out_a = fov_mod.sample_foveated_flow(
                _model, x0.clone(), sigmas, eta=0.0, fovea_detail=0.35, fovea_eta=0.0, multistep_order=0.4, disable=True
            )
            self.assertEqual(nfe[0], len(sigmas) - 1)
            out_b = fov_mod.sample_foveated_flow(
                _model, x0.clone(), sigmas, eta=0.0, fovea_detail=0.35, fovea_eta=0.0, multistep_order=0.4, disable=True
            )
            self.assertTrue(torch.allclose(out_a, out_b))
            self.assertFalse(torch.isnan(out_a).any())

        # Stochastic foveated_eta path & non-flow model
        nfe_nf = [0]

        def _eps_model(x_in, s_in, **kw):
            nfe_nf[0] += 1
            return 0.5 * x_in

        _eps_model.model_sampling = comfy.model_sampling.ModelSamplingDiscrete()
        out_nf = fov_mod.sample_foveated_flow(
            _eps_model,
            torch.randn((1, 4, 12, 12)),
            sigmas,
            eta=0.35,
            fovea_detail=0.3,
            fovea_eta=0.4,
            multistep_order=0.35,
            disable=True,
            noise_sampler=lambda s0, s1: torch.ones((1, 4, 12, 12)),
        )
        self.assertEqual(nfe_nf[0], len(sigmas) - 1)
        self.assertFalse(torch.isnan(out_nf).any())

    def test_hybrid_fovea_mask_step0_raw_no_feedback_and_5d(self):
        fov_mod = importlib.import_module(f"{_PKG_NAME}.samplers.foveated")
        self.assertIs(fov_mod.compute_fovea_mask, higs_mod.compute_fovea_mask)

        # Step-0 behavior (prev_denoised=None): textured half > flat half, damped max <= 0.30
        d_tex = torch.zeros((1, 4, 16, 16))
        yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        checker = ((yy + xx) % 2 * 2 - 1).float()
        d_tex[:, :, :, :8] = checker[:, :8]
        m_step0 = higs_mod.compute_fovea_mask(d_tex, None, blur_passes=2, spatial_weight=0.25)
        self.assertEqual(m_step0.shape, (1, 1, 16, 16))
        self.assertGreater(float(m_step0[:, :, :, :4].mean()), float(m_step0[:, :, :, 12:].mean()) + 0.02)
        self.assertLessEqual(float(m_step0.max()), 0.30)

        # Flat latent and spatial_weight=0.0 at step 0 both return zeros
        self.assertTrue(torch.allclose(higs_mod.compute_fovea_mask(torch.ones((1, 4, 16, 16)), None), torch.zeros((1, 1, 16, 16))))
        self.assertTrue(torch.allclose(higs_mod.compute_fovea_mask(d_tex, None, spatial_weight=0.0), torch.zeros((1, 1, 16, 16))))

        # 5D video hybrid mask
        prev_5d = torch.zeros((1, 4, 2, 12, 12))
        cur_5d = torch.zeros((1, 4, 2, 12, 12))
        cur_5d[:, :, :, :, :6] = 2.0
        m_5d = higs_mod.compute_fovea_mask(cur_5d, prev_5d, blur_passes=2, spatial_weight=0.25)
        self.assertEqual(m_5d.shape, (1, 1, 2, 12, 12))
        self.assertGreater(float(m_5d[:, :, :, :, :3].mean()), float(m_5d[:, :, :, :, 9:].mean()) + 0.3)

        # Raw-tensor no-feedback check inside sample_foveated_flow
        sigmas = torch.tensor([1.0, 0.7, 0.45, 0.25, 0.0])
        raw_outputs = []
        recorded_calls = []

        def _model(x_in, s_in, **kw):
            out = x_in * 0.5 + d_tex
            raw_outputs.append(out.clone())
            return out

        _model.model_sampling = comfy.model_sampling.CONST()
        orig_fn = fov_mod.compute_fovea_mask

        def _spy(d_arg, prev_arg=None, **kw):
            recorded_calls.append((d_arg.detach().clone(), None if prev_arg is None else prev_arg.detach().clone()))
            return orig_fn(d_arg, prev_arg, **kw)

        with mock.patch.object(fov_mod, "compute_fovea_mask", side_effect=_spy):
            fov_mod.sample_foveated_flow(
                _model,
                torch.randn((1, 4, 16, 16)),
                sigmas,
                eta=0.0,
                fovea_detail=0.5,
                fovea_eta=0.0,
                multistep_order=0.25,
                fovea_spatial_weight=0.25,
                disable=True,
            )

        self.assertEqual(len(recorded_calls), len(raw_outputs))
        for idx, (d_seen, prev_seen) in enumerate(recorded_calls):
            self.assertTrue(torch.allclose(d_seen, raw_outputs[idx]))
            if idx == 0:
                self.assertIsNone(prev_seen)
            else:
                self.assertTrue(torch.allclose(prev_seen, raw_outputs[idx - 1]))

    def test_dmd2_and_foveated_sigma_max_and_4step_eta_taper(self):
        fov_mod = importlib.import_module(f"{_PKG_NAME}.samplers.foveated")
        ms_flow = comfy.model_sampling.ModelSamplingDiscreteFlow()

        class _FlowModel:
            def __init__(self, target):
                self.model_sampling = ms_flow
                self.target = target

            def __call__(self, x_in, s_in, **kw):
                return self.target

        # 1. _get_sigma_max uses model_sampling.sigma_max on Pass-2 schedules and falls back when absent
        pass2_sigs = torch.tensor([0.71, 0.56, 0.0])
        self.assertAlmostEqual(
            dmd2_mod._get_sigma_max(_FlowModel(torch.zeros((1, 4, 8, 8))), pass2_sigs),
            1.0,
            places=5,
        )
        self.assertAlmostEqual(
            dmd2_mod._get_sigma_max(SimpleNamespace(), pass2_sigs),
            0.71,
            places=5,
        )

        # 2. On 4-step high-shift schedules, next_norm=0.625 (>0.35) keeps eta alive on i=2;
        #    on linear 4-step [1.0, 0.75, 0.5, 0.25, 0.0], next_norm=0.25 (<=0.35) locks i=2 to Euler.
        high_shift_4 = torch.tensor([1.0, 0.9375, 0.8333, 0.625, 0.0])
        linear_4 = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0])
        x0 = torch.randn((1, 4, 8, 8))
        fm = _FlowModel(torch.zeros_like(x0))

        for sampler_fn in (dmd2_mod.sample_dmd2_flow, fov_mod.sample_foveated_flow):
            calls = [0]

            def _noise(s0, s1):
                calls[0] += 1
                return torch.zeros_like(x0)

            kwargs = {"eta": 0.45, "disable": True, "noise_sampler": _noise}
            if sampler_fn is fov_mod.sample_foveated_flow:
                kwargs.update({"fovea_detail": 0.0, "fovea_eta": 0.0, "multistep_order": 0.0})

            calls[0] = 0
            sampler_fn(fm, x0.clone(), high_shift_4, **kwargs)
            self.assertEqual(calls[0], 3)

            calls[0] = 0
            sampler_fn(fm, x0.clone(), linear_4, **kwargs)
            self.assertEqual(calls[0], 2)

        # 3. On Pass-2 [0.71, 0.56, 0.0] with sigma_max=1.0, fovea_detail=0.35 fires (0.71, 0.56 in [0.04, 0.78])
        target = torch.zeros((1, 4, 16, 16))
        target[:, :, :, :8] = 2.0
        fm_p2 = _FlowModel(target)
        out_off = fov_mod.sample_foveated_flow(
            fm_p2, x0_p2 := torch.zeros((1, 4, 16, 16)), pass2_sigs,
            eta=0.0, fovea_detail=0.0, fovea_eta=0.0, multistep_order=0.0,
            fovea_spatial_weight=0.25, disable=True,
        )
        out_on = fov_mod.sample_foveated_flow(
            fm_p2, x0_p2.clone(), pass2_sigs,
            eta=0.0, fovea_detail=0.35, fovea_eta=0.0, multistep_order=0.0,
            fovea_spatial_weight=0.25, disable=True,
        )
        self.assertFalse(torch.allclose(out_off, out_on))

    def test_foveated_higs_localization_raw_no_feedback_5d_and_compat(self):
        class _HiGSPatcher:
            def __init__(self):
                self.model = SimpleNamespace(model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow())
                self.callbacks = {}
                self.post_cfg = []
                self.disable_cfg1_flags = []

            def get_model_object(self, name):
                return getattr(self.model, name)

            def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
                self.post_cfg.append(fn)
                self.disable_cfg1_flags.append(disable_cfg1_optimization)

            def add_callback_with_key(self, ctype, key, fn):
                self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

            def clone(self):
                return _HiGSPatcher()

        # Backward compatibility + fovea_strength=0.0 bit-for-bit match + CFG=1.0 0-extra-NFE flag
        mp_base = _HiGSPatcher()
        mp_fov0 = _HiGSPatcher()
        higs_mod.apply_higs(mp_base, w_higs=0.5, eta=0.5, start_percent=0.0, end_percent=0.85)
        higs_mod.apply_higs(mp_fov0, w_higs=0.5, eta=0.5, start_percent=0.0, end_percent=0.85, fovea_strength=0.0)
        self.assertEqual(mp_fov0.disable_cfg1_flags, [False])

        d0 = torch.zeros((1, 4, 16, 16))
        yy, xx = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        checker = ((yy + xx) % 2 * 2 - 1).float()
        d1 = torch.zeros((1, 4, 16, 16))
        d1[:, :, :, :8] = checker[:, :8]
        d1[:, :, :, 8:] = 0.1 * checker[:, 8:]

        mp_base.post_cfg[0]({"denoised": d0, "sigma": torch.tensor([1.0])})
        mp_fov0.post_cfg[0]({"denoised": d0, "sigma": torch.tensor([1.0])})
        out_base = mp_base.post_cfg[0]({"denoised": d1, "sigma": torch.tensor([0.5])})
        out_fov0 = mp_fov0.post_cfg[0]({"denoised": d1, "sigma": torch.tensor([0.5])})
        self.assertTrue(torch.allclose(out_base, out_fov0))

        # Node patch backward compatibility (old positional/kwarg call without new args)
        node = higs_mod.AutoRoundHiGS()
        patched = node.patch(mp_base, w_higs=0.35, eta=0.5, start_percent=0.0, end_percent=0.85)[0]
        self.assertEqual(len(patched.post_cfg), 1)
        self.assertEqual(patched.disable_cfg1_flags, [False])

        # Spatial localization (4D and 5D), smooth background floor, sigma window, raw no-feedback
        for shape in ((1, 4, 16, 16), (1, 4, 2, 16, 16)):
            mp_f = _HiGSPatcher()
            higs_mod.apply_higs(
                mp_f,
                w_higs=0.8,
                eta=0.5,
                start_percent=0.0,
                end_percent=0.85,
                fovea_strength=1.0,
                fovea_spatial_weight=0.25,
            )
            fn = mp_f.post_cfg[0]

            raw0 = torch.zeros(shape)
            raw1 = torch.zeros(shape)
            raw2 = torch.zeros(shape)
            # Active left half (large step change + texture) vs quiet right half (small uniform texture)
            if len(shape) == 4:
                raw1[:, :, :, :8] = checker[:, :8] * 2.0
                raw1[:, :, :, 8:] = checker[:, 8:] * 0.2
                raw2[:, :, :, :8] = checker[:, :8] * 4.0
                raw2[:, :, :, 8:] = checker[:, 8:] * 0.4
            else:
                raw1[:, :, :, :, :8] = checker[:, :8] * 2.0
                raw1[:, :, :, :, 8:] = checker[:, 8:] * 0.2
                raw2[:, :, :, :, :8] = checker[:, :8] * 4.0
                raw2[:, :, :, :, 8:] = checker[:, 8:] * 0.4

            seen = []
            orig_mask = higs_mod.compute_fovea_mask

            def _spy_higs(d_arg, prev_arg=None, **kw):
                seen.append((d_arg.detach().clone(), None if prev_arg is None else prev_arg.detach().clone()))
                return orig_mask(d_arg, prev_arg, **kw)

            with mock.patch.object(higs_mod, "compute_fovea_mask", side_effect=_spy_higs):
                fn({"denoised": raw0, "sigma": torch.tensor([1.0])})
                out1 = fn({"denoised": raw1, "sigma": torch.tensor([0.5])})
                out2 = fn({"denoised": raw2, "sigma": torch.tensor([0.3])})
                # Past end_percent=0.85 (sigma=0.05 < end_sigma=0.15) -> untouched
                out_late = fn({"denoised": raw2, "sigma": torch.tensor([0.05])})

            self.assertTrue(torch.allclose(out_late, raw2))
            self.assertFalse(torch.allclose(out1, raw1))
            # Verify raw-tensor no-feedback: step 2 received raw1 (NOT out1) as prev_denoised
            self.assertTrue(torch.allclose(seen[1][0], raw1))
            self.assertTrue(torch.allclose(seen[2][1], raw1))
            self.assertFalse(torch.allclose(seen[2][1], out1))

            # Compare HiGS update ratio (|out2 - raw2| / |raw2|) on active left vs quiet right
            upd = (out2 - raw2).abs()
            if len(shape) == 4:
                left_ratio = float(upd[:, :, :, :4].mean() / raw2[:, :, :, :4].abs().mean())
                right_ratio = float(upd[:, :, :, 12:].mean() / raw2[:, :, :, 12:].abs().mean())
            else:
                left_ratio = float(upd[:, :, :, :, :4].mean() / raw2[:, :, :, :, :4].abs().mean())
                right_ratio = float(upd[:, :, :, :, 12:].mean() / raw2[:, :, :, :, 12:].abs().mean())
            self.assertGreater(left_ratio, right_ratio * 2.0)
            self.assertGreater(right_ratio, 0.0)

    def test_attn_saliency_fovea_hooks_cfg_reshape_cleanup_and_fallback(self):
        fov_mod = importlib.import_module(f"{_PKG_NAME}.samplers.foveated")

        # 1. Anima 4D & 5D mid-block discovery, token-to-latent reshape, normal + exception cleanup, 0 extra NFE
        class _MiniAnimaDM(torch.nn.Module):
            def __init__(self, fail_on_call=None):
                super().__init__()
                self.patch_spatial = 2
                self.patch_temporal = 1
                self.model_sampling = comfy.model_sampling.CONST()
                self.nfe = 0
                self.fail_on_call = fail_on_call
                self.blocks = torch.nn.ModuleList([
                    torch.nn.Module() for _ in range(3)
                ])
                for blk in self.blocks:
                    blk.self_attn = torch.nn.Identity()
                    blk.cross_attn = torch.nn.Identity()

            def forward(self, x, t, context=None, transformer_options=None, **kw):
                self.nfe += 1
                if self.fail_on_call is not None and self.nfe >= self.fail_on_call:
                    raise RuntimeError("boom")
                b = x.shape[0]
                is_5d = x.ndim == 5
                t_g = x.shape[2] if is_5d else 1
                h_g, w_g = x.shape[-2] // 2, x.shape[-1] // 2
                tok = torch.zeros((b, t_g * h_g * w_g, 16), device=x.device, dtype=torch.float32)
                # Make left half high-norm salient tokens
                tok_grid = tok.view(b, t_g, h_g, w_g, 16)
                tok_grid[:, :, :, : w_g // 2, :] = 3.0
                _ = self.blocks[1].cross_attn(tok)
                return 0.5 * x

        for shape in ((1, 4, 16, 16), (1, 4, 2, 12, 12)):
            dm = _MiniAnimaDM()
            sigmas = torch.tensor([1.0, 0.7, 0.4, 0.0])
            out = fov_mod.sample_foveated_flow(
                dm,
                torch.randn(shape),
                sigmas,
                eta=0.0,
                fovea_detail=0.25,
                fovea_attn_weight=0.35,
                disable=True,
            )
            self.assertEqual(dm.nfe, 3)  # 0 extra NFE
            self.assertFalse(torch.isnan(out).any())
            self.assertEqual(len(dm.blocks[1].cross_attn._forward_hooks), 0)
            self.assertEqual(len(dm._forward_pre_hooks), 0)

        # Exception cleanup inside sample_foveated_flow
        dm_fail = _MiniAnimaDM(fail_on_call=2)
        with self.assertRaises(RuntimeError):
            fov_mod.sample_foveated_flow(
                dm_fail,
                torch.randn((1, 4, 16, 16)),
                torch.tensor([1.0, 0.7, 0.4, 0.0]),
                fovea_attn_weight=0.35,
                disable=True,
            )
        self.assertEqual(len(dm_fail.blocks[1].cross_attn._forward_hooks), 0)
        self.assertEqual(len(dm_fail._forward_pre_hooks), 0)

        # 2. MOSS [img, txt] + Krea2 [txt, img] token slicing & NAG short-sequence rejection
        class _MiniMossDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_size = 1
                self.text_embedder = SimpleNamespace()
                self.rope = lambda *a, **kw: None
                self.shared_block_modulation = SimpleNamespace()
                self.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
                for lyr in self.layers:
                    lyr.proj = torch.nn.ModuleDict({"o": torch.nn.Identity()})

            def forward(self, x, t, context=None, transformer_options=None, **kw):
                b, _, h, w = x.shape
                img_len = h * w
                txt_len = context.shape[1]
                # Full [img, txt] sequence (left half salient) vs NAG short txt_neg sequence
                seq = torch.zeros((b, img_len + txt_len, 8))
                seq[:, :img_len, :].view(b, h, w, 8)[:, :, : w // 2, :] = 4.0
                seq[:, img_len:, :] = 99.0  # text tokens must be sliced out!
                _ = self.layers[1].proj["o"](seq)
                _ = self.layers[1].proj["o"](torch.ones((b, txt_len, 8)) * 50.0)
                return x

        dm_moss = _MiniMossDM()
        with higs_mod.AttnSaliencyScope.from_model(dm_moss) as sc_moss:
            sc_moss.begin_step()
            dm_moss(torch.zeros((1, 4, 8, 8)), torch.tensor([1.0]), context=torch.zeros((1, 5, 8)))
            sal_moss = sc_moss.pop_saliency((1, 4, 8, 8))
            self.assertIsNotNone(sal_moss)
            self.assertEqual(sal_moss.shape, (1, 1, 8, 8))
            self.assertGreater(float(sal_moss[:, :, :, :4].mean()), float(sal_moss[:, :, :, 4:].mean()) + 2.0)
        self.assertEqual(len(dm_moss.layers[1].proj["o"]._forward_hooks), 0)

        class _MiniKrea2DM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch = 2
                self.txtfusion = SimpleNamespace()
                self.txtmlp = SimpleNamespace()
                self._unpack_context = lambda c: c
                self.pe_embedder = SimpleNamespace()
                self.blocks = torch.nn.ModuleList([torch.nn.Module() for _ in range(3)])
                for blk in self.blocks:
                    blk.attn = SimpleNamespace(wo=torch.nn.Identity())

            def forward(self, x, t, context=None, transformer_options=None, **kw):
                b, _, h, w = x.shape
                h_g, w_g = h // 2, w // 2
                img_len = h_g * w_g
                txt_len = context.shape[1]
                seq = torch.zeros((b, txt_len + img_len, 8))
                seq[:, :txt_len, :] = 99.0
                seq[:, txt_len:, :].view(b, h_g, w_g, 8)[:, :, : w_g // 2, :] = 5.0
                _ = self.blocks[1].attn.wo(seq)
                _ = self.blocks[1].attn.wo(torch.ones((b, txt_len, 8)) * 50.0)
                return x

        dm_krea = _MiniKrea2DM()
        with higs_mod.AttnSaliencyScope.from_model(dm_krea) as sc_krea:
            sc_krea.begin_step()
            dm_krea(torch.zeros((1, 4, 16, 16)), torch.tensor([1.0]), context=torch.zeros((1, 6, 8)))
            sal_krea = sc_krea.pop_saliency((1, 4, 16, 16))
            self.assertIsNotNone(sal_krea)
            self.assertEqual(sal_krea.shape, (1, 1, 16, 16))
            self.assertGreater(float(sal_krea[:, :, :, :8].mean()), float(sal_krea[:, :, :, 8:].mean()) + 2.0)
        self.assertEqual(len(dm_krea.blocks[1].attn.wo._forward_hooks), 0)

        # 3. Conditional-only CFG capture (split & batched [uncond, cond])
        dm_cfg = _MiniAnimaDM()
        with higs_mod.AttnSaliencyScope.from_model(dm_cfg) as sc_cfg:
            # Split uncond pass -> ignored
            sc_cfg.begin_step()
            dm_cfg(torch.zeros((1, 4, 8, 8)), torch.tensor([1.0]), transformer_options={"cond_or_uncond": [1]})
            self.assertIsNone(sc_cfg.pop_saliency((1, 4, 8, 8)))

            # Batched [uncond, cond] pass -> extracts only cond slice (index 1)
            sc_cfg.begin_step()
            x_batched = torch.zeros((2, 4, 8, 8))
            tok_b = torch.zeros((2, 16, 8))
            tok_b[0] = 100.0  # uncond noise
            tok_b[1].view(4, 4, 8)[:, :2, :] = 6.0  # cond left half salient
            dm_cfg._forward_pre_hooks[next(iter(dm_cfg._forward_pre_hooks))](
                dm_cfg, (x_batched, torch.tensor([1.0])), {"transformer_options": {"cond_or_uncond": [1, 0]}}
            )
            dm_cfg.blocks[1].cross_attn(tok_b)
            sal_b = sc_cfg.pop_saliency((1, 4, 8, 8))
            self.assertIsNotNone(sal_b)
            self.assertEqual(sal_b.shape, (1, 1, 8, 8))
            self.assertLess(float(sal_b.max()), 50.0)  # uncond (~282) was excluded
            self.assertLess(float(sal_b[:, :, :, 6:].mean()), 0.01)
            self.assertGreater(float(sal_b[:, :, :, :2].mean()), 10.0)

        # 4. HiGS APPLY_MODEL wrapper cleanup + 0 extra NFE + unknown architecture graceful fallback
        class _MiniPatcher:
            def __init__(self, dm_obj):
                self.model = SimpleNamespace(
                    model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow(),
                    diffusion_model=dm_obj,
                )
                self.wrappers = {}
                self.callbacks = {}
                self.post_cfg = []
                self.disable_cfg1_flags = []

            def get_model_object(self, name):
                return getattr(self.model, name)

            def set_model_sampler_post_cfg_function(self, fn, disable_cfg1_optimization=False):
                self.post_cfg.append(fn)
                self.disable_cfg1_flags.append(disable_cfg1_optimization)

            def add_callback_with_key(self, ctype, key, fn):
                self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

            def add_wrapper_with_key(self, wtype, key, fn):
                self.wrappers.setdefault(wtype, {}).setdefault(key, []).append(fn)

        dm_higs = _MiniAnimaDM()
        mp_h = _MiniPatcher(dm_higs)
        higs_mod.apply_higs(
            mp_h,
            w_higs=0.4,
            eta=0.5,
            start_percent=0.0,
            end_percent=0.85,
            fovea_strength=0.8,
            fovea_attn_weight=0.3,
        )
        self.assertEqual(mp_h.disable_cfg1_flags, [False])
        app_w = mp_h.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_higs_attn"][0]
        x_h = torch.zeros((1, 4, 16, 16))
        app_w(
            lambda xx, tt, cc, ctx, ctrl, to, **kw: dm_higs(xx, tt, context=ctx, transformer_options=to),
            x_h,
            torch.tensor([1.0]),
            None,
            torch.zeros((1, 4, 8)),
            None,
            {"cond_or_uncond": [0]},
        )
        self.assertEqual(dm_higs.nfe, 1)
        self.assertEqual(len(dm_higs.blocks[1].cross_attn._forward_hooks), 0)

        with self.assertRaises(RuntimeError):
            app_w(
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("wrapper boom")),
                x_h,
                torch.tensor([1.0]),
                None,
                torch.zeros((1, 4, 8)),
                None,
                {"cond_or_uncond": [0]},
            )
        self.assertEqual(len(dm_higs.blocks[1].cross_attn._forward_hooks), 0)

        # Unknown architecture fallback (no crash, 0 extra NFE)
        class _UnknownDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model_sampling = comfy.model_sampling.CONST()

            def forward(self, x, t, **kw):
                return 0.5 * x

        dm_unk = _UnknownDM()
        out_unk = fov_mod.sample_foveated_flow(
            dm_unk,
            torch.randn((1, 4, 16, 16)),
            torch.tensor([1.0, 0.5, 0.0]),
            fovea_attn_weight=0.4,
            disable=True,
        )
        self.assertFalse(torch.isnan(out_unk).any())
        mp_unk = _MiniPatcher(dm_unk)
        higs_mod.apply_higs(mp_unk, w_higs=0.4, fovea_strength=0.8, fovea_attn_weight=0.4)
        self.assertEqual(mp_unk.wrappers, {})


class _CFGCachePatcher:
    def __init__(self, ms=None):
        self.model = SimpleNamespace(
            model_sampling=ms or comfy.model_sampling.ModelSamplingDiscreteFlow()
        )
        self.wrappers = {}
        self.callbacks = {}

    def get_model_object(self, name):
        return getattr(self.model, name)

    def add_wrapper_with_key(self, wtype, key, fn):
        self.wrappers.setdefault(wtype, {})[key] = fn

    def add_callback_with_key(self, ctype, key, fn):
        self.callbacks.setdefault(ctype, {}).setdefault(key, []).append(fn)

    def clone(self):
        return _CFGCachePatcher(self.model.model_sampling)


class TestCFGCache(unittest.TestCase):
    def test_cfg_cache_registration_and_noop(self):
        self.assertIn("AutoRoundCFGCache", pkg.NODE_CLASS_MAPPINGS)
        self.assertIn("AutoRoundCFGCache", pkg.NODE_DISPLAY_NAME_MAPPINGS)

        mp_orig = SimpleNamespace(
            model=SimpleNamespace(model_sampling=comfy.model_sampling.ModelSamplingDiscreteFlow()),
            clone=lambda: None,
        )
        node = cfg_cache_mod.AutoRoundCFGCache()
        self.assertIs(
            node.patch(
                mp_orig,
                cache_interval=1,
                warmup_steps=2,
                start_percent=0.0,
                end_percent=1.0,
            )[0],
            mp_orig,
        )

    def test_cfg_cache_guidance_interval_and_cfg_function(self):
        import comfy.samplers

        mp = _CFGCachePatcher()
        cfg_cache_mod.apply_cfg_cache(
            mp,
            cache_interval=1,
            warmup_steps=1,
            start_percent=0.2,
            end_percent=0.7,
            extrapolate_scale=0.0,
            high_freq_boost=1.0,
        )
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.CALC_COND_BATCH]["autoround_cfg_cache"]
        calls = []

        def _exec(model, conds, x_in, timestep, model_options):
            calls.append((float(timestep.reshape(-1)[0].item()), conds[1] is not None))
            cond_out = x_in + 1.0
            uncond_out = (x_in - 2.0) if conds[1] is not None else None
            return [cond_out, uncond_out]

        ms = mp.get_model_object("model_sampling")
        s_before = float(ms.percent_to_sigma(0.1))
        s_inside = float(ms.percent_to_sigma(0.5))
        s_after = float(ms.percent_to_sigma(0.85))
        x = torch.zeros((1, 4, 8, 8))
        conds = [[{"c": 1}], [{"u": 1}]]

        out_before = wrapper(_exec, None, conds, x, torch.tensor([s_before]), {})
        self.assertEqual(calls[-1][1], False)
        self.assertTrue(torch.allclose(out_before[1], out_before[0]))
        cfg_before = comfy.samplers.cfg_function(None, out_before[0], out_before[1], 5.0, x, torch.tensor([s_before]))
        self.assertTrue(torch.allclose(cfg_before, out_before[0]))

        out_inside = wrapper(_exec, None, conds, x, torch.tensor([s_inside]), {})
        self.assertEqual(calls[-1][1], True)
        self.assertTrue(torch.allclose(out_inside[1], x - 2.0))

        out_after = wrapper(_exec, None, conds, x, torch.tensor([s_after]), {})
        self.assertEqual(calls[-1][1], False)
        self.assertTrue(torch.allclose(out_after[1], out_after[0]))

    def test_cfg_cache_interval_extrapolate_hfreq_reset_and_cleanup(self):
        import comfy.samplers

        mp = _CFGCachePatcher()
        cfg_cache_mod.apply_cfg_cache(
            mp,
            cache_interval=2,
            warmup_steps=2,
            start_percent=0.0,
            end_percent=1.0,
            extrapolate_scale=0.5,
            high_freq_boost=1.0,
        )
        wrapper = mp.wrappers[comfy.patcher_extension.WrappersMP.CALC_COND_BATCH]["autoround_cfg_cache"]
        calls = []

        def _exec(model, conds, x_in, timestep, model_options):
            s = float(timestep.reshape(-1)[0].item())
            has_u = conds[1] is not None
            calls.append((s, has_u))
            cond_out = torch.full_like(x_in, 10.0)
            delta_true = torch.full_like(x_in, 1.0 + (1.0 - s))
            uncond_out = (cond_out - delta_true) if has_u else None
            return [cond_out, uncond_out]

        x = torch.zeros((1, 4, 8, 8))
        conds = [[{"c": 1}], [{"u": 1}]]
        sigmas = [1.0, 0.8, 0.6, 0.4, 0.2]
        outs = [wrapper(_exec, None, conds, x, torch.tensor([s]), {}) for s in sigmas]

        # warmup=2 -> steps 0,1 full; step 2 cached; step 3 full; step 4 cached
        self.assertEqual([c[1] for c in calls], [True, True, False, True, False])

        # Step 2: delta_prev=1.2, delta_prev2=1.0, dt_ratio=1.0, extrapolate_scale=0.5 -> delta_est=1.3 -> uncond_est=8.7
        self.assertTrue(torch.allclose(outs[2][1], torch.full_like(x, 8.7), atol=1e-5))
        cfg_res = comfy.samplers.cfg_function(None, outs[2][0], outs[2][1], 4.0, x, torch.tensor([0.6]))
        self.assertTrue(torch.allclose(cfg_res, torch.full_like(x, 10.0 + 3.0 * 1.3), atol=1e-5))

        # Same-sigma multi-stage call at 0.2 must not advance step counter or corrupt state
        out_same = wrapper(_exec, None, conds, x, torch.tensor([0.2]), {})
        self.assertEqual(calls[-1][1], False)
        self.assertTrue(torch.allclose(out_same[1], outs[4][1], atol=1e-5))

        # uncond is None passthrough
        out_cfg1 = wrapper(_exec, None, [conds[0], None], x, torch.tensor([0.1]), {})
        self.assertIsNone(out_cfg1[1])

        # Higher sigma triggers automatic reset -> runs warmup full pass again
        wrapper(_exec, None, conds, x, torch.tensor([1.0]), {})
        self.assertEqual(calls[-1][1], True)

        # Shape change triggers automatic reset
        x_big = torch.zeros((1, 4, 16, 16))
        wrapper(_exec, None, conds, x_big, torch.tensor([0.8]), {})
        self.assertEqual(calls[-1][1], True)

        # High-frequency boost works cleanly for 4D and 5D tensors
        mp_hf = _CFGCachePatcher()
        cfg_cache_mod.apply_cfg_cache(
            mp_hf, cache_interval=2, warmup_steps=1, start_percent=0.0, end_percent=1.0,
            extrapolate_scale=0.0, high_freq_boost=1.2,
        )
        w_hf = mp_hf.wrappers[comfy.patcher_extension.WrappersMP.CALC_COND_BATCH]["autoround_cfg_cache"]

        def _exec_hf(model, conds, x_in, timestep, model_options):
            c = torch.zeros_like(x_in)
            u = -x_in if conds[1] is not None else None
            return [c, u]

        for shp in ((1, 4, 8, 8), (1, 4, 2, 8, 8)):
            xt = torch.randn(shp)
            w_hf(_exec_hf, None, conds, xt, torch.tensor([1.0]), {})
            out_hf = w_hf(_exec_hf, None, conds, xt, torch.tensor([0.5]), {})
            self.assertEqual(out_hf[1].shape, shp)
            self.assertFalse(torch.isnan(out_hf[1]).any())

        # Cleanup callback clears cached tensors
        self.assertIsNotNone(w_hf._state["delta_prev"])
        for cb in mp_hf.callbacks[comfy.patcher_extension.CallbacksMP.ON_CLEANUP]["autoround_cfg_cache"]:
            cb()
        self.assertIsNone(w_hf._state["delta_prev"])


class TestNimChat(unittest.TestCase):
    def test_v3_dynamic_combo_schema_and_provider_presets(self):
        import json
        from unittest import mock
        from comfy_api.latest import IO

        nim_mod = importlib.import_module(f"{_PKG_NAME}.nim_chat")
        self.assertTrue(issubclass(nim_mod.OpenAICompatChat, IO.ComfyNode))
        self.assertFalse(hasattr(pkg, "WEB_DIRECTORY"))

        info = nim_mod.OpenAICompatChat.GET_NODE_INFO_V1()
        prov_spec = info["input"]["required"]["provider"]
        self.assertEqual(prov_spec[0], "COMFY_DYNAMICCOMBO_V3")
        opts = {opt["key"]: opt["inputs"]["required"] for opt in prov_spec[1]["options"]}
        opts_opt = {opt["key"]: opt["inputs"].get("optional", {}) for opt in prov_spec[1]["options"]}

        expected_providers = [
            "NIM", "Groq", "OpenRouter", "AI Studio / Gemini",
            "OpenCode Go", "Mistral", "Local", "Custom",
        ]
        self.assertEqual(list(opts.keys()), expected_providers)

        # ONLY Local and Custom expose base_url; all input IDs are slug-unique across providers
        seen_ids = set()
        for pname in expected_providers:
            slug = nim_mod.PROVIDER_PRESETS[pname]["slug"]
            if pname in ("Local", "Custom"):
                self.assertIn(f"{slug}_base_url", opts[pname])
                self.assertEqual(opts[pname][f"{slug}_base_url"][1]["display_name"], "base_url")
            else:
                self.assertNotIn(f"{slug}_base_url", opts[pname])
            for key in list(opts[pname].keys()) + list(opts_opt[pname].keys()):
                self.assertNotIn(key, seen_ids)
                seen_ids.add(key)

        # Provider-specific reasoning widget names, defaults, and OpenRouter key default
        self.assertEqual(opts["OpenRouter"]["openrouter_api_key_env"][1]["default"], "OPENROUTER_API_KEY")
        self.assertEqual(opts["OpenRouter"]["openrouter_api_key_env"][1]["display_name"], "api_key_env")
        self.assertEqual(opts["OpenRouter"]["openrouter_reasoning_effort"][1]["display_name"], "reasoning.effort")
        self.assertIn("xhigh", opts["OpenRouter"]["openrouter_reasoning_effort"][1]["options"])
        self.assertIn("gemini_thinking_level", opts["AI Studio / Gemini"])
        self.assertEqual(opts["AI Studio / Gemini"]["gemini_thinking_level"][1]["display_name"], "thinking_level")
        self.assertIn("mistral_prompt_mode", opts["Mistral"])
        self.assertIn("local_api_key_env", opts_opt["Local"])

        captured = []

        class _FakeResp:
            def __init__(self, body_dict):
                self._raw = json.dumps(body_dict).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=120):
            captured.append((req.full_url, dict(req.header_items()), json.loads(req.data.decode("utf-8"))))
            if req.full_url.endswith(":generateContent"):
                return _FakeResp({
                    "candidates": [{
                        "content": {
                            "parts": [
                                {"text": "gem thought", "thought": True},
                                {"text": "gem answer"},
                            ]
                        },
                        "finishReason": "STOP",
                    }]
                })
            if "mistral.ai" in req.full_url:
                return _FakeResp({
                    "choices": [{
                        "message": {
                            "content": [
                                {"type": "thinking", "thinking": [{"type": "text", "text": "mistral trace"}]},
                                {"type": "text", "text": "mistral answer"},
                            ]
                        }
                    }]
                })
            return _FakeResp({"choices": [{"message": {"content": "<think>step1</think>final answer", "reasoning_content": ""}}]})

        big_seed = 0x1_0000_0042  # > int32 max

        with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            for prov, preset in nim_mod.PROVIDER_PRESETS.items():
                slug = preset["slug"]
                env_name = preset["api_key_env"] or "CUSTOM_TEST_KEY"
                prev_val = os.environ.get(env_name)
                os.environ[env_name] = "test-secret"
                try:
                    prov_dict = {
                        "provider": prov,
                        f"{slug}_model": preset["model"] or "my-model",
                        f"{slug}_api_key_env": "" if prov == "Local" else env_name,
                    }
                    if prov == "Local":
                        prov_dict[f"{slug}_base_url"] = "http://localhost:8080/v1"
                    elif prov == "Custom":
                        prov_dict[f"{slug}_base_url"] = "https://example.com/openai"

                    if prov == "OpenRouter":
                        prov_dict[f"{slug}_reasoning_effort"] = "xhigh"
                    elif prov == "AI Studio / Gemini":
                        prov_dict[f"{slug}_thinking_level"] = "minimal"
                    elif prov == "Mistral":
                        prov_dict[f"{slug}_reasoning_effort"] = "high"
                        prov_dict[f"{slug}_prompt_mode"] = "reasoning"
                    else:
                        prov_dict[f"{slug}_reasoning_effort"] = "high"

                    out = nim_mod.OpenAICompatChat.execute(
                        prompt="hi",
                        system_prompt="sys",
                        provider=prov_dict,
                        temperature=0.7,
                        top_p=0.9,
                        max_tokens=512,
                        seed=big_seed,
                    )
                    text, reasoning = out[0], out[1]
                    if prov == "Mistral":
                        self.assertEqual(text, "mistral answer")
                        self.assertEqual(reasoning, "mistral trace")
                    elif prov == "AI Studio / Gemini":
                        self.assertEqual(text, "gem answer")
                        self.assertEqual(reasoning, "gem thought")
                    else:
                        self.assertEqual(text, "final answer")
                        self.assertEqual(reasoning, "step1")
                finally:
                    if prev_val is None:
                        os.environ.pop(env_name, None)
                    else:
                        os.environ[env_name] = prev_val

                url_sent, hdrs, payload = captured[-1]
                hdrs_l = {k.lower(): v for k, v in hdrs.items()}
                if prov == "Local":
                    self.assertEqual(url_sent, "http://localhost:8080/v1/chat/completions")
                    self.assertNotIn("authorization", hdrs_l)
                elif prov == "Custom":
                    self.assertEqual(url_sent, "https://example.com/openai/chat/completions")
                    self.assertEqual(hdrs_l.get("authorization"), "Bearer test-secret")
                elif prov == "AI Studio / Gemini":
                    self.assertEqual(
                        url_sent,
                        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
                    )
                    self.assertEqual(hdrs_l.get("x-goog-api-key"), "test-secret")
                    self.assertNotIn("authorization", hdrs_l)
                else:
                    self.assertEqual(url_sent, preset["url"])
                    self.assertEqual(hdrs_l.get("authorization"), "Bearer test-secret")

                if prov == "Mistral":
                    self.assertEqual(payload.get("random_seed"), 0x42)
                    self.assertNotIn("seed", payload)
                    self.assertEqual(payload.get("reasoning_effort"), "high")
                    self.assertEqual(payload.get("prompt_mode"), "reasoning")
                elif prov == "OpenRouter":
                    self.assertEqual(payload.get("seed"), 0x42)
                    self.assertEqual(payload.get("reasoning"), {"effort": "xhigh"})
                    self.assertNotIn("reasoning_effort", payload)
                elif prov == "AI Studio / Gemini":
                    gcfg = payload.get("generationConfig", {})
                    self.assertEqual(gcfg.get("seed"), 0x42)
                    self.assertEqual(gcfg.get("topP"), 0.9)
                    self.assertEqual(gcfg.get("maxOutputTokens"), 512)
                    self.assertEqual(
                        gcfg.get("thinkingConfig"),
                        {"thinkingLevel": "MINIMAL", "includeThoughts": True},
                    )
                    self.assertEqual(payload.get("systemInstruction"), {"parts": [{"text": "sys"}]})
                else:
                    self.assertEqual(payload.get("seed"), 0x42)
                    self.assertEqual(payload.get("reasoning_effort"), "high")

            # Also verify Gemini thinking_level="none" and "default"
            os.environ["GEMINI_API_KEY"] = "test-secret"
            try:
                for tl_val, expected_tcfg in [("none", {"thinkingBudget": 0}), ("default", None)]:
                    nim_mod.OpenAICompatChat.execute(
                        prompt="hi",
                        system_prompt="",
                        provider={
                            "provider": "AI Studio / Gemini",
                            "gemini_model": "models/gemini-4-hydrogen",
                            "gemini_api_key_env": "GEMINI_API_KEY",
                            "gemini_thinking_level": tl_val,
                        },
                        temperature=1.0,
                        top_p=0.95,
                        max_tokens=256,
                        seed=7,
                    )
                    u_g, _, p_g = captured[-1]
                    self.assertEqual(
                        u_g,
                        "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-hydrogen:generateContent",
                    )
                    self.assertEqual(p_g["generationConfig"].get("thinkingConfig"), expected_tcfg)
            finally:
                os.environ.pop("GEMINI_API_KEY", None)


class TestSAMTokAndRegionalXAttn(unittest.TestCase):
    def test_answer_part_and_text_to_codes(self):
        raw = "<think>reasoning <|mt_start|><|mt_0001|><|mt_2049|><|mt_end|></think>Here: <|mt_start|><|mt_0010|><|mt_2050|><|mt_end|><|mt_start|><|mt_0005|><|mt_0006|><|mt_end|><|mt_start|><|mt_0100|><|mt_2100|><|mt_end|><|im_end|>"
        ans = samtok_codec.answer_part(raw)
        self.assertTrue(ans.startswith("Here:"))
        codes = samtok_codec.text_to_codes(ans, codebook_size=2048, codebook_depth=2)
        # Second span (<|mt_0005|><|mt_0006|>) is malformed for depth 1 (0006 // 2048 != 1) and skipped
        self.assertEqual(codes, [[10, 2], [100, 52]])
        self.assertEqual(samtok_codec.text_to_codes("There is no such object in the image."), [])

    def test_convert_samtok_tokenizer_state_dict_exact_hiera_l_mapping(self):
        from transformers import Sam2Model

        cfg = samtok_codec.build_sam2_hiera_large_config()
        with torch.device("meta"):
            meta_sam2 = Sam2Model(cfg)
            expected_shapes = {k: tuple(v.shape) for k, v in meta_sam2.state_dict().items()}

        raw_sd = {}
        # Build synthetic raw state_dict with exact SAMTok-v2-Tokenizer key names + ignored training keys
        raw_sd["quantizer.codebooks.0.weight"] = torch.empty((2049, 256), device="meta")
        raw_sd["quantizer.codebooks.1.weight"] = torch.empty((2049, 256), device="meta")
        raw_sd["quantizer.codebooks.0.cluster_size_ema"] = torch.empty((2048,), device="meta")
        raw_sd["deconcate.0.weight"] = torch.empty((256,), device="meta")
        raw_sd["deconcate.0.bias"] = torch.empty((256,), device="meta")
        raw_sd["deconcate.1.weight"] = torch.empty((512, 256), device="meta")
        raw_sd["deconcate.1.bias"] = torch.empty((512,), device="meta")
        raw_sd["deconcate.3.weight"] = torch.empty((512, 512), device="meta")
        raw_sd["deconcate.3.bias"] = torch.empty((512,), device="meta")
        raw_sd["concate.0.weight"] = torch.empty((512,), device="meta")
        raw_sd["model.absent_box_token"] = torch.empty((1, 1, 256), device="meta")
        raw_sd["model.sam2_model.sam_mask_encoder.mask_tokens.weight"] = torch.empty((2, 256), device="meta")
        raw_sd["model.sam2_model.memory_attention.layers.0.norm1.weight"] = torch.empty((256,), device="meta")

        for k, shape in expected_shapes.items():
            if k == "no_memory_embedding":
                raw_sd["model.sam2_model.no_mem_embed"] = torch.empty(shape, device="meta")
            elif k in ("shared_image_embedding.positional_embedding", "prompt_encoder.shared_embedding.positional_embedding"):
                raw_sd["model.sam2_model.sam_prompt_encoder.pe_layer.positional_encoding_gaussian_matrix"] = torch.empty(shape, device="meta")
            elif k == "prompt_encoder.point_embed.weight":
                for i in range(4):
                    raw_sd[f"model.sam2_model.sam_prompt_encoder.point_embeddings.{i}.weight"] = torch.empty((1, 256), device="meta")
            elif k.startswith("prompt_encoder.mask_embed."):
                inv = {"conv1": "0", "layer_norm1": "1", "conv2": "3", "layer_norm2": "4", "conv3": "6"}
                comp, param = k[len("prompt_encoder.mask_embed."):].split(".")
                raw_sd[f"model.sam2_model.sam_prompt_encoder.mask_downscaling.{inv[comp]}.{param}"] = torch.empty(shape, device="meta")
            elif k.startswith("prompt_encoder."):
                raw_sd["model.sam2_model.sam_prompt_encoder." + k[len("prompt_encoder."):]] = torch.empty(shape, device="meta")
            elif k.startswith("vision_encoder.backbone.patch_embed.projection."):
                raw_sd["model.sam2_model.image_encoder.trunk.patch_embed.proj." + k[len("vision_encoder.backbone.patch_embed.projection."):]] = torch.empty(shape, device="meta")
            elif k.startswith("vision_encoder.backbone."):
                sub = k[len("vision_encoder.backbone."):]
                sub = sub.replace(".layer_norm1.", ".norm1.").replace(".layer_norm2.", ".norm2.")
                sub = sub.replace(".mlp.proj_in.", ".mlp.layers.0.").replace(".mlp.proj_out.", ".mlp.layers.1.")
                raw_sd["model.sam2_model.image_encoder.trunk." + sub] = torch.empty(shape, device="meta")
            elif k.startswith("vision_encoder.neck.convs."):
                parts = k[len("vision_encoder.neck.convs."):].split(".")
                raw_sd[f"model.sam2_model.image_encoder.neck.convs.{parts[0]}.conv.{parts[1]}"] = torch.empty(shape, device="meta")
            elif k.startswith("mask_decoder.transformer."):
                sub = k[len("mask_decoder.transformer."):]
                sub = sub.replace("layer_norm_final_attn.", "norm_final_attn.")
                sub = sub.replace(".layer_norm1.", ".norm1.").replace(".layer_norm2.", ".norm2.").replace(".layer_norm3.", ".norm3.").replace(".layer_norm4.", ".norm4.")
                sub = sub.replace(".mlp.proj_in.", ".mlp.layers.0.").replace(".mlp.proj_out.", ".mlp.layers.1.")
                sub = sub.replace(".o_proj.", ".out_proj.")
                raw_sd["model.sam2_model.sam_mask_decoder.transformer." + sub] = torch.empty(shape, device="meta")
            elif k.startswith("mask_decoder."):
                sub = k[len("mask_decoder."):]
                if sub.startswith("upscale_"):
                    inv = {"upscale_conv1": "0", "upscale_layer_norm": "1", "upscale_conv2": "3"}
                    comp, param = sub.split(".")
                    raw_sd[f"model.sam2_model.sam_mask_decoder.output_upscaling.{inv[comp]}.{param}"] = torch.empty(shape, device="meta")
                elif sub.startswith(("iou_prediction_head.", "pred_obj_score_head.", "output_hypernetworks_mlps.")):
                    sub = sub.replace(".proj_in.", ".layers.0.").replace(".layers.0.", ".layers.1.").replace(".proj_out.", ".layers.2.")
                    # Note: if .layers.0. was original, first replace turned proj_in->layers.0, then layers.0->layers.1; fix cleanly:
                    orig_sub = k[len("mask_decoder."):]
                    if ".proj_in." in orig_sub:
                        sub = orig_sub.replace(".proj_in.", ".layers.0.")
                    elif ".proj_out." in orig_sub:
                        sub = orig_sub.replace(".proj_out.", ".layers.2.")
                    else:
                        sub = orig_sub.replace(".layers.0.", ".layers.1.")
                    raw_sd["model.sam2_model.sam_mask_decoder." + sub] = torch.empty(shape, device="meta")
                else:
                    raw_sd["model.sam2_model.sam_mask_decoder." + sub] = torch.empty(shape, device="meta")

        sam2_sd, head_sd = samtok_codec.convert_samtok_tokenizer_state_dict(raw_sd)
        self.assertEqual(set(sam2_sd.keys()), set(expected_shapes.keys()))
        for k, exp_shape in expected_shapes.items():
            self.assertEqual(tuple(sam2_sd[k].shape), exp_shape, msg=f"Shape mismatch for {k}")
        self.assertIn("codebooks.0.weight", head_sd)
        self.assertIn("deconcate.3.bias", head_sd)

    def test_samtok_codec_tiny_decode_forward(self):
        from PIL import Image
        from transformers import Sam2Config

        tiny_cfg = Sam2Config(
            vision_config={
                "model_type": "sam2_vision_model",
                "backbone_channel_list": [64, 32, 16, 8],
                "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
                "fpn_hidden_size": 32,
                "fpn_kernel_size": 1,
                "fpn_stride": 1,
                "fpn_padding": 0,
                "fpn_top_down_levels": [2, 3],
                "num_feature_levels": 3,
                "backbone_config": {
                    "model_type": "sam2_hiera_det_model",
                    "hidden_size": 8,
                    "num_attention_heads": 1,
                    "num_channels": 3,
                    "image_size": [64, 64],
                    "embed_dim_per_stage": [8, 16, 32, 64],
                    "blocks_per_stage": [1, 1, 1, 1],
                    "global_attention_blocks": [],
                    "num_attention_heads_per_stage": [1, 1, 2, 2],
                    "window_size_per_stage": [4, 4, 4, 4],
                    "window_positional_embedding_background_size": [4, 4],
                    "patch_kernel_size": [3, 3],
                    "patch_stride": [4, 4],
                    "patch_padding": [1, 1],
                    "query_stride": [2, 2],
                    "num_query_pool_stages": 3,
                    "mlp_ratio": 2.0,
                },
            },
            prompt_encoder_config={
                "hidden_size": 32,
                "image_size": 64,
                "patch_size": 16,
                "mask_input_channels": 8,
                "num_point_embeddings": 4,
                "scale": 1,
            },
            mask_decoder_config={
                "hidden_size": 32,
                "mlp_dim": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "attention_downsample_rate": 2,
                "num_multimask_outputs": 3,
                "iou_head_depth": 2,
                "iou_head_hidden_dim": 32,
            },
        )
        # Override CODEC_RESOLUTION temporarily to 64 for fast CPU test
        with mock.patch.object(samtok_codec, "CODEC_RESOLUTION", 64):
            codec = samtok_codec.SAMTokCodec(
                sam2_config=tiny_cfg, codebook_size=16, codebook_depth=2, latent_dim=32, num_region_tokens=2
            )
            # Adjust deconcate width to 32 * 2 = 64 for tiny hidden_size=32
            codec.deconcate = torch.nn.Sequential(
                torch.nn.LayerNorm(32),
                torch.nn.Linear(32, 64),
                torch.nn.GELU(),
                torch.nn.Linear(64, 64),
            )
            codec.eval()
            img = Image.new("RGB", (48, 32), color=(128, 64, 200))
            logits = codec.decode_codes(img, [[1, 2], [3, 4]], output_size=(32, 48))
            self.assertEqual(tuple(logits.shape), (2, 32, 48))
            self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(tuple(codec.decode_codes(img, [], output_size=(32, 48)).shape), (0, 32, 48))

    def test_vlm_target_parser_postprocess_and_node_e2e(self):
        from PIL import Image

        parsed = samtok_vlm.parse_target_spec(
            "# comment\n\nhands :: clean detailed hands :: 1.5\nface :: sharp eyes\nxyz gizmo\n"
        )
        self.assertEqual(
            parsed,
            [
                {"target": "hands", "prompt": "clean detailed hands", "strength": 1.5},
                {"target": "face", "prompt": "sharp eyes", "strength": None},
                {"target": "xyz gizmo", "prompt": "", "strength": None},
            ],
        )

        raw_logits = torch.full((32, 32), -5.0)
        raw_logits[12:20, 12:20] = 5.0
        m_hard = samtok_vlm.postprocess_mask(raw_logits, threshold=0.0, dilate_px=2, feather_px=2)
        self.assertGreater(m_hard[10, 10].item(), 0.0)
        self.assertLess(m_hard[0, 0].item(), 1e-4)

        # decode_latent_to_pil with image and mock VAE (4D and 5D)
        img_t = torch.rand(1, 32, 48, 3)
        pils, hw = samtok_vlm.decode_latent_to_pil(image=img_t)
        self.assertEqual((len(pils), hw), (1, (32, 48)))

        mock_vae = SimpleNamespace(decode=lambda s: torch.rand(s.shape[0], 32, 48, 3))
        pils_v, hw_v = samtok_vlm.decode_latent_to_pil(latent={"samples": torch.zeros(1, 16, 1, 4, 6)}, vae=mock_vae)
        self.assertEqual((len(pils_v), hw_v), (1, (32, 48)))

        # End-to-end AutoRoundSAMTokRegions with mocked VLM + codec + CLIP
        self.assertEqual(samtok_vlm.format_segmentation_prompt("hands", "std"), "Please segment: hands")
        self.assertEqual(
            samtok_vlm.format_segmentation_prompt("hands", "multi"),
            "Segment all matching regions, or say none: hands",
        )
        self.assertEqual(
            samtok_vlm.format_segmentation_prompt("hands", "v2"),
            "Segment all matching COCO instances, or say none: hands",
        )
        self.assertEqual(samtok_vlm.format_segmentation_prompt("hands", "res"), "Please segment hands in this image.")

        seen_msgs = []
        seen_thinking = []
        seen_max_tokens = []

        class _DummyVLM:
            def __init__(self):
                self._p = torch.nn.Parameter(torch.zeros(1))
                self.calls = 0

            def parameters(self):
                return iter([self._p])

            def generate(self, **kwargs):
                self.calls += 1
                seen_max_tokens.append(kwargs.get("max_new_tokens"))
                return torch.cat([kwargs["input_ids"], torch.tensor([[100 + self.calls]])], dim=1)

        class _DummyProcessor:
            def apply_chat_template(self, messages, **kw):
                seen_msgs.append(messages[0])
                seen_thinking.append(kw.get("enable_thinking"))
                return SimpleNamespace(
                    input_ids=torch.ones((1, 4), dtype=torch.long),
                    to=lambda _dev: {"input_ids": torch.ones((1, 4), dtype=torch.long)},
                )

            def decode(self, ids, **_kw):
                val = int(ids[0].item())
                if val == 101:
                    return "<|mt_start|><|mt_0001|><|mt_2049|><|mt_end|>"
                return "There is no such object in the image."

        class _DummyCodec:
            codebook_size = 2048
            codebook_depth = 2

            def decode_codes(self, _pil, codes, output_size=None, **_kw):
                h, w = output_size
                out = torch.full((len(codes), h, w), -5.0)
                out[:, 4:12, 4:12] = 5.0
                return out

        class _DummyClip:
            def tokenize(self, text):
                return text

            def encode_from_tokens_scheduled(self, tokens):
                return [[torch.full((1, 3, 16), float(len(tokens))), {"source": tokens}]]

        node = samtok_init.AutoRoundSAMTokRegions()
        with (
            mock.patch.object(samtok_init, "get_or_load_samtok_vlm", return_value=(_DummyVLM(), _DummyProcessor())),
            mock.patch.object(samtok_init, "get_or_load_samtok_codec", return_value=_DummyCodec()),
            mock.patch.object(samtok_init, "offload_samtok_models") as off_mock,
        ):
            reg_cond, union_mask, preview = node.run(
                samtok_model="MSALabPKU/SAMTok-v2-2B",
                tokenizer_model="MSALabPKU/SAMTok-v2-Tokenizer",
                targets="hands :: clean fingers :: 1.4\nmissing_obj :: ignored",
                default_strength=1.0,
                dilate_px=0,
                feather_px=0,
                offload_to_cpu=True,
                image=torch.rand(1, 24, 32, 3),
                clip=_DummyClip(),
            )
        off_mock.assert_called_once()
        self.assertTrue(all("samtok_seg" not in m for m in seen_msgs))
        self.assertTrue(all(t is True for t in seen_thinking))
        self.assertTrue(all(mt >= 512 for mt in seen_max_tokens))
        self.assertEqual(len(reg_cond), 1)
        self.assertEqual(reg_cond[0][1]["source"], "clean fingers")
        self.assertAlmostEqual(reg_cond[0][1]["mask_strength"], 1.4, places=5)
        self.assertEqual(tuple(union_mask.shape), (1, 24, 32))
        self.assertEqual(tuple(preview.shape), (1, 24, 32, 3))
        self.assertGreaterEqual(float(preview.min().item()), 0.0)
        self.assertLessEqual(float(preview.max().item()), 1.0)

    def test_build_regional_attn_bias(self):
        import math

        m1 = torch.zeros((1, 4, 1))
        m1[:, 0, 0] = 1.0
        m1[:, 1, 0] = 0.25
        bias = samtok_xattn.build_regional_attn_bias(
            [m1], [1.5], global_len=3, reg_lens=[2], global_suppress=2.0, mask_mode="soft_log",
            device=torch.device("cpu"), dtype=torch.float32, batch_size=1,
        )
        self.assertEqual(tuple(bias.shape), (1, 1, 4, 5))
        self.assertAlmostEqual(bias[0, 0, 0, 0].item(), -2.0, places=5)
        self.assertAlmostEqual(bias[0, 0, 0, 3].item(), math.log(1.5), places=4)
        self.assertAlmostEqual(bias[0, 0, 1, 3].item(), math.log(0.25 * 1.5), places=4)
        self.assertLess(bias[0, 0, 2, 3].item(), -1000.0)

    def test_anima_regional_xattn_and_nag_composition_both_orders(self):
        class _DummyAnimaCrossAttn(torch.nn.Module):
            def __init__(self, dim=16, n_heads=2):
                super().__init__()
                self.n_heads = n_heads
                self.head_dim = dim // n_heads
                self.q_proj = torch.nn.Linear(dim, dim, bias=False)
                self.k_proj = torch.nn.Linear(dim, dim, bias=False)
                self.v_proj = torch.nn.Linear(dim, dim, bias=False)
                self.k_norm = torch.nn.Identity()
                self.output_proj = torch.nn.Linear(dim, dim, bias=False)

            def compute_qkv(self, x, context, rope_emb=None, transformer_options=None):
                b, lq, _ = x.shape
                lk = context.shape[1]
                q = self.q_proj(x).view(b, lq, self.n_heads, self.head_dim)
                k = self.k_norm(self.k_proj(context).view(b, lk, self.n_heads, self.head_dim))
                v = self.v_proj(context).view(b, lk, self.n_heads, self.head_dim)
                return q, k, v

            def forward(self, x, context=None, mask=None, rope_emb=None, transformer_options=None, **kwargs):
                q, k, v = self.compute_qkv(x, context, rope_emb=rope_emb, transformer_options=transformer_options)
                z = nag_anima.optimized_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), self.n_heads, mask=mask, skip_reshape=True)
                return self.output_proj(z)

        class _DummyAnimaBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.cross_attn = _DummyAnimaCrossAttn()

        class _DummyAnimaDM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_spatial = 2
                self.model_sampling = SimpleNamespace(percent_to_sigma=lambda p: 1.0 - float(p))
                self.blocks = torch.nn.ModuleList([_DummyAnimaBlock()])

            def preprocess_text_embeds(self, ctx, t5_ids=None, t5xxl_weights=None):
                return ctx

            def forward(self, x, timestep, context=None, transformer_options=None, **kwargs):
                b, _, h, w = x.shape
                tokens = F.avg_pool2d(x.mean(dim=1, keepdim=True), 2).expand(b, 16, h // 2, w // 2).flatten(2).transpose(1, 2)
                key = "diffusion_model.blocks.0.cross_attn.forward"
                fn = self._patcher.object_patches.get(key, self.blocks[0].cross_attn.forward)
                return fn(tokens, context=context, transformer_options=transformer_options)

        def _fake_opt_attn(q, k, v, heads, mask=None, skip_reshape=False, **_kw):
            # q: (B, H, Lq, D), k/v: (B, H, Lk, D)
            scale = q.shape[-1] ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if mask is not None:
                scores = scores + mask
            attn = torch.softmax(scores, dim=-1)
            out = torch.matmul(attn, v)
            return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)

        mask_reg = torch.zeros((1, 4, 4))
        mask_reg[:, :2, :2] = 1.0  # top-left quadrant only
        reg_cond = [[torch.ones((1, 2, 16)) * 2.0, {"mask": mask_reg, "mask_strength": 1.0}]]
        neg_cond = [[torch.ones((1, 2, 16)) * -1.0, {"mask": mask_reg, "mask_strength": 1.0}]]
        pos_ctx = torch.ones((1, 3, 16)) * 0.25
        x_in = torch.randn((1, 4, 8, 8))

        with (
            mock.patch.object(nag_anima, "optimized_attention", side_effect=_fake_opt_attn),
            mock.patch.object(samtok_xattn, "optimized_attention", side_effect=_fake_opt_attn),
        ):
            # Test 1: Regional-only vs baseline (unmasked quadrant differs only where mask==1, or matches global where mask==0)
            dm_base = _DummyAnimaDM()
            mp_base = _DummyAnimaPatcher(dm_base)
            dm_base._patcher = mp_base
            out_base = dm_base(x_in, torch.tensor([1.0]), context=pos_ctx, transformer_options={})

            # Test 2: Regional + NAG in both patch orders must produce identical output
            outputs = []
            for order in ("reg_first", "nag_first"):
                dm = _DummyAnimaDM()
                # Copy weights from dm_base so outputs are directly comparable
                dm.load_state_dict(dm_base.state_dict())
                mp = _DummyAnimaPatcher(dm)
                dm._patcher = mp
                if order == "reg_first":
                    samtok_xattn.apply_regional_xattn(mp, reg_cond, strength=1.0, start_percent=0.0, end_percent=1.0)
                    nag_anima.apply_anima_nag(mp, neg_cond, 3.0, 2.5, 0.5, 0.0, 1.0)
                else:
                    nag_anima.apply_anima_nag(mp, neg_cond, 3.0, 2.5, 0.5, 0.0, 1.0)
                    samtok_xattn.apply_regional_xattn(mp, reg_cond, strength=1.0, start_percent=0.0, end_percent=1.0)

                def _exec(x, t, c_concat=None, c_crossattn=None, control=None, to=None, **kw):
                    def _dm_exec(xx, tt, **dkw):
                        return dm(xx, tt, **dkw)
                    dm_wraps = [w for wl in mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL].values() for w in wl]
                    fn = _dm_exec
                    for w_fn in reversed(dm_wraps):
                        prev = fn
                        fn = (lambda wf, pf: lambda *a, **k: wf(pf, *a, **k))(w_fn, prev)
                    return fn(x, t, context=c_crossattn, transformer_options=to)

                app_wraps = [w for wl in mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL].values() for w in wl]
                run_fn = _exec
                for w_fn in reversed(app_wraps):
                    prev = run_fn
                    run_fn = (lambda wf, pf: lambda *a, **k: wf(pf, *a, **k))(w_fn, prev)
                out = run_fn(x_in, torch.tensor([0.5]), None, pos_ctx, None, {})
                outputs.append(out)

            torch.testing.assert_close(outputs[0], outputs[1], rtol=1e-5, atol=1e-5)
            # Unmasked bottom-right tokens (index 15 = row 3, col 3) must match out_base!
            torch.testing.assert_close(outputs[0][:, 15], out_base[:, 15], rtol=1e-5, atol=1e-5)
            # Masked top-left token (index 0) must differ from out_base!
            self.assertFalse(torch.allclose(outputs[0][:, 0], out_base[:, 0], atol=1e-4))

    def test_fovea_semantic_mask_integration(self):
        d_prev = torch.zeros(1, 16, 8, 8)
        d_cur = torch.randn(1, 16, 8, 8) * 0.2

        # Regression: semantic_mask=None matches existing behavior
        m_none = higs_mod.compute_fovea_mask(d_cur, d_prev, blur_passes=1, spatial_weight=0.25)
        m_zero_w = higs_mod.compute_fovea_mask(
            d_cur, d_prev, blur_passes=1, spatial_weight=0.25,
            semantic_mask=torch.ones(1, 16, 16), semantic_weight=0.0,
        )
        torch.testing.assert_close(m_none, m_zero_w)

        # All-zero semantic mask with semantic_weight=1.0 stays zero (no div-by-zero)
        m_all_zero = higs_mod.compute_fovea_mask(
            d_cur, None, blur_passes=1, spatial_weight=0.0,
            semantic_mask=torch.zeros(1, 16, 16), semantic_weight=1.0,
        )
        self.assertEqual(float(m_all_zero.max().item()), 0.0)

        # 5D semantic mask focuses energy on top-left corner at step 0
        sem = torch.zeros(1, 16, 16)
        sem[:, :8, :8] = 1.0
        d_5d = torch.zeros(1, 16, 1, 8, 8)
        m_5d = higs_mod.compute_fovea_mask(
            d_5d, None, blur_passes=1, spatial_weight=0.0,
            semantic_mask=sem, semantic_weight=1.0,
        )
        self.assertEqual(tuple(m_5d.shape), (1, 1, 1, 8, 8))
        self.assertGreater(float(m_5d[0, 0, 0, 1, 1].item()), 0.8)
        self.assertLess(float(m_5d[0, 0, 0, 6, 6].item()), 0.1)

        # SamplerFoveatedFlow accepts fovea_mask + fovea_mask_weight
        out = foveated_mod.SamplerFoveatedFlow.execute({"preset": "balanced"}, fovea_mask=sem, fovea_mask_weight=0.6)
        ks = out[0] if isinstance(out, tuple) else out.args[0]
        self.assertEqual(ks.extra_options["fovea_mask_weight"], 0.6)
        self.assertIs(ks.extra_options["fovea_mask"], sem)

    def test_w8a8_compressed_tensors_loader_and_patch(self):
        import json
        import tempfile
        from safetensors.torch import save_file
        from transformers import AutoModelForCausalLM, Qwen2Config

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. is_w8a8_compressed_tensors_folder detection checks
            cfg_w4 = {"quantization_config": {"quant_method": "auto-round", "bits": 4}}
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_w4, f)
            self.assertFalse(encoder_mod.is_w8a8_compressed_tensors_folder(tmpdir))

            cfg_fp8 = {
                "quantization_config": {
                    "quant_method": "compressed-tensors",
                    "config_groups": {"g0": {"weights": {"num_bits": 8, "type": "float"}}},
                }
            }
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_fp8, f)
            self.assertFalse(encoder_mod.is_w8a8_compressed_tensors_folder(tmpdir))

            # 2. Build a real tiny Qwen2 model (2 layers: layer 0 BF16, layer 1 INT8 compressed-tensors)
            qcfg = Qwen2Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            )
            ref_model = AutoModelForCausalLM.from_config(qcfg, dtype=torch.bfloat16)
            ref_model.eval()
            ref_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}

            # Quantize layer 1 linears to symmetric INT8 + (out, 1) scale + zero_point=0
            saved_sd = {}
            for k, v in ref_sd.items():
                if k.startswith("model.layers.1.") and k.endswith(".weight") and v.ndim == 2:
                    prefix = k[: -len(".weight")]
                    w_f = v.float()
                    sc = w_f.abs().amax(dim=1, keepdim=True).clamp(min=1e-6) / 127.0
                    w_i8 = (w_f / sc).round().clamp(-127, 127).to(torch.int8)
                    saved_sd[k] = w_i8
                    saved_sd[f"{prefix}.weight_scale"] = sc.to(torch.float32)
                    saved_sd[f"{prefix}.weight_zero_point"] = torch.zeros_like(sc, dtype=torch.int8)
                    # Update ref_sd to exact dequantized weights for numerical comparison
                    ref_sd[k] = (w_i8.float() * sc).to(torch.bfloat16)
                elif k != "lm_head.weight":
                    saved_sd[k] = v

            ref_model.load_state_dict(ref_sd, strict=False)
            save_file(saved_sd, os.path.join(tmpdir, "model.safetensors"))

            cfg_dict = qcfg.to_dict()
            cfg_dict["quantization_config"] = {
                "quant_method": "compressed-tensors",
                "config_groups": {
                    "group_0": {
                        "weights": {"num_bits": 8, "type": "int", "symmetric": True},
                        "input_activations": {"num_bits": 8, "type": "int", "dynamic": True},
                    }
                },
            }
            with open(os.path.join(tmpdir, "config.json"), "w") as f:
                json.dump(cfg_dict, f)
            with open(os.path.join(tmpdir, "generation_config.json"), "w") as f:
                json.dump({"max_new_tokens": 16}, f)

            self.assertTrue(encoder_mod.is_w8a8_compressed_tensors_folder(tmpdir))
            loaded = encoder_mod.load_w8a8_hf_model(tmpdir, AutoModelForCausalLM, torch.device("cpu"))
            self.assertIsInstance(loaded.model.layers[0].mlp.gate_proj, torch.nn.Linear)
            self.assertIsInstance(loaded.model.layers[1].mlp.gate_proj, w8_mod.HipW8A8Linear)
            self.assertEqual(loaded.model.layers[1].mlp.gate_proj.weight.dtype, torch.int8)
            self.assertEqual(loaded.model.layers[1].mlp.gate_proj.weight_scale.ndim, 1)
            self.assertEqual(loaded.model.layers[1].mlp.gate_proj.weight_scale.dtype, torch.float32)

            ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
            with torch.no_grad():
                out_ref = ref_model(ids).logits
                out_loaded = loaded(ids).logits
            torch.testing.assert_close(out_loaded, out_ref, rtol=1e-3, atol=1e-3)

            # Non-zero asymmetric zero_point must be rejected
            saved_bad = dict(saved_sd)
            saved_bad["model.layers.1.mlp.gate_proj.weight_zero_point"] = torch.ones_like(
                saved_bad["model.layers.1.mlp.gate_proj.weight_zero_point"]
            )
            save_file(saved_bad, os.path.join(tmpdir, "model.safetensors"))
            with self.assertRaises(ValueError):
                encoder_mod.load_w8a8_hf_model(tmpdir, AutoModelForCausalLM, torch.device("cpu"))

        # 3. _patch_autoround_clip_linears swaps pre-loaded mock W8A8 modules to HipW8A8Linear
        class _MockCTLinear(torch.nn.Module):
            def __init__(self, w_i8, sc, bias):
                super().__init__()
                self.register_buffer("weight", w_i8)
                self.register_buffer("weight_scale", sc)
                self.register_buffer("bias", bias)

        w_i8 = torch.randint(-64, 64, (8, 16), dtype=torch.int8)
        sc = torch.full((8, 1), 0.05, dtype=torch.float32)
        bias = torch.randn((8,), dtype=torch.bfloat16) * 0.1
        wrapper = torch.nn.Module()
        wrapper.proj = _MockCTLinear(w_i8, sc, bias)
        swapped = encoder_mod._patch_autoround_clip_linears(wrapper)
        self.assertEqual(swapped, 1)
        self.assertIsInstance(wrapper.proj, w8_mod.HipW8A8Linear)
        x_t = torch.randn((2, 16), dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(x_t, (w_i8.float() * sc).to(torch.bfloat16), bias)
        torch.testing.assert_close(wrapper.proj(x_t), expected, rtol=2e-2, atol=7e-2)

    def test_samtok_vlm_resize_and_shared_prefix_cache(self):
        from PIL import Image

        big = Image.new("RGB", (1344, 1776), color=(20, 40, 60))
        resized = samtok_vlm._resize_for_vlm(big, 512)
        self.assertEqual(max(resized.size), 512)
        self.assertEqual(resized.size, (387, 512))
        self.assertIs(samtok_vlm._resize_for_vlm(resized, 512), resized)

        seen_vlm_sizes = []
        seen_codec_sizes = []
        prefill_calls = []
        gen_caches = []

        class _DummyPrefixVLM:
            def __init__(self):
                self._p = torch.nn.Parameter(torch.zeros(1))
                self.model = SimpleNamespace(rope_deltas=torch.tensor([[3]]))
                self.calls = 0

            def parameters(self):
                return iter([self._p])

            def __call__(self, **kwargs):
                prefill_calls.append(kwargs["input_ids"].shape[1])
                return SimpleNamespace(past_key_values={"k": torch.ones(1, 2, 3)})

            def generate(self, **kwargs):
                self.calls += 1
                pkv = kwargs.get("past_key_values")
                gen_caches.append(pkv)
                if pkv is not None:
                    pkv["k"].add_(self.calls)  # Mutate clone; must not leak to prefix_cache
                return torch.cat([kwargs["input_ids"], torch.tensor([[200 + self.calls]])], dim=1)

        class _DummyProc:
            def apply_chat_template(self, messages, **_kw):
                img = messages[0]["content"][0]["image"]
                seen_vlm_sizes.append(img.size)
                txt = messages[0]["content"][1]["text"]
                # Shared prefix of length 20 followed by 2 target-specific tokens
                suffix = 1 if "hands" in txt else 2
                ids = torch.cat([torch.arange(1, 21, dtype=torch.long), torch.tensor([100 + suffix, 101])])
                return SimpleNamespace(
                    input_ids=ids.unsqueeze(0),
                    attention_mask=torch.ones((1, 22), dtype=torch.long),
                    pixel_values=torch.zeros((4, 12)),
                    image_grid_thw=torch.tensor([[1, 2, 2]]),
                    to=lambda _dev: {"input_ids": ids.unsqueeze(0), "attention_mask": torch.ones((1, 22), dtype=torch.long)},
                )

            def decode(self, ids, **_kw):
                return "<|mt_start|><|mt_0001|><|mt_2049|><|mt_end|>"

        class _DummyCodec:
            codebook_size = 2048
            codebook_depth = 2

            def decode_codes(self, pil, codes, output_size=None, **_kw):
                seen_codec_sizes.append(pil.size)
                h, w = output_size
                out = torch.full((len(codes), h, w), -5.0)
                out[:, 2:8, 2:8] = 5.0
                return out

        targets = samtok_vlm.parse_target_spec("hands\nface")
        masks, union_m, _ = samtok_vlm.segment_targets(
            _DummyPrefixVLM(),
            _DummyProc(),
            _DummyCodec(),
            big,
            targets,
            vlm_max_side=512,
        )
        self.assertEqual(len(masks), 2)
        self.assertEqual(seen_vlm_sizes, [(387, 512), (387, 512)])
        self.assertEqual(seen_codec_sizes, [(1344, 1776)])
        self.assertEqual(prefill_calls, [20])
        self.assertEqual(len(gen_caches), 2)
        # Ensure each generate got an isolated clone of prefix_cache (original was 1.0, clone 0 became 2.0, clone 1 became 3.0)
        self.assertEqual(float(gen_caches[0]["k"][0, 0, 0].item()), 2.0)
        self.assertEqual(float(gen_caches[1]["k"][0, 0, 0].item()), 3.0)
        self.assertEqual(tuple(union_m.shape), (1, 1776, 1344))

    def test_w8a8_gemv_and_qwen35_triton_kernels_gpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA/ROCm not available")

        dev = torch.device("cuda")
        torch.manual_seed(0)

        # 1. HipW8A8Linear M=1..4 GEMV kernel parity
        for M in (1, 2, 4):
            for N, K in ((512, 2048), (2048, 2048)):
                lin = w8_mod.HipW8A8Linear(K, N, bias=True).to(dev)
                w_i8 = torch.randint(-64, 64, (N, K), dtype=torch.int8, device=dev)
                w_sc = (torch.rand((N,), dtype=torch.float32, device=dev) * 0.05 + 0.01)
                bias = torch.randn((N,), dtype=torch.bfloat16, device=dev) * 0.1
                lin.weight.copy_(w_i8)
                lin.weight_scale.copy_(w_sc)
                lin.bias.copy_(bias)

                x = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
                y = lin(x)
                x_i8, x_sc = w8_mod.quantize_row_int8(x)
                y_ref = (
                    torch.matmul(x_i8.float(), w_i8.t().float()) * (x_sc[:, None] * w_sc[None, :])
                    + bias.float()[None, :]
                ).to(torch.bfloat16)
                torch.testing.assert_close(y, y_ref, rtol=1e-2, atol=2e-2)

        # 2. _invert_unit_tril_64 parity
        L_mat = (torch.randn((4, 64, 64), device=dev, dtype=torch.float32) * 0.1).tril(-1)
        L_full = L_mat + torch.eye(64, device=dev, dtype=torch.float32)
        rhs = torch.randn((4, 64, 32), device=dev, dtype=torch.float32)
        ref_sol = torch.linalg.solve_triangular(L_full, rhs, upper=False, unitriangular=True)
        triton_sol = q35_triton._invert_unit_tril_64(L_full) @ rhs
        torch.testing.assert_close(triton_sol, ref_sol, rtol=1e-4, atol=1e-4)

        # 3. Qwen3.5 Triton causal_conv1d + GatedDeltaNet parity against HF reference
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35

        orig_conv_fn = q35_triton._ORIG_FUNCS.get("causal_conv1d_fn", q35.causal_conv1d_fn)
        orig_conv_upd = q35_triton._ORIG_FUNCS.get("causal_conv1d_update", q35.causal_conv1d_update)
        orig_rec = q35_triton._ORIG_FUNCS.get("recurrent_gdn", q35.torch_recurrent_gated_delta_rule)
        orig_chunk = q35_triton._ORIG_FUNCS.get("chunk_gdn", q35.torch_chunk_gated_delta_rule)

        # causal_conv1d_fn
        x_c = torch.randn((2, 256, 75), device=dev, dtype=torch.bfloat16)
        w_c = torch.randn((256, 4), device=dev, dtype=torch.bfloat16)
        b_c = torch.randn((256,), device=dev, dtype=torch.bfloat16)
        y_c_ref = orig_conv_fn(x_c, w_c, bias=b_c, activation="silu")
        y_c_tri = q35_triton.triton_causal_conv1d_fn(x_c, w_c, bias=b_c, activation="silu")
        torch.testing.assert_close(y_c_tri, y_c_ref, rtol=2e-2, atol=2e-2)

        # causal_conv1d_update
        x_u = torch.randn((2, 256, 1), device=dev, dtype=torch.bfloat16)
        st_ref = torch.randn((2, 256, 4), device=dev, dtype=torch.bfloat16)
        st_tri = st_ref.clone()
        y_u_ref = orig_conv_upd(x_u, st_ref, w_c, bias=b_c, activation="silu")
        y_u_tri = q35_triton.triton_causal_conv1d_update(x_u, st_tri, w_c, bias=b_c, activation="silu")
        torch.testing.assert_close(y_u_tri, y_u_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(st_tri, st_ref, rtol=1e-4, atol=1e-4)

        # recurrent_gdn (L=1 and L=12 with initial_state)
        for L_rec in (1, 12):
            q_r = torch.randn((1, L_rec, 8, 128), device=dev, dtype=torch.bfloat16)
            k_r = torch.randn((1, L_rec, 8, 128), device=dev, dtype=torch.bfloat16)
            v_r = torch.randn((1, L_rec, 8, 128), device=dev, dtype=torch.bfloat16)
            g_r = -torch.rand((1, L_rec, 8), device=dev, dtype=torch.float32) * 0.2
            beta_r = torch.sigmoid(torch.randn((1, L_rec, 8), device=dev, dtype=torch.bfloat16))
            s0 = torch.randn((1, 8, 128, 128), device=dev, dtype=torch.float32) * 0.05
            o_ref, s_ref = orig_rec(
                q_r, k_r, v_r, g=g_r, beta=beta_r, initial_state=s0.clone(),
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            o_tri, s_tri = q35_triton.triton_recurrent_gated_delta_rule(
                q_r, k_r, v_r, g=g_r, beta=beta_r, initial_state=s0.clone(),
                output_final_state=True, use_qk_l2norm_in_kernel=True,
            )
            torch.testing.assert_close(o_tri, o_ref, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(s_tri, s_ref, rtol=1e-3, atol=1e-3)

        # chunk_gdn (non-multiple of 64: L=160)
        q_ch = torch.randn((1, 160, 8, 128), device=dev, dtype=torch.bfloat16)
        k_ch = torch.randn((1, 160, 8, 128), device=dev, dtype=torch.bfloat16)
        v_ch = torch.randn((1, 160, 8, 128), device=dev, dtype=torch.bfloat16)
        g_ch = -torch.rand((1, 160, 8), device=dev, dtype=torch.float32) * 0.2
        beta_ch = torch.sigmoid(torch.randn((1, 160, 8), device=dev, dtype=torch.bfloat16))
        o_ch_ref, s_ch_ref = orig_chunk(
            q_ch, k_ch, v_ch, g=g_ch, beta=beta_ch, chunk_size=64,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        o_ch_tri, s_ch_tri = q35_triton.triton_chunk_gated_delta_rule(
            q_ch, k_ch, v_ch, g=g_ch, beta=beta_ch, chunk_size=64,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(o_ch_tri, o_ch_ref, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(s_ch_tri, s_ch_ref, rtol=1e-2, atol=1e-2)

    def test_apply_exclusive_carveout(self):
        from PIL import Image

        face = torch.zeros((16, 16), dtype=torch.float32)
        face[1:13, 1:13] = 1.0  # large mask (area 144)

        hairpin = torch.zeros((16, 16), dtype=torch.float32)
        hairpin[2:5, 2:5] = 1.0
        hairpin[5, 2:5] = 0.5  # feathered edge inside face

        disjoint = torch.zeros((16, 16), dtype=torch.float32)
        disjoint[14:16, 14:16] = 1.0

        carved = samtok_vlm.apply_exclusive_carveout([face, hairpin, None, disjoint])
        c_face, c_pin, c_none, c_dis = carved
        self.assertIsNone(c_none)
        # Smaller hairpin stays completely intact
        torch.testing.assert_close(c_pin, hairpin)
        # Disjoint mask stays completely intact
        torch.testing.assert_close(c_dis, disjoint)
        # Face is carved cleanly inside hairpin, transitions at 0.5, stays 1.0 outside
        self.assertEqual(float(c_face[3, 3].item()), 0.0)
        self.assertAlmostEqual(float(c_face[5, 3].item()), 0.5, places=5)
        self.assertEqual(float(c_face[10, 10].item()), 1.0)

        # Also verify segment_targets keeps union_mask solid 1.0 across overlap when exclusive_regions=True
        class _DummyVLM:
            def __init__(self):
                self._p = torch.nn.Parameter(torch.zeros(1))

            def parameters(self):
                return iter([self._p])

            def generate(self, **kwargs):
                return torch.cat([kwargs["input_ids"], torch.tensor([[101]])], dim=1)

        class _DummyProc:
            def __init__(self):
                self.n = 0

            def apply_chat_template(self, messages, **_kw):
                self.n += 1
                idx = self.n
                return SimpleNamespace(
                    input_ids=torch.tensor([[1, 2, 3, idx]], dtype=torch.long),
                    to=lambda _dev: {"input_ids": torch.tensor([[1, 2, 3, idx]], dtype=torch.long)},
                )

            def decode(self, ids, **_kw):
                return "<|mt_start|><|mt_0001|><|mt_2049|><|mt_end|>"

        class _DummyCodec:
            codebook_size = 2048
            codebook_depth = 2

            def decode_codes(self, _pil, codes, output_size=None, **_kw):
                h, w = output_size
                out = torch.full((len(codes), h, w), -5.0)
                out[0, 2:14, 2:14] = 5.0  # big
                out[1, 4:7, 4:7] = 5.0    # small inside big
                return out

        im = Image.new("RGB", (16, 16))
        masks, union_m, _ = samtok_vlm.segment_targets(
            _DummyVLM(), _DummyProc(), _DummyCodec(), im,
            samtok_vlm.parse_target_spec("face\nhairpin"),
            exclusive_regions=True,
        )
        self.assertEqual(float(masks[0][5, 5].item()), 0.0)
        self.assertEqual(float(masks[1][5, 5].item()), 1.0)
        self.assertEqual(float(union_m[0, 5, 5].item()), 1.0)


class TestUpgradesAndPolish(unittest.TestCase):
    def test_moss_regional_xattn_and_nag_cooperation_both_orders(self):
        nag_pkg = importlib.import_module(f"{_PKG_NAME}.nag")
        reg_xattn = importlib.import_module(f"{_PKG_NAME}.samtok.regional_xattn")
        AutoRoundNAG = nag_pkg.AutoRoundNAG
        AutoRoundRegionalXAttn = reg_xattn.AutoRoundRegionalXAttn

        class _DummyMossLayer(torch.nn.Module):
            def __init__(self, d=32, heads=4):
                super().__init__()
                import comfy.ops
                self.num_heads = heads
                self.fused_qkv = False
                self.comfy_attention = None
                self.norm1 = comfy.ops.disable_weight_init.RMSNorm(d, eps=1e-6)
                self.norm2 = comfy.ops.disable_weight_init.RMSNorm(d, eps=1e-6)
                self.q_norm = comfy.ops.disable_weight_init.RMSNorm(d // heads, eps=1e-6)
                self.k_norm = comfy.ops.disable_weight_init.RMSNorm(d // heads, eps=1e-6)
                for n in (self.norm1, self.norm2, self.q_norm, self.k_norm):
                    torch.nn.init.ones_(n.weight)
                self.proj = torch.nn.ModuleDict({
                    "q": torch.nn.Linear(d, d, bias=False),
                    "k": torch.nn.Linear(d, d, bias=False),
                    "v": torch.nn.Linear(d, d, bias=False),
                    "o": torch.nn.Linear(d, d, bias=False),
                    "ffn_up_gate": torch.nn.Linear(d, 2 * d, bias=False),
                    "ffn_down": torch.nn.Linear(d, d, bias=False),
                })

            def forward(self, x, mod, pe, transformer_options=None, ref=None, ref_kv=None, kv_out=None, mask=None):
                return x

        class _DummyMossDM(torch.nn.Module):
            def __init__(self, d=32, heads=4):
                super().__init__()
                self.patch_size = 1
                self.shared_block_modulation = True
                self.layers = torch.nn.ModuleList([_DummyMossLayer(d, heads) for _ in range(2)])

            def rope(self, h, w, txt_len, dev, transformer_options, f_offset=0):
                n = h * w if (h and w) else txt_len
                return torch.eye(2, device=dev).view(1, 1, 1, 1, 2, 2).expand(1, n, 1, 4, 2, 2).contiguous()

            def text_embedder(self, cond, pe, transformer_options, mask=None):
                return cond

            def forward(self, x, timestep, context=None, transformer_options=None, **kwargs):
                b, c, h, w = x.shape
                img = torch.zeros((b, h * w, 32), device=x.device, dtype=x.dtype)
                seq = torch.cat([img, context], dim=1)
                mod = [torch.zeros((b, 1, 32), device=x.device, dtype=x.dtype) for _ in range(6)]
                pe = torch.eye(2, device=x.device, dtype=x.dtype).view(1, 1, 1, 1, 2, 2).expand(b, seq.shape[1], 1, 4, 2, 2).contiguous()
                for layer in self.layers:
                    seq = layer(seq, mod, pe, transformer_options=transformer_options)
                return seq[:, : h * w].transpose(1, 2).reshape(b, c, h, w)

        class _MossPatcher:
            def __init__(self):
                self.model = SimpleNamespace(
                    diffusion_model=_DummyMossDM(),
                    model_sampling=SimpleNamespace(percent_to_sigma=lambda p: 1.0 - float(p)),
                )
                self.model_options = {"transformer_options": {}}
                self.wrappers = {}
                self.callbacks = {}
                self.object_patches = {}

            def clone(self):
                p = _MossPatcher()
                p.model = self.model
                p.wrappers = {k: {wk: list(wv) for wk, wv in v.items()} for k, v in self.wrappers.items()}
                p.callbacks = {k: {ck: list(cv) for ck, cv in v.items()} for k, v in self.callbacks.items()}
                p.object_patches = dict(self.object_patches)
                return p

            def get_model_object(self, name):
                return getattr(self.model, name)

            def add_wrapper_with_key(self, kind, key, fn):
                self.wrappers.setdefault(kind, {}).setdefault(key, []).append(fn)

            def add_callback_with_key(self, kind, key, fn):
                self.callbacks.setdefault(kind, {}).setdefault(key, []).append(fn)

            def add_object_patch(self, key, fn):
                self.object_patches[key] = fn

        def _run_patched(patcher, x_lat, ctx):
            # Install object patches onto the dummy DM layers for execution
            dm = patcher.model.diffusion_model
            orig_fwds = {}
            for k, fn in patcher.object_patches.items():
                parts = k.split(".")
                if parts[0] == "diffusion_model" and parts[1] == "layers":
                    idx = int(parts[2])
                    orig_fwds[idx] = dm.layers[idx].forward
                    dm.layers[idx].forward = fn
            try:
                def _exec_dm(x_in, t_in, **kw):
                    return dm.forward(x_in, t_in, **kw)

                dm_wrap = _exec_dm
                for wlist in reversed(list(patcher.wrappers.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {}).values())):
                    for w in reversed(wlist):
                        dm_wrap = lambda x_i, t_i, _w=w, _n=dm_wrap, **kw: _w(_n, x_i, t_i, **kw)

                def _exec_apply(x_in, t_in, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kw):
                    return dm_wrap(x_in, t_in, context=c_crossattn, transformer_options=transformer_options)

                ap_wrap = _exec_apply
                for wlist in reversed(list(patcher.wrappers.get(comfy.patcher_extension.WrappersMP.APPLY_MODEL, {}).values())):
                    for w in reversed(wlist):
                        ap_wrap = lambda x_i, t_i, cc=None, ca=None, ctrl=None, to=None, _w=w, _n=ap_wrap, **kw: _w(_n, x_i, t_i, cc, ca, ctrl, to, **kw)

                return ap_wrap(x_lat, torch.tensor([0.5], device=x_lat.device), None, ctx, None, {})
            finally:
                for idx, orig in orig_fwds.items():
                    dm.layers[idx].forward = orig

        torch.manual_seed(42)
        m_mask = torch.zeros((1, 4, 4))
        m_mask[:, :2, :2] = 1.0
        reg_cond = [[torch.randn((1, 3, 32)), {"mask": m_mask}]]
        neg_cond = [[torch.randn((1, 3, 32)), {}]]
        x_lat = torch.randn((1, 32, 4, 4))
        ctx = torch.randn((1, 6, 32))

        # Order A: RegionalXAttn -> NAG (shared DM weights)
        base_p = _MossPatcher()
        m1, = AutoRoundRegionalXAttn().apply(base_p, reg_cond, strength=1.0, start_percent=0.0, end_percent=1.0, global_suppress=1.0)
        m1, = AutoRoundNAG().apply(m1, neg_cond, nag_scale=3.0, nag_tau=2.5, nag_alpha=0.25, start_percent=0.0, end_percent=1.0)
        self.assertTrue(any("diffusion_model.layers" in k for k in m1.object_patches))
        out1 = _run_patched(m1, x_lat, ctx)
        self.assertEqual(tuple(out1.shape), (1, 32, 4, 4))
        self.assertTrue(torch.isfinite(out1).all())

        # Order B: NAG -> RegionalXAttn (same DM weights -> identical output)
        m2, = AutoRoundNAG().apply(base_p.clone(), neg_cond, nag_scale=3.0, nag_tau=2.5, nag_alpha=0.25, start_percent=0.0, end_percent=1.0)
        m2, = AutoRoundRegionalXAttn().apply(m2, reg_cond, strength=1.0, start_percent=0.0, end_percent=1.0, global_suppress=1.0)
        self.assertTrue(any("diffusion_model.layers" in k for k in m2.object_patches))
        out2 = _run_patched(m2, x_lat, ctx)
        self.assertEqual(tuple(out2.shape), (1, 32, 4, 4))
        self.assertTrue(torch.allclose(out1, out2, atol=1e-4, rtol=1e-4))

        # RegionalXAttn-only on CUDA (verifies fixed moss_fused_res_norm_ffn_up_gate path)
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            base_p.model.diffusion_model.to(dev)
            m3, = AutoRoundRegionalXAttn().apply(base_p.clone(), reg_cond, strength=1.0, start_percent=0.0, end_percent=1.0, global_suppress=1.0)
            out3 = _run_patched(m3, x_lat.to(dev), ctx.to(dev))
            self.assertEqual(tuple(out3.shape), (1, 32, 4, 4))
            self.assertTrue(torch.isfinite(out3).all())

    def test_spatial_cache_priority_mask_anchor_stride_and_anima_slicing(self):
        sc_common = importlib.import_module(f"{_PKG_NAME}.spatial_cache.common")
        new_branch_state = sc_common.new_branch_state
        prepare_spatial_priority_mask = sc_common.prepare_spatial_priority_mask
        select_active_tokens = sc_common.select_active_tokens

        bstate = new_branch_state()
        bstate["prev_h"] = torch.zeros((1, 16 * 16, 8))
        bstate["step_idx"] = 2

        # Priority mask covers top-left 4x4 block (16 tokens)
        pm_raw = torch.zeros((1, 32, 32))
        pm_raw[:, :8, :8] = 1.0
        pm = prepare_spatial_priority_mask(pm_raw, 16, 16, torch.device("cpu"))
        self.assertIsNotNone(pm)
        self.assertEqual(int(pm.sum().item()), 16)

        select_active_tokens(
            bstate,
            torch.zeros((1, 16 * 16, 8)),
            16,
            16,
            threshold=0.85,
            min_ratio=0.125,
            max_ratio=0.5,
            warmup_steps=2,
            final_step_full=False,
            priority_mask=pm,
            anchor_stride=4,
        )
        active = set(bstate["active_idx"].tolist())
        # Every priority mask token must be active
        for idx in torch.nonzero(pm, as_tuple=False).squeeze(-1).tolist():
            self.assertIn(idx, active)
        # Rotating anchor_stride=4 at step=2 -> (r%4==2 and c%4==2) must also be active
        for r in range(2, 16, 4):
            for c in range(2, 16, 4):
                self.assertIn(r * 16 + c, active)

        # RegionalXAttn active -> inactive transition must flush delta_cache and force full refresh
        bstate2 = new_branch_state()
        bstate2["prev_h"] = torch.zeros((1, 16 * 16, 8))
        bstate2["step_idx"] = 2
        bstate2["delta_cache"][0] = torch.ones((1, 16 * 16, 8))
        select_active_tokens(
            bstate2, torch.zeros((1, 16 * 16, 8)), 16, 16,
            threshold=0.85, min_ratio=0.25, max_ratio=0.75, warmup_steps=2, final_step_full=False,
            cur_regional_active=True,
        )
        self.assertIsNotNone(bstate2["active_idx"])
        bstate2["step_idx"] = 3
        select_active_tokens(
            bstate2, torch.zeros((1, 16 * 16, 8)), 16, 16,
            threshold=0.85, min_ratio=0.25, max_ratio=0.75, warmup_steps=2, final_step_full=False,
            cur_regional_active=False,
        )
        self.assertIsNone(bstate2["active_idx"])
        self.assertEqual(len(bstate2["delta_cache"]), 0)

    def test_w4a16_m1_direct_gemv_and_qwen35_triton_kernels(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA/ROCm required")
        dev = torch.device("cuda")
        torch.manual_seed(11)

        # 1. W4A16 M=1 direct GEMV (N=4096 -> split_k == 1)
        w4 = w4_mod.TritonW4A16Linear(in_features=512, out_features=4096, group_size=128, bias=True).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.fill_(0x77777777)
        w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
        w4.bias.normal_(0.0, 0.01)

        x = torch.randn((1, 512), device=dev, dtype=torch.bfloat16) * 0.5
        got = w4(x)
        ref = torch.nn.functional.linear(x, w4.dequantize_weight().to(dev), w4.bias)
        self.assertEqual(tuple(got.shape), (1, 4096))
        self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.999)

        # 2. Qwen3.5 triton_rms_norm_gated & triton_swiglu
        q35_triton = importlib.import_module(f"{_PKG_NAME}.backends.qwen35_triton")
        triton_rms_norm_gated = q35_triton.triton_rms_norm_gated
        triton_swiglu = q35_triton.triton_swiglu

        hs = torch.randn((2, 16, 128), device=dev, dtype=torch.bfloat16) * 0.4
        gate = torch.randn((2, 16, 128), device=dev, dtype=torch.bfloat16) * 0.4
        weight = torch.randn((128,), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
        got_ng = triton_rms_norm_gated(hs, gate, weight, eps=1e-6)
        x_f = hs.float()
        x_n = (weight * (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16))
        ref_ng = (x_n * F.silu(gate.float())).to(torch.bfloat16)
        self.assertTrue(torch.allclose(got_ng, ref_ng, rtol=1e-2, atol=1e-2))

        up = torch.randn((2, 16, 128), device=dev, dtype=torch.bfloat16) * 0.4
        got_sw = triton_swiglu(gate, up)
        ref_sw = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
        self.assertTrue(torch.allclose(got_sw, ref_sw, rtol=1e-2, atol=1e-2))

    def test_streaming_loader_mixed_w4_w8_llm_compressor(self):
        import tempfile
        from safetensors.torch import save_file

        class _DummyMixedNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w4_lin = torch.nn.Linear(64, 64, bias=True)
                self.w8_lin = torch.nn.Linear(64, 64, bias=True)
                self.norm = torch.nn.LayerNorm(64)

        net = _DummyMixedNet()
        # W4A16 tensors
        qw = torch.randint(-(2**31), 2**31 - 1, (8, 64), dtype=torch.int32)
        sc4 = torch.rand((1, 64), dtype=torch.bfloat16) * 0.05
        qz = torch.full((1, 64 // 8), 0x77777777, dtype=torch.int32)
        b4 = torch.randn(64, dtype=torch.bfloat16) * 0.01
        # W8A8 llm_compressor tensors: (out, 1) weight_scale + zero weight_zero_point
        w8 = torch.randint(-127, 127, (64, 64), dtype=torch.int8)
        sc8 = torch.rand((64, 1), dtype=torch.float32) * 0.02 + 0.001
        zp8 = torch.zeros((64, 1), dtype=torch.int8)
        b8 = torch.randn(64, dtype=torch.bfloat16) * 0.01

        sd = {
            "model.diffusion_model.w4_lin.qweight": qw,
            "model.diffusion_model.w4_lin.scales": sc4,
            "model.diffusion_model.w4_lin.qzeros": qz,
            "model.diffusion_model.w4_lin.bias": b4,
            "model.diffusion_model.w8_lin.weight": w8,
            "model.diffusion_model.w8_lin.weight_scale": sc8,
            "model.diffusion_model.w8_lin.weight_zero_point": zp8,
            "model.diffusion_model.w8_lin.bias": b8,
            "model.diffusion_model.norm.weight": torch.ones(64, dtype=torch.bfloat16),
            "model.diffusion_model.norm.bias": torch.zeros(64, dtype=torch.bfloat16),
        }

        class _FakeCfg:
            def set_inference_dtype(self, *_args):
                pass

            def get_model(self, *_args):
                m = SimpleNamespace(
                    diffusion_model=_DummyMixedNet(),
                    register_state_dict_post_hook=lambda _fn: None,
                    eval=lambda: None,
                )
                return m

        with tempfile.TemporaryDirectory() as tmp:
            fpath = os.path.join(tmp, "mixed.safetensors")
            save_file(sd, fpath)
            with mock.patch("comfy.model_detection.model_config_from_unet", return_value=_FakeCfg()):
                base_m = loader_mod.load_autoround_base_model(fpath, "mixed.safetensors")
            dm = base_m.diffusion_model
            self.assertIsInstance(dm.w4_lin, patcher_mod.AutoRoundLinear)
            self.assertIsInstance(dm.w4_lin.qlinear, w4_mod.TritonW4A16Linear)
            self.assertIsInstance(dm.w8_lin, patcher_mod.AutoRoundLinear)
            self.assertIsInstance(dm.w8_lin.qlinear, w8_mod.HipW8A8Linear)
            self.assertEqual(tuple(dm.w8_lin.qlinear.weight_scale.shape), (64,))

    def test_multi_lora_stacked_r48_int8_down_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA/ROCm required")
        dev = torch.device("cuda")
        torch.manual_seed(19)
        K, N, M = 128, 128, 2048

        ql = w8_mod.HipW8A8Linear(K, N, bias=False).to(dev)
        ql.weight.random_(-127, 127)
        ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.02 + 0.001)
        ar = patcher_mod.AutoRoundLinear(ql).to(dev)
        # Stack 3 rank-16 LoRAs (total R = 48 <= 64)
        for _ in range(3):
            up = torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.02
            down = torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.02
            ar.patches.append((up, down, 16.0, 0.8))
        ar.merge_patches(device=dev)

        x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.4
        got = ar(x)
        w_eff = ql.dequantize_weight().to(dev).float()
        for up, down, alpha, st in ar.patches:
            w_eff = w_eff + (up.float() @ down.float()) * (alpha / 16.0 * st)
        ref = torch.nn.functional.linear(x.float(), w_eff).to(torch.bfloat16)
        self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.998)


if __name__ == "__main__":
    unittest.main()
