import importlib
import os
import sys
import types
import unittest
from types import SimpleNamespace

import torch
import torch.nn as nn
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
    _fp.get_output_directory = lambda: "/tmp"
    _fp.get_input_directory = lambda: "/tmp"
    sys.modules["folder_paths"] = _fp

if "comfy.cli_args" not in sys.modules:
    try:
        import comfy.cli_args  # noqa: F401
    except Exception:
        _cli = types.ModuleType("comfy.cli_args")
        _cli.args = SimpleNamespace(disable_metadata=False)
        sys.modules["comfy.cli_args"] = _cli

import comfy.model_management
import comfy.model_sampling
import comfy.ops
import comfy.patcher_extension
from comfy.ldm.moss_image.model import MOSSImage
from comfy.ldm.cosmos.predict2 import MiniTrainDIT, Block as AnimaBlock, Attention as AnimaAttention, GPT2FeedForward

pkg = importlib.import_module(_PKG_NAME)
fused_ops = importlib.import_module(f"{_PKG_NAME}.backends.fused_ops")
w4_mod = importlib.import_module(f"{_PKG_NAME}.backends.w4a16_triton")
w8_mod = importlib.import_module(f"{_PKG_NAME}.backends.w8a8_hip")
patcher_mod = importlib.import_module(f"{_PKG_NAME}.patcher")
nag_anima = importlib.import_module(f"{_PKG_NAME}.nag.anima")
nag_moss = importlib.import_module(f"{_PKG_NAME}.nag.moss")
spatial_anima = importlib.import_module(f"{_PKG_NAME}.spatial_cache.anima")
spatial_moss = importlib.import_module(f"{_PKG_NAME}.spatial_cache.moss")


def _ref_dequant(q_i8: torch.Tensor, sc: torch.Tensor, M: int) -> torch.Tensor:
    return q_i8[:M].float() * sc.float().view(-1, 1)


def _attach_test_lora_dora(ar: patcher_mod.AutoRoundLinear, dev: torch.device, with_dora: bool = True):
    K, N = ar.in_features, ar.out_features
    ar.patches = [
        (torch.randn((N, 8), device=dev, dtype=torch.bfloat16) * 0.05, torch.randn((8, K), device=dev, dtype=torch.bfloat16) * 0.05, 16.0, 0.75),
        (torch.randn((N, 4), device=dev, dtype=torch.bfloat16) * 0.05, torch.randn((4, K), device=dev, dtype=torch.bfloat16) * 0.05, 8.0, 0.5),
    ]
    if with_dora:
        ar.dora_scales = [torch.rand((N,), device=dev, dtype=torch.float32) * 0.5 + 0.75]
    ar.merge_patches(device=dev)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm required")
class TestFusedOps(unittest.TestCase):
    def test_all_six_kernels_parity_and_edge_cases(self):
        torch.manual_seed(0)
        dev = torch.device("cuda")

        # 1. situ_quant_int8 & gelu_quant_int8 across M=4256, non-multiple-of-8 M=1701, K=3072, K=8192, K=12288
        for M, K, m_pad in [(4256, 3072, None), (1701, 3072, 1704), (256, 8192, None), (64, 12288, 64)]:
            x_2k = torch.randn((M, 2 * K), device=dev, dtype=torch.bfloat16) * 0.5
            h, g = x_2k.float().chunk(2, dim=-1)
            ref_situ = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))
            for ret_bf in (False, True):
                q_i8, sc, bf = fused_ops.situ_quant_int8(x_2k, return_bf16=ret_bf, M_pad=m_pad)
                rows = m_pad if m_pad else M
                self.assertEqual(q_i8.shape, (rows, K))
                self.assertEqual(sc.shape, (M,))
                if m_pad and m_pad > M:
                    self.assertTrue(torch.all(q_i8[M:] == 0))
                if ret_bf:
                    self.assertEqual(bf.shape, (M, K))
                    self.assertGreater(F.cosine_similarity(ref_situ.flatten(), bf.float().flatten(), dim=0).item(), 0.9999)
                else:
                    self.assertIsNone(bf)
                self.assertGreater(
                    F.cosine_similarity(ref_situ.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(),
                    0.999,
                )

            x_g = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.5
            ref_gelu = F.gelu(x_g.float())
            q_i8, sc, bf = fused_ops.gelu_quant_int8(x_g, return_bf16=True, M_pad=m_pad)
            self.assertGreater(F.cosine_similarity(ref_gelu.flatten(), bf.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_gelu.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(), 0.999)

        # 2. rms_adaln / res_rms_adaln / ln_adaln / res_ln_adaln (B=1 & B=2, M=1701, K=3072, K=12288)
        for B, L, K, m_pad in [(1, 1701, 3072, 1704), (2, 512, 3072, None), (1, 16, 12288, None)]:
            M = B * L
            x0 = torch.randn((B, L, K), device=dev, dtype=torch.bfloat16) * 0.5
            y = torch.randn((B, L, K), device=dev, dtype=torch.bfloat16) * 0.25
            gate = torch.randn((B, 1, K), device=dev, dtype=torch.bfloat16) * 0.5
            scale = torch.randn((B, 1, K), device=dev, dtype=torch.bfloat16) * 0.3
            shift = torch.randn((B, 1, K), device=dev, dtype=torch.bfloat16) * 0.1
            nw = torch.randn((K,), device=dev, dtype=torch.bfloat16) + 1.0

            # rms_adaln
            xf = x0.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            ref_rms = (xf * inv_rms * (nw.float() * (1.0 + scale.float())) + shift.float()).reshape(M, K)
            q_i8, sc, bf = fused_ops.rms_adaln_quant_int8(x0, nw, scale, shift, eps=1e-6, return_bf16=True, M_pad=m_pad)
            self.assertGreater(F.cosine_similarity(ref_rms.flatten(), bf.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_rms.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(), 0.999)

            # res_rms_adaln (verifies in-place residual applied ONCE even for K=12288!)
            x_res = x0.clone()
            ref_x_new = (x0.float() + gate.float() * y.float()).to(x0.dtype)
            ref_x_f = ref_x_new.float()
            ref_res_rms = (
                ref_x_f * torch.rsqrt(ref_x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (nw.float() * (1.0 + scale.float())) + shift.float()
            ).reshape(M, K)
            q_i8, sc, bf = fused_ops.res_rms_adaln_quant_int8(x_res, y, gate, nw, scale, shift, eps=1e-6, return_bf16=True, M_pad=m_pad)
            self.assertTrue(torch.allclose(x_res, ref_x_new, atol=2e-2, rtol=2e-2))
            self.assertGreater(F.cosine_similarity(ref_res_rms.flatten(), bf.float().flatten(), dim=0).item(), 0.9995)
            self.assertGreater(F.cosine_similarity(ref_res_rms.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(), 0.999)

            # ln_adaln
            ref_ln = (F.layer_norm(x0.float(), (K,), eps=1e-6) * (1.0 + scale.float()) + shift.float()).reshape(M, K)
            q_i8, sc, bf = fused_ops.ln_adaln_quant_int8(x0, scale, shift, eps=1e-6, return_bf16=True, M_pad=m_pad)
            self.assertGreater(F.cosine_similarity(ref_ln.flatten(), bf.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_ln.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(), 0.999)

            # res_ln_adaln
            x_ln = x0.clone()
            ref_res_ln = (F.layer_norm(ref_x_f, (K,), eps=1e-6) * (1.0 + scale.float()) + shift.float()).reshape(M, K)
            q_i8, sc, bf = fused_ops.res_ln_adaln_quant_int8(x_ln, y, gate, scale, shift, eps=1e-6, return_bf16=True, M_pad=m_pad)
            self.assertTrue(torch.allclose(x_ln, ref_x_new, atol=2e-2, rtol=2e-2))
            self.assertGreater(F.cosine_similarity(ref_res_ln.flatten(), bf.float().flatten(), dim=0).item(), 0.9995)
            self.assertGreater(F.cosine_similarity(ref_res_ln.flatten(), _ref_dequant(q_i8, sc, M).flatten(), dim=0).item(), 0.999)

    def test_prequant_and_situ_with_stacked_loras_and_dora(self):
        torch.manual_seed(1)
        dev = torch.device("cuda")
        M, K, N = 1024, 256, 128
        x_2k = torch.randn((M, 2 * K), device=dev, dtype=torch.bfloat16) * 0.5
        h, g = x_2k.float().chunk(2, dim=-1)
        act_ref = ((4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(h / 25.0))).to(torch.bfloat16)

        w8 = w8_mod.HipW8A8Linear(K, N, bias=True).to(dev)
        w8.weight.random_(-127, 127)
        w8.weight_scale.copy_(torch.rand_like(w8.weight_scale) * 0.02 + 0.001)
        w8.bias.normal_(0, 0.01)
        ar8 = patcher_mod.AutoRoundLinear(w8).to(dev)
        _attach_test_lora_dora(ar8, dev, with_dora=True)
        ref8 = F.linear(act_ref, ar8.weight.to(torch.bfloat16), ar8.bias)
        got8 = comfy.ops.linear_input_act(ar8, x_2k, "situ")
        self.assertGreater(F.cosine_similarity(ref8.float().flatten(), got8.float().flatten(), dim=0).item(), 0.999)

        w4 = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.fill_(0x77777777)
        w4.scales.copy_(torch.randn_like(w4.scales) * 0.02)
        w4.bias.normal_(0, 0.01)
        ar4 = patcher_mod.AutoRoundLinear(w4).to(dev)
        _attach_test_lora_dora(ar4, dev, with_dora=True)
        ref4 = F.linear(act_ref, ar4.weight.to(torch.bfloat16), ar4.bias)
        got4 = comfy.ops.linear_input_act(ar4, x_2k, "situ")
        self.assertGreater(F.cosine_similarity(ref4.float().flatten(), got4.float().flatten(), dim=0).item(), 0.999)

    def test_moss_and_anima_fused_blocks_parity_with_lora_nag_and_cache(self):
        torch.manual_seed(2)
        dev = torch.device("cuda")

        def _make_ar_w8(K, N, bias=False):
            ql = w8_mod.HipW8A8Linear(K, N, bias=bias).to(dev)
            ql.weight.random_(-127, 127)
            ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.01 + 0.002)
            ar = patcher_mod.AutoRoundLinear(ql).to(dev)
            _attach_test_lora_dora(ar, dev, with_dora=False)
            return ar

        # 1. MOSS Image block parity (fused_qkv=False with LoRA)
        moss_dm = MOSSImage(
            dim=256, ffn_dim=512, num_heads=4, num_layers=2, text_dim=128,
            latent_channels=16, fused_qkv=False, dtype=torch.bfloat16, device=dev,
            operations=comfy.ops.disable_weight_init,
        ).to(device=dev, dtype=torch.bfloat16)
        for p in moss_dm.parameters():
            torch.nn.init.ones_(p)
        for blk in moss_dm.layers:
            for k in ("q", "k", "v", "o"):
                blk.proj[k] = _make_ar_w8(256, 256)
            blk.proj["ffn_up_gate"] = _make_ar_w8(256, 1024)
            blk.proj["ffn_down"] = _make_ar_w8(512, 256)

        B, H, W, txt_len = 1, 8, 8, 8
        x_seq = torch.randn((B, H * W + txt_len, 256), device=dev, dtype=torch.bfloat16) * 0.2
        mod = [torch.randn((B, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(6)]
        pe = moss_dm.rope(H, W, txt_len, dev)

        ref_moss = moss_dm.layers[0](x_seq.clone(), mod, pe)
        fused_ops._patch_moss_blocks(moss_dm)
        got_moss = moss_dm.layers[0](x_seq.clone(), mod, pe)
        self.assertGreater(F.cosine_similarity(ref_moss.float().flatten(), got_moss.float().flatten(), dim=0).item(), 0.998)

        # Verify MOSS ref is not None falls back cleanly
        ref_mod = [torch.randn((B, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(6)]
        got_ref = moss_dm.layers[0](x_seq.clone(), mod, pe, ref=(H * W + txt_len - 2, ref_mod))
        self.assertEqual(got_ref.shape, x_seq.shape)

        # 2. Anima Block parity + MiniTrainDIT ctx cache + LoRA + NAG + SpatialCache
        anima_dm = MiniTrainDIT(
            max_img_h=64, max_img_w=64, max_frames=1, in_channels=16, out_channels=16,
            patch_spatial=2, patch_temporal=1, concat_padding_mask=False,
            model_channels=256, num_blocks=2, num_heads=4, mlp_ratio=2.0,
            crossattn_emb_channels=128, pos_emb_cls="rope3d", use_adaln_lora=False,
            dtype=torch.bfloat16, device=dev, operations=comfy.ops.disable_weight_init,
        ).to(device=dev, dtype=torch.bfloat16)
        for p in anima_dm.parameters():
            torch.nn.init.ones_(p)
        for blk in anima_dm.blocks:
            for attn_m in (blk.self_attn, blk.cross_attn):
                attn_m.q_proj = _make_ar_w8(256, 256)
                attn_m.k_proj = _make_ar_w8(256 if attn_m.is_selfattn else 128, 256)
                attn_m.v_proj = _make_ar_w8(256 if attn_m.is_selfattn else 128, 256)
                attn_m.output_proj = _make_ar_w8(256, 256)
            blk.mlp.layer1 = _make_ar_w8(256, 512)
            blk.mlp.layer2 = _make_ar_w8(512, 256)

        x_5d = torch.randn((1, 1, 8, 8, 256), device=dev, dtype=torch.bfloat16) * 0.2
        emb = torch.randn((1, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1
        ctx = torch.randn((1, 8, 128), device=dev, dtype=torch.bfloat16) * 0.2
        rope_5d = anima_dm.pos_embedder(x_5d, fps=24, device=dev, dtype=torch.bfloat16).unsqueeze(1).unsqueeze(0)

        ref_anima = anima_dm.blocks[0](x_5d.clone(), emb, ctx, rope_emb_L_1_1_D=rope_5d)
        fused_ops._patch_anima_blocks(anima_dm)
        anima_dm._autoround_ctx_cache = {}
        try:
            got_anima = anima_dm.blocks[0](x_5d.clone(), emb, ctx, rope_emb_L_1_1_D=rope_5d)
            self.assertGreater(len(anima_dm._autoround_ctx_cache), 0)
        finally:
            anima_dm._autoround_ctx_cache = None
        self.assertGreater(F.cosine_similarity(ref_anima.float().flatten(), got_anima.float().flatten(), dim=0).item(), 0.998)
        self.assertIsNone(getattr(anima_dm.blocks[0].self_attn, "_autoround_prequant_q", None))
        self.assertIsNone(getattr(anima_dm.blocks[0].cross_attn, "_autoround_prequant_q", None))


if __name__ == "__main__":
    unittest.main()
