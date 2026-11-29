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

    def test_anima_rms_norm_rope_split_half_parity(self):
        torch.manual_seed(3)
        dev = torch.device("cuda")
        from comfy_kitchen.backends.eager.rope import rms_rope_split_half as eager_rms_rope

        for B, S, H, D in [(1, 64, 4, 64), (2, 128, 8, 128), (1, 1701, 16, 128)]:
            qkv = torch.randn((B, S, 3, H, D), device=dev, dtype=torch.bfloat16) * 0.5
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # non-contiguous strided views
            theta = torch.randn((1, S, 1, D // 2), device=dev, dtype=torch.float32)
            c, s = torch.cos(theta), torch.sin(theta)
            rope = torch.stack([torch.stack([c, -s], dim=-1), torch.stack([s, c], dim=-1)], dim=-2)
            qw = torch.randn((D,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0
            kw = torch.randn((D,), device=dev, dtype=torch.bfloat16) * 0.2 + 1.0

            ref_q, ref_k = eager_rms_rope(q, k, rope, qw, kw, 1e-6)
            got_q, got_k = fused_ops.rms_norm_rope_split_half(q, k, rope, qw, kw, eps=1e-6, output_bhsd=False)
            self.assertGreater(F.cosine_similarity(ref_q.float().flatten(), got_q.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_k.float().flatten(), got_k.float().flatten(), dim=0).item(), 0.9999)
            self.assertLess((ref_q.float() - got_q.float()).abs().max().item(), 4e-2)

            got_qb, got_kb, got_vb = fused_ops.rms_norm_rope_split_half(
                q, k, rope, qw, kw, eps=1e-6, output_bhsd=True, v=v
            )
            self.assertEqual(got_qb.shape, (B, H, S, D))
            self.assertTrue(got_qb.is_contiguous())
            self.assertTrue(got_vb.is_contiguous())
            self.assertTrue(torch.equal(got_vb, v.transpose(1, 2).contiguous()))
            self.assertGreater(F.cosine_similarity(ref_q.transpose(1, 2).float().flatten(), got_qb.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_k.transpose(1, 2).float().flatten(), got_kb.float().flatten(), dim=0).item(), 0.9999)

    def test_anima_horizontal_qkv_fusion_parity(self):
        torch.manual_seed(4)
        dev = torch.device("cuda")
        for use_w4 in (False, True):
            dm = MiniTrainDIT(
                max_img_h=64, max_img_w=64, max_frames=1, in_channels=16, out_channels=16,
                patch_spatial=2, patch_temporal=1, concat_padding_mask=False,
                model_channels=256, num_blocks=1, num_heads=4, mlp_ratio=2.0,
                crossattn_emb_channels=128, pos_emb_cls="rope3d", use_adaln_lora=False,
                dtype=torch.bfloat16, device=dev, operations=comfy.ops.disable_weight_init,
            ).to(device=dev, dtype=torch.bfloat16)
            for p in dm.parameters():
                torch.nn.init.ones_(p)
            sa = dm.blocks[0].self_attn
            for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
                if use_w4:
                    ql = w4_mod.TritonW4A16Linear(256, 256, group_size=128, bias=False).to(dev)
                    ql.qweight.random_(-(2**31), 2**31 - 1)
                    ql.qzeros.fill_(0x77777777)
                    ql.scales.copy_(torch.randn_like(ql.scales) * 0.02)
                else:
                    ql = w8_mod.HipW8A8Linear(256, 256, bias=False).to(dev)
                    ql.weight.random_(-127, 127)
                    ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.01 + 0.002)
                ar = patcher_mod.AutoRoundLinear(ql).to(dev)
                _attach_test_lora_dora(ar, dev, with_dora=True)
                setattr(sa, name, ar)

            B, H, W = 1, 32, 32  # M = 1024 so W4A8 can_use_prequant is True
            x_5d = torch.randn((B, 1, H, W, 256), device=dev, dtype=torch.bfloat16) * 0.2
            emb = torch.randn((B, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1
            ctx = torch.randn((B, 8, 128), device=dev, dtype=torch.bfloat16) * 0.2
            rope_5d = dm.pos_embedder(x_5d, fps=24, device=dev, dtype=torch.bfloat16).unsqueeze(1).unsqueeze(0)

            with torch.no_grad():
                ref = dm.blocks[0](x_5d.clone(), emb, ctx, rope_emb_L_1_1_D=rope_5d)
                fused_ops._patch_anima_blocks(dm)
                got = dm.blocks[0](x_5d.clone(), emb, ctx, rope_emb_L_1_1_D=rope_5d)
            self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.998)
            if not use_w4:
                # Verify zero extra weight storage: q/k/v weights share the single w_qkv storage
                w_qkv = sa._autoround_fused_qkv["w_qkv"]
                self.assertEqual(sa.q_proj.qlinear.weight.untyped_storage().data_ptr(), w_qkv.untyped_storage().data_ptr())
                self.assertEqual(sa.k_proj.qlinear.weight.untyped_storage().data_ptr(), w_qkv.untyped_storage().data_ptr())
                self.assertEqual(sa.v_proj.qlinear.weight.untyped_storage().data_ptr(), w_qkv.untyped_storage().data_ptr())

            # Clean fallback when attn1_patch is present
            called = []
            def _attn1_patch(q, k, v, pe=None, attn_mask=None, extra_options=None):
                called.append(True)
                return {"q": q, "k": k, "v": v, "pe": pe}
            with torch.no_grad():
                got_p = dm.blocks[0](x_5d.clone(), emb, ctx, rope_emb_L_1_1_D=rope_5d, transformer_options={"patches": {"attn1_patch": [_attn1_patch]}})
            self.assertEqual(len(called), 1)
            self.assertEqual(got_p.shape, x_5d.shape)

    def test_anima_cross_attn_kv_and_preprocess_step_cache(self):
        torch.manual_seed(5)
        dev = torch.device("cuda")
        from comfy.ldm.anima.model import Anima

        dm = Anima(
            max_img_h=64, max_img_w=64, max_frames=1, in_channels=16, out_channels=16,
            patch_spatial=2, patch_temporal=1, concat_padding_mask=False,
            model_channels=256, num_blocks=2, num_heads=4, mlp_ratio=2.0,
            crossattn_emb_channels=1024, pos_emb_cls="rope3d", use_adaln_lora=False,
            dtype=torch.bfloat16, device=dev, operations=comfy.ops.disable_weight_init,
        ).to(device=dev, dtype=torch.bfloat16)
        for p in dm.parameters():
            if p.dtype.is_floating_point:
                torch.nn.init.normal_(p, std=0.02)
        for blk in dm.blocks:
            for attn_m in (blk.self_attn, blk.cross_attn):
                for name in ("q_proj", "k_proj", "v_proj", "output_proj"):
                    in_f = getattr(attn_m, name).in_features
                    out_f = getattr(attn_m, name).out_features
                    ql = w8_mod.HipW8A8Linear(in_f, out_f, bias=False).to(dev)
                    ql.weight.random_(-127, 127)
                    ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.01 + 0.002)
                    ar = patcher_mod.AutoRoundLinear(ql).to(dev)
                    _attach_test_lora_dora(ar, dev, with_dora=False)
                    setattr(attn_m, name, ar)

        fused_ops.patch_fused_blocks(dm)

        llm_calls = [0]
        orig_llm = dm.llm_adapter.forward
        def _counted_llm(*args, **kwargs):
            llm_calls[0] += 1
            return orig_llm(*args, **kwargs)
        dm.llm_adapter.forward = _counted_llm

        kv_calls = [0]
        for blk in dm.blocks:
            orig_k_pq = blk.cross_attn.k_proj.forward_prequant
            def _make_ck(fn):
                def _w(*args, **kwargs):
                    kv_calls[0] += 1
                    return fn(*args, **kwargs)
                return _w
            blk.cross_attn.k_proj.forward_prequant = _make_ck(orig_k_pq)

        x = torch.randn((1, 16, 1, 16, 16), device=dev, dtype=torch.bfloat16) * 0.2
        t = torch.tensor([0.5], device=dev, dtype=torch.bfloat16)
        ctx = torch.randn((1, 8, 1024), device=dev, dtype=torch.bfloat16) * 0.2
        ids = torch.randint(0, 100, (1, 8), device=dev)

        # Step 0: populates preprocess_text_embeds + (k_pos, v_pos) cache
        out0 = dm(x, t, ctx, t5xxl_ids=ids)
        self.assertEqual(llm_calls[0], 1)
        self.assertEqual(kv_calls[0], 2)

        # Step 1: cloned tensors (simulating cast_to_device) -> 0 llm_adapter calls, 0 k_proj calls, bit-identical!
        out1 = dm(x, t, ctx.clone(), t5xxl_ids=ids.clone())
        self.assertEqual(llm_calls[0], 1)
        self.assertEqual(kv_calls[0], 2)
        self.assertTrue(torch.equal(out0, out1))

        # Step 1b: inside torch.inference_mode() (ComfyUI's execution mode -> inference tensors have no ._version)
        with torch.inference_mode():
            x_inf = x.clone()
            t_inf = t.clone()
            ctx_inf = ctx.clone()
            ids_inf = ids.clone()
            out_inf0 = dm(x_inf, t_inf, ctx_inf, t5xxl_ids=ids_inf)
            out_inf1 = dm(x_inf, t_inf, ctx_inf.clone(), t5xxl_ids=ids_inf.clone())
            self.assertEqual(llm_calls[0], 1)
            self.assertEqual(kv_calls[0], 2)
            self.assertTrue(torch.equal(out0, out_inf0))
            self.assertTrue(torch.equal(out0, out_inf1))

        # Step 2: modified context -> cache miss, recomputes
        ctx2 = torch.randn((1, 8, 1024), device=dev, dtype=torch.bfloat16) * 0.2
        out2 = dm(x, t, ctx2, t5xxl_ids=ids)
        self.assertEqual(llm_calls[0], 2)
        self.assertEqual(kv_calls[0], 4)
        self.assertFalse(torch.equal(out0, out2))

        # Explicit clear_fused_caches forces recompute
        fused_ops.clear_fused_caches(dm)
        out3 = dm(x, t, ctx, t5xxl_ids=ids)
        self.assertEqual(llm_calls[0], 3)
        self.assertEqual(kv_calls[0], 6)
        self.assertTrue(torch.equal(out0, out3))

        # Verify NAG + Anima KV caching compatibility
        class _DummyMS:
            def percent_to_sigma(self, p):
                return 1.0 - p
        class _DummyModel(nn.Module):
            def __init__(self, diffusion_model):
                super().__init__()
                self.diffusion_model = diffusion_model
                self.model_sampling = _DummyMS()
        mp = comfy.model_patcher.ModelPatcher(_DummyModel(dm), load_device=dev, offload_device="cpu")
        neg_cond = [[torch.randn((1, 8, 1024), device=dev, dtype=torch.bfloat16) * 0.2, {"t5xxl_ids": ids}]]
        self.assertTrue(nag_anima.apply_anima_nag(mp, neg_cond, 3.0, 2.5, 0.25, 0.0, 1.0))
        mp.patch_model()
        try:
            to = {}
            wrap_am = mp.wrappers[comfy.patcher_extension.WrappersMP.APPLY_MODEL]["autoround_nag"][0]
            wrap_dm = mp.wrappers[comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL]["autoround_nag"][0]
            def _run_nag_step(ctx_in):
                def _exec_dm(x_i, t_i, c_i, **kw):
                    return dm._forward(x_i, t_i, dm.preprocess_text_embeds(c_i, ids))
                def _exec_am(x_i, t_i, c_concat=None, c_crossattn=None, control=None, transformer_options=None, **kw):
                    return wrap_dm(_exec_dm, x_i, t_i, c_crossattn, transformer_options=transformer_options)
                return wrap_am(_exec_am, x, torch.tensor([0.5], device=dev), c_crossattn=ctx_in, transformer_options=to)
            nag0 = _run_nag_step(ctx)
            kv_before = kv_calls[0]
            nag1 = _run_nag_step(ctx.clone())
            self.assertEqual(kv_calls[0], kv_before)
            self.assertTrue(torch.equal(nag0, nag1))
        finally:
            mp.unpatch_model()

    def test_vae_group_norm_and_rms_norm_silu_parity_and_patching(self):
        torch.manual_seed(6)
        dev = torch.device("cuda")
        from comfy.ldm.wan.vae import RMS_norm as WanRMSNorm, ResidualBlock as WanResBlock
        from comfy.ldm.modules.diffusionmodules.model import ResnetBlock as LDMResnetBlock
        seedvr2d_mod = importlib.import_module(f"{_PKG_NAME}.seedvr2d")

        # 1. group_norm_silu parity across 4D, 5D (per_frame=False/True), dtypes, bias=None
        cases = [
            ((1, 128, 64, 64), 32, torch.bfloat16, True, False),
            ((2, 256, 33, 47), 32, torch.float16, True, False),
            ((1, 256, 256, 256), 32, torch.bfloat16, False, False),
            ((1, 128, 3, 32, 32), 32, torch.bfloat16, True, False),
            ((1, 128, 3, 32, 32), 32, torch.bfloat16, True, True),
        ]
        for shape, G, dt, act_silu, per_frame in cases:
            C = shape[1]
            x = torch.randn(shape, device=dev, dtype=dt) * 0.5
            w = torch.randn((C,), device=dev, dtype=dt) + 1.0
            b = torch.randn((C,), device=dev, dtype=dt) * 0.1
            if per_frame and x.ndim == 5:
                bt, c, t, h, w_s = x.shape
                ref = F.group_norm(x.transpose(1, 2).reshape(bt * t, c, h, w_s).float(), G, w.float(), b.float(), 1e-6).reshape(bt, t, c, h, w_s).transpose(1, 2)
            else:
                ref = F.group_norm(x.float(), G, w.float(), b.float(), 1e-6)
            if act_silu:
                ref = F.silu(ref)
            got = fused_ops.group_norm_silu(x, w, b, G, eps=1e-6, act_silu=act_silu, per_frame=per_frame)
            self.assertGreater(F.cosine_similarity(ref.flatten(), got.float().flatten(), dim=0).item(), 0.9999)
            self.assertLess((ref - got.float()).abs().max().item(), 4e-2 if dt == torch.bfloat16 else 2e-2)

        # bias=None & inplace=True (small single-pass and large two-stage)
        x_nb = torch.randn((1, 64, 32, 32), device=dev, dtype=torch.bfloat16)
        w_nb = torch.ones((64,), device=dev, dtype=torch.bfloat16)
        ref_nb = F.silu(F.group_norm(x_nb.float(), 16, w_nb.float(), None, 1e-6))
        got_nb = fused_ops.group_norm_silu(x_nb, w_nb, None, 16, eps=1e-6, act_silu=True)
        self.assertGreater(F.cosine_similarity(ref_nb.flatten(), got_nb.float().flatten(), dim=0).item(), 0.9999)

        for ip_shape in ((1, 32, 1, 8, 8), (1, 128, 1, 128, 128)):
            x_ip = torch.randn(ip_shape, device=dev, dtype=torch.bfloat16) * 0.5
            w_ip = torch.randn((ip_shape[1],), device=dev, dtype=torch.bfloat16) + 1.0
            b_ip = torch.randn((ip_shape[1],), device=dev, dtype=torch.bfloat16) * 0.1
            ref_ip = fused_ops.group_norm_silu(x_ip.clone(), w_ip, b_ip, 32, eps=1e-6, act_silu=True, per_frame=True, inplace=False)
            x_ptr = x_ip.data_ptr()
            got_ip = fused_ops.group_norm_silu(x_ip, w_ip, b_ip, 32, eps=1e-6, act_silu=True, per_frame=True, inplace=True)
            self.assertEqual(got_ip.data_ptr(), x_ptr)
            self.assertTrue(torch.equal(ref_ip, got_ip))

        # 2. rms_norm_channel_silu parity vs Wan RMS_norm
        for shape, images, bias_flag, act_silu in [
            ((1, 128, 64, 64), True, False, True),
            ((1, 128, 3, 32, 32), False, True, True),
            ((2, 64, 32, 48), True, True, False),
        ]:
            C = shape[1]
            wan_norm = WanRMSNorm(C, channel_first=True, images=images, bias=bias_flag).to(device=dev, dtype=torch.bfloat16)
            torch.nn.init.normal_(wan_norm.gamma, mean=1.0, std=0.2)
            if wan_norm.bias is not None:
                torch.nn.init.normal_(wan_norm.bias, std=0.1)
            x = torch.randn(shape, device=dev, dtype=torch.bfloat16) * 0.5
            ref = wan_norm(x)
            if act_silu:
                ref = F.silu(ref)
            got = fused_ops.rms_norm_channel_silu(x, wan_norm.gamma, wan_norm.bias, eps=1e-12, act_silu=act_silu)
            self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.9999)
            self.assertLess((ref.float() - got.float()).abs().max().item(), 8e-2)

        # 3. SeedVR2DVAE.patch_vae on Wan ResidualBlock & LDM ResnetBlock (branch isolation)
        class _MiniWanFSM(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = WanResBlock(64, 64)
        wan_fsm = _MiniWanFSM().to(device=dev, dtype=torch.bfloat16)
        for p in wan_fsm.parameters():
            torch.nn.init.normal_(p, std=0.05)
        for m in wan_fsm.modules():
            if isinstance(m, WanRMSNorm):
                torch.nn.init.ones_(m.gamma)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)
        x_w = torch.randn((1, 64, 1, 16, 16), device=dev, dtype=torch.bfloat16) * 0.2
        ref_w = wan_fsm.block(x_w)

        class _FakeVAE:
            def __init__(self, fsm):
                self.first_stage_model = fsm
            def clone(self):
                return _FakeVAE(self.first_stage_model)
            def decode(self, z):
                return self.first_stage_model.block(z)

        node = seedvr2d_mod.SeedVR2DVAE()
        vae_on, = node.patch_vae(_FakeVAE(wan_fsm), enabled=True)
        vae_off, = node.patch_vae(_FakeVAE(wan_fsm), enabled=False)
        got_on = vae_on.decode(x_w)
        got_off = vae_off.decode(x_w)
        self.assertGreater(F.cosine_similarity(ref_w.float().flatten(), got_on.float().flatten(), dim=0).item(), 0.999)
        self.assertTrue(torch.allclose(ref_w, got_off, atol=1e-4, rtol=1e-4))

        ldm_blk = LDMResnetBlock(in_channels=64, out_channels=64, temb_channels=0, fused_norm=False).to(device=dev, dtype=torch.bfloat16)
        for p in ldm_blk.parameters():
            torch.nn.init.normal_(p, std=0.05)
        for nm in (ldm_blk.norm1, ldm_blk.norm2):
            torch.nn.init.ones_(nm.weight)
            torch.nn.init.zeros_(nm.bias)
        x_l = torch.randn((1, 64, 32, 32), device=dev, dtype=torch.bfloat16) * 0.2
        ref_l = ldm_blk(x_l, None)
        self.assertGreater(fused_ops.patch_vae_fused_norms(ldm_blk), 0)
        got_l = ldm_blk(x_l, None)
        self.assertGreater(F.cosine_similarity(ref_l.float().flatten(), got_l.float().flatten(), dim=0).item(), 0.999)

        # 4. Qwen2DVAE duck-typed patching via SeedVR2DVAE
        class _QwenRMS2D(nn.Module):
            def __init__(self, dim, channel_first=True, bias=False):
                super().__init__()
                self.channel_first = channel_first
                self.scale = dim ** 0.5
                self.gamma = nn.Parameter(torch.ones((dim, 1, 1)))
                self.bias = nn.Parameter(torch.zeros((dim, 1, 1))) if bias else None
            def forward(self, x):
                return F.normalize(x, dim=1) * self.scale * self.gamma.to(x)

        class _QwenRes2D(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.norm1 = _QwenRMS2D(dim)
                self.conv1 = nn.Conv2d(dim, dim, 3, padding=1)
                self.norm2 = _QwenRMS2D(dim)
                self.dropout = nn.Dropout(0.0)
                self.conv2 = nn.Conv2d(dim, dim, 3, padding=1)
                self.conv_shortcut = nn.Identity()
            def forward(self, x):
                h = self.conv_shortcut(x)
                x = self.conv1(F.silu(self.norm1(x)))
                x = self.conv2(self.dropout(F.silu(self.norm2(x))))
                return x + h

        class _QwenDec2D(nn.Module):
            def __init__(self, dim=64):
                super().__init__()
                self.conv_in = nn.Conv2d(dim, dim, 3, padding=1)
                self.mid_block = _QwenRes2D(dim)
                self.up_blocks = nn.ModuleList([_QwenRes2D(dim)])
                self.norm_out = _QwenRMS2D(dim)
                self.conv_out = nn.Conv2d(dim, 3, 3, padding=1)
            def forward(self, x):
                x = self.mid_block(self.conv_in(x))
                for u in self.up_blocks:
                    x = u(x)
                return self.conv_out(F.silu(self.norm_out(x)))

        qwen_fsm = _QwenDec2D(64).to(device=dev, dtype=torch.bfloat16)
        x_q = torch.randn((1, 64, 32, 32), device=dev, dtype=torch.bfloat16) * 0.2
        ref_q_vae = qwen_fsm(x_q)

        class _FakeQwenVAE:
            def __init__(self, fsm):
                self.first_stage_model = fsm
            def clone(self):
                raise TypeError("patched_init() got an unexpected keyword argument 'no_init'")
            def decode(self, z):
                return self.first_stage_model(z)

        qwen_on, = node.patch_vae(_FakeQwenVAE(qwen_fsm), enabled=True)
        qwen_off, = node.patch_vae(_FakeQwenVAE(qwen_fsm), enabled=False)
        qwen_on2, = node.patch_vae(_FakeQwenVAE(qwen_fsm), enabled=True)
        got_q_on = qwen_on.decode(x_q)
        got_q_off = qwen_off.decode(x_q)
        got_q_on2 = qwen_on2.decode(x_q)
        self.assertGreater(F.cosine_similarity(ref_q_vae.float().flatten(), got_q_on.float().flatten(), dim=0).item(), 0.999)
        self.assertGreater(F.cosine_similarity(ref_q_vae.float().flatten(), got_q_on2.float().flatten(), dim=0).item(), 0.999)
        self.assertTrue(torch.allclose(ref_q_vae, got_q_off, atol=1e-4, rtol=1e-4))

        # 5. SeedVR2 Encoder3D via VideoAutoencoderKLWrapper + SeedVR2DVAE on CUDA (bf16 & fp16)
        from comfy.ldm.seedvr.vae import Encoder3D as SeedVR2Encoder3D, MemoryState, VideoAutoencoderKLWrapper

        class _MiniSeedVR2VAE(VideoAutoencoderKLWrapper):
            def __init__(self):
                nn.Module.__init__(self)
                self.encoder = SeedVR2Encoder3D(3, 4, (32, 64), layers_per_block=1, norm_num_groups=8, temporal_down_num=1)
                self.current_patcher = None
            def encode(self, x):
                return self.encoder(x, MemoryState.DISABLED, {}, head_frames=None)

        for dt in (torch.bfloat16, torch.float16):
            sv_fsm = _MiniSeedVR2VAE().to(device=dev, dtype=dt).eval()
            for p in sv_fsm.parameters():
                if p.dtype.is_floating_point:
                    torch.nn.init.normal_(p, std=0.05)
            for nm in sv_fsm.modules():
                if isinstance(nm, nn.GroupNorm):
                    torch.nn.init.ones_(nm.weight)
                    torch.nn.init.zeros_(nm.bias)
            x_sv = torch.randn((1, 3, 1, 64, 64), device=dev, dtype=dt) * 0.2
            with torch.no_grad():
                ref_sv = sv_fsm.encode(x_sv)
                sv_on, = node.patch_vae(_FakeQwenVAE(sv_fsm), enabled=True)
                sv_off, = node.patch_vae(_FakeQwenVAE(sv_fsm), enabled=False)
                # _FakeQwenVAE only wraps decode; test encode directly via scoped attribute
                sv_on_enc = sv_on.encode(x_sv) if hasattr(sv_on, "encode") else sv_on.first_stage_model.encode(x_sv)
            # Use encode-enabled wrapper
            class _FakeSeedVR2VAE:
                def __init__(self, fsm):
                    self.first_stage_model = fsm
                def clone(self):
                    return _FakeSeedVR2VAE(self.first_stage_model)
                def encode(self, x):
                    return self.first_stage_model.encode(x)
            sv_w_on, = node.patch_vae(_FakeSeedVR2VAE(sv_fsm), enabled=True)
            sv_w_off, = node.patch_vae(_FakeSeedVR2VAE(sv_fsm), enabled=False)
            with torch.no_grad():
                got_sv_on = sv_w_on.encode(x_sv)
                got_sv_off = sv_w_off.encode(x_sv)
            self.assertGreater(F.cosine_similarity(ref_sv.float().flatten(), got_sv_on.float().flatten(), dim=0).item(), 0.999)
            self.assertTrue(torch.allclose(ref_sv, got_sv_off, atol=1e-3, rtol=1e-3))


if __name__ == "__main__":
    unittest.main()
