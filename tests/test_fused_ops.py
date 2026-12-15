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

    def test_fused_lora_dora_epilogue_w8a8_and_w4a8(self):
        torch.manual_seed(7)
        dev = torch.device("cuda")
        K, N = 256, 128

        def _make_pair(use_w4: bool, with_bias: bool):
            if use_w4:
                ql = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=with_bias).to(dev)
                ql.qweight.random_(-(2**31), 2**31 - 1)
                ql.qzeros.fill_(0x77777777)
                ql.scales.copy_(torch.randn_like(ql.scales) * 0.02)
                if with_bias:
                    ql.bias.normal_(0, 0.01)
            else:
                ql = w8_mod.HipW8A8Linear(K, N, bias=with_bias).to(dev)
                ql.weight.random_(-127, 127)
                ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.02 + 0.001)
                if with_bias:
                    ql.bias.normal_(0, 0.01)
            return ql, patcher_mod.AutoRoundLinear(ql).to(dev)

        def _attach_ranks(ar, ranks, with_dora=False, with_lokr=False):
            ar.patches = [
                (torch.randn((N, r), device=dev, dtype=torch.bfloat16) * 0.03,
                 torch.randn((r, K), device=dev, dtype=torch.bfloat16) * 0.03,
                 float(r) * 2.0, 0.8)
                for r in ranks
            ]
            ar.dora_scales = [torch.rand((N,), device=dev, dtype=torch.float32) * 0.5 + 0.75] if with_dora else []
            if with_lokr:
                ar.lokr_patches = [(torch.randn((2, 2), device=dev, dtype=torch.bfloat16) * 0.02,
                                    torch.randn((N // 2, K // 2), device=dev, dtype=torch.bfloat16) * 0.02,
                                    None, None, 0.5)]
            else:
                ar.lokr_patches = []
            ar.merge_patches(device=dev)

        def _unfused_ref(ar, x_in, x_i8=None, x_sc=None, x_bf=None):
            prev_w8 = w8_mod._FUSED_LORA_EPILOGUE
            prev_w4 = w4_mod._FUSED_LORA_EPILOGUE
            w8_mod._FUSED_LORA_EPILOGUE = False
            w4_mod._FUSED_LORA_EPILOGUE = False
            try:
                if x_i8 is not None:
                    return ar.forward_prequant(x_i8, x_sc, x_bf, x_in.shape[:-1], torch.bfloat16)
                return ar(x_in)
            finally:
                w8_mod._FUSED_LORA_EPILOGUE = prev_w8
                w4_mod._FUSED_LORA_EPILOGUE = prev_w4

        for use_w4 in (False, True):
            M = 1024
            x = torch.randn((1, M, K), device=dev, dtype=torch.bfloat16) * 0.2
            x_2d = x.reshape(M, K)
            x_i8, x_sc = w8_mod.quantize_row_int8(x_2d)

            # Single R=16, non-multiple-of-16 R=24, stacked R=32, R=96, DoRA+bias, DoRA-only+bias
            configs = [
                ([16], False, False),
                ([24], False, True),
                ([16, 16], False, False),
                ([32, 64], True, True),
                ([], True, True),
            ]
            for ranks, with_dora, with_bias in configs:
                ql, ar = _make_pair(use_w4, with_bias)
                _attach_ranks(ar, ranks, with_dora=with_dora)
                ref_fwd = _unfused_ref(ar, x)
                got_fwd = ar(x)
                self.assertGreater(F.cosine_similarity(ref_fwd.float().flatten(), got_fwd.float().flatten(), dim=0).item(), 0.9999)
                self.assertTrue(torch.allclose(ref_fwd, got_fwd, atol=3e-2, rtol=1e-2))

                ref_pq = _unfused_ref(ar, x, x_i8, x_sc, x_2d)
                got_pq = ar.forward_prequant(x_i8, x_sc, x_2d, (1, M), torch.bfloat16)
                self.assertGreater(F.cosine_similarity(ref_pq.float().flatten(), got_pq.float().flatten(), dim=0).item(), 0.9999)
                self.assertTrue(torch.allclose(ref_pq, got_pq, atol=3e-2, rtol=1e-2))

            # Fallback checks: LoRA + LoKr, R > max_rank (144), and M < 1024 for W4A8
            ql, ar = _make_pair(use_w4, True)
            _attach_ranks(ar, [16], with_dora=True, with_lokr=True)
            ref_lokr = _unfused_ref(ar, x)
            got_lokr = ar(x)
            self.assertTrue(torch.allclose(ref_lokr, got_lokr, atol=1e-4, rtol=1e-4))

            ql_big, ar_big = _make_pair(use_w4, False)
            _attach_ranks(ar_big, [144], with_dora=False)
            self.assertFalse(ql_big.can_fuse_epilogue(M, 144, True))
            ref_big = _unfused_ref(ar_big, x)
            got_big = ar_big(x)
            self.assertTrue(torch.allclose(ref_big, got_big, atol=1e-4, rtol=1e-4))

            if use_w4:
                x_sm = torch.randn((1, 256, K), device=dev, dtype=torch.bfloat16) * 0.2
                _attach_ranks(ar_big, [16], with_dora=True)
                self.assertFalse(ql_big.can_fuse_epilogue(256, 16, True))
                ref_sm = _unfused_ref(ar_big, x_sm)
                got_sm = ar_big(x_sm)
                self.assertTrue(torch.allclose(ref_sm, got_sm, atol=1e-4, rtol=1e-4))

    def test_int8_lora_down_and_prequant_without_bf16(self):
        torch.manual_seed(11)
        dev = torch.device("cuda")

        # 1. Standalone int8_lora_down parity across shapes & M_pad > M
        for M, K, R in [(16, 256, 8), (64, 256, 16), (257, 3072, 24), (1024, 3072, 32), (1024, 3072, 64), (1024, 3072, 96)]:
            x_bf = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.25
            m_pad = ((M + 31) // 32) * 32 + 32
            x_i8, x_sc = w8_mod.quantize_row_int8(x_bf, M_pad=m_pad)
            down_t = torch.randn((K, R), device=dev, dtype=torch.bfloat16) * 0.03

            got = w8_mod.int8_lora_down(x_i8, x_sc, down_t)
            ref_i8 = ((x_i8[:M].float() * x_sc[:, None]) @ down_t.float()).to(torch.bfloat16)
            ref_bf = x_bf @ down_t
            self.assertEqual(got.shape, (M, R))
            self.assertEqual(got.dtype, torch.bfloat16)
            self.assertGreater(F.cosine_similarity(ref_i8.float().flatten(), got.float().flatten(), dim=0).item(), 0.99995)
            self.assertTrue(torch.allclose(ref_i8, got, atol=6e-2, rtol=2e-2))
            self.assertGreater(F.cosine_similarity(ref_bf.float().flatten(), got.float().flatten(), dim=0).item(), 0.999)

        # 2. forward_prequant(..., x_bf16=None) on W8A8 & W4A8 (epilogue + unfused fallback) + needs_prequant_bf16
        K, N, M = 256, 128, 1024
        x = torch.randn((1, M, K), device=dev, dtype=torch.bfloat16) * 0.2
        x_2d = x.reshape(M, K)
        x_i8, x_sc = w8_mod.quantize_row_int8(x_2d, M_pad=M + 32)

        for use_w4 in (False, True):
            if use_w4:
                ql = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
                ql.qweight.random_(-(2**31), 2**31 - 1)
                ql.qzeros.fill_(0x77777777)
                ql.scales.copy_(torch.randn_like(ql.scales) * 0.02)
            else:
                ql = w8_mod.HipW8A8Linear(K, N, bias=True).to(dev)
                ql.weight.random_(-127, 127)
                ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.02 + 0.001)
            ql.bias.normal_(0, 0.01)
            ar = patcher_mod.AutoRoundLinear(ql).to(dev)
            ar.patches = [
                (torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.03,
                 torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.03, 32.0, 0.8),
                (torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.03,
                 torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.03, 32.0, 0.8),
            ]
            ar.dora_scales = [torch.rand((N,), device=dev, dtype=torch.float32) * 0.5 + 0.75]
            ar.merge_patches(device=dev)

            self.assertFalse(ar.needs_prequant_bf16(1024, True))
            self.assertTrue(ar.needs_prequant_bf16(256, True))

            ref_bf = ar.forward_prequant(x_i8, x_sc, x_2d, (1, M), torch.bfloat16)
            got_nobf = ar.forward_prequant(x_i8, x_sc, None, (1, M), torch.bfloat16)
            self.assertGreater(F.cosine_similarity(ref_bf.float().flatten(), got_nobf.float().flatten(), dim=0).item(), 0.9999)
            self.assertTrue(torch.allclose(ref_bf, got_nobf, atol=3e-2, rtol=1e-2))

            prev_w8, prev_w4 = w8_mod._FUSED_LORA_EPILOGUE, w4_mod._FUSED_LORA_EPILOGUE
            w8_mod._FUSED_LORA_EPILOGUE = False
            w4_mod._FUSED_LORA_EPILOGUE = False
            try:
                got_fallback = ar.forward_prequant(x_i8, x_sc, None, (1, M), torch.bfloat16)
            finally:
                w8_mod._FUSED_LORA_EPILOGUE = prev_w8
                w4_mod._FUSED_LORA_EPILOGUE = prev_w4
            self.assertGreater(F.cosine_similarity(ref_bf.float().flatten(), got_fallback.float().flatten(), dim=0).item(), 0.9999)

            # High rank R=96, LoKr, and _INT8_LORA_DOWN=False all require bf16
            ar.patches = [(torch.randn((N, 96), device=dev, dtype=torch.bfloat16) * 0.02,
                           torch.randn((96, K), device=dev, dtype=torch.bfloat16) * 0.02, 96.0, 1.0)]
            ar.merge_patches(device=dev)
            self.assertTrue(ar.needs_prequant_bf16(1024, True))

            ar.patches = [(torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.02,
                           torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.02, 16.0, 1.0)]
            ar.lokr_patches = [(torch.randn((2, 2), device=dev, dtype=torch.bfloat16) * 0.02,
                                torch.randn((N // 2, K // 2), device=dev, dtype=torch.bfloat16) * 0.02, None, None, 0.5)]
            ar.merge_patches(device=dev)
            self.assertTrue(ar.needs_prequant_bf16(1024, True))

            ar.lokr_patches = []
            ar.merge_patches(device=dev)
            prev_flag = w8_mod._INT8_LORA_DOWN
            w8_mod._INT8_LORA_DOWN = False
            try:
                self.assertTrue(ar.needs_prequant_bf16(1024, True))
            finally:
                w8_mod._INT8_LORA_DOWN = prev_flag

        # 3. Horizontal QKV fusion with LoRA and x_bf=None
        amod = nn.Module()
        amod.n_heads = 2
        amod.head_dim = 64
        for name in ("q_proj", "k_proj", "v_proj"):
            ql = w8_mod.HipW8A8Linear(K, N, bias=False).to(dev)
            ql.weight.random_(-127, 127)
            ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.02 + 0.001)
            ar = patcher_mod.AutoRoundLinear(ql).to(dev)
            ar.patches = [(torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.03,
                           torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.03, 16.0, 0.9)]
            ar.merge_patches(device=dev)
            setattr(amod, name, ar)

        out_bf = fused_ops._self_attn_fused_qkv_prequant(amod, x_i8, x_sc, x_2d, (1, M), torch.bfloat16)
        out_nobf = fused_ops._self_attn_fused_qkv_prequant(amod, x_i8, x_sc, None, (1, M), torch.bfloat16)
        self.assertIsNotNone(out_bf)
        self.assertIsNotNone(out_nobf)
        self.assertGreater(F.cosine_similarity(out_bf.float().flatten(), out_nobf.float().flatten(), dim=0).item(), 0.9999)
        self.assertTrue(torch.allclose(out_bf, out_nobf, atol=3e-2, rtol=1e-2))

    def test_fused_gated_residual_epilogue_w8a8_and_w4a8(self):
        torch.manual_seed(17)
        dev = torch.device("cuda")
        K, N = 256, 128

        def _make_ar(use_w4: bool, with_bias: bool, with_lora: bool, with_dora: bool):
            if use_w4:
                ql = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=with_bias).to(dev)
                ql.qweight.random_(-(2**31), 2**31 - 1)
                ql.qzeros.fill_(0x77777777)
                ql.scales.copy_(torch.randn_like(ql.scales) * 0.02)
            else:
                ql = w8_mod.HipW8A8Linear(K, N, bias=with_bias).to(dev)
                ql.weight.random_(-127, 127)
                ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.02 + 0.001)
            if with_bias:
                ql.bias.normal_(0, 0.01)
            ar = patcher_mod.AutoRoundLinear(ql).to(dev)
            if with_lora:
                ar.patches = [
                    (torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.03,
                     torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.03, 32.0, 0.8),
                ]
            if with_dora:
                ar.dora_scales = [torch.rand((N,), device=dev, dtype=torch.float32) * 0.5 + 0.75]
            ar.merge_patches(device=dev)
            return ar

        for use_w4 in (False, True):
            for with_lora, with_dora, with_bias in [
                (False, False, False),
                (True, False, True),
                (True, True, True),
            ]:
                ar = _make_ar(use_w4, with_bias, with_lora, with_dora)

                # B=1 (1, 1024, K), gate (1, 1, N) and (1, 1024, N)
                x1 = torch.randn((1, 1024, K), device=dev, dtype=torch.bfloat16) * 0.2
                x1_i8, x1_sc = w8_mod.quantize_row_int8(x1.reshape(1024, K))
                res1 = torch.randn((1, 1024, N), device=dev, dtype=torch.bfloat16) * 0.3
                base1 = ar.forward_prequant(x1_i8, x1_sc, None, (1, 1024), torch.bfloat16)

                for g_shape in ((1, 1, N), (1, 1024, N)):
                    gate = torch.randn(g_shape, device=dev, dtype=torch.bfloat16) * 0.5
                    ref = res1 + base1 * gate
                    res_oop = res1.clone()
                    got_oop = ar.forward_prequant(
                        x1_i8, x1_sc, None, (1, 1024), torch.bfloat16,
                        residual=res_oop, residual_scale=gate, residual_inplace=False,
                    )
                    self.assertTrue(torch.allclose(res_oop, res1, atol=0, rtol=0))
                    self.assertTrue(torch.allclose(ref, got_oop, atol=3e-2, rtol=1e-2))

                    res_ip = res1.clone()
                    got_ip = ar.forward_prequant(
                        x1_i8, x1_sc, None, (1, 1024), torch.bfloat16,
                        residual=res_ip, residual_scale=gate, residual_inplace=True,
                    )
                    self.assertEqual(got_ip.data_ptr(), res_ip.data_ptr())
                    self.assertTrue(torch.allclose(ref, got_ip, atol=3e-2, rtol=1e-2))

                # B=2 (2, 512, K), gates (2, 1, N), (2, 512, N), (1, 1, N), scalar, and non-prefix (1, 512, N)
                x2 = torch.randn((2, 512, K), device=dev, dtype=torch.bfloat16) * 0.2
                x2_i8, x2_sc = w8_mod.quantize_row_int8(x2.reshape(1024, K))
                res2 = torch.randn((2, 512, N), device=dev, dtype=torch.bfloat16) * 0.3
                base2 = ar.forward_prequant(x2_i8, x2_sc, None, (2, 512), torch.bfloat16)

                for gate in (
                    torch.randn((2, 1, N), device=dev, dtype=torch.bfloat16) * 0.5,
                    torch.randn((2, 512, N), device=dev, dtype=torch.bfloat16) * 0.5,
                    torch.randn((1, 1, N), device=dev, dtype=torch.bfloat16) * 0.5,
                    0.5,
                    torch.randn((1, 512, N), device=dev, dtype=torch.bfloat16) * 0.5,  # non-prefix fallback
                ):
                    ref2 = res2 + base2 * gate
                    res2_ip = res2.clone()
                    got2_ip = ar.forward_prequant(
                        x2_i8, x2_sc, None, (2, 512), torch.bfloat16,
                        residual=res2_ip, residual_scale=gate, residual_inplace=True,
                    )
                    self.assertEqual(got2_ip.data_ptr(), res2_ip.data_ptr())
                    self.assertGreater(F.cosine_similarity(ref2.float().flatten(), got2_ip.float().flatten(), dim=0).item(), 0.9999)
                    self.assertTrue(torch.allclose(ref2, got2_ip, atol=3e-2, rtol=1e-2))

                # Anima 5D FP32 residual path (B=2, T=2, H=16, W=16)
                res5 = torch.randn((2, 2, 16, 16, N), device=dev, dtype=torch.float32) * 0.3
                gate5 = torch.randn((2, 2, 1, 1, N), device=dev, dtype=torch.float32) * 0.5
                ref5 = res5 + base2.reshape(2, 2, 16, 16, N).float() * gate5
                res5_ip = res5.clone()
                got5 = ar.forward_prequant(
                    x2_i8, x2_sc, None, (2, 2, 16, 16), torch.float32,
                    residual=res5_ip, residual_scale=gate5, residual_inplace=True,
                )
                self.assertEqual(got5.dtype, torch.float32)
                self.assertEqual(got5.data_ptr(), res5_ip.data_ptr())
                self.assertGreater(F.cosine_similarity(ref5.flatten(), got5.flatten(), dim=0).item(), 0.9999)

            # Fallback checks: LoKr, M < 1024 on W4A8, and linear_input_act(..., "situ", _residual_inplace=True)
            ar_fb = _make_ar(use_w4, True, True, True)
            x_2k = torch.randn((1, 1024, 2 * K), device=dev, dtype=torch.bfloat16) * 0.2
            res_s = torch.randn((1, 1024, N), device=dev, dtype=torch.bfloat16) * 0.3
            gate_s = torch.randn((1, 1, N), device=dev, dtype=torch.bfloat16) * 0.5
            ref_s = res_s + comfy.ops.linear_input_act(ar_fb, x_2k, "situ") * gate_s
            res_s_ip = res_s.clone()
            got_s = comfy.ops.linear_input_act(
                ar_fb, x_2k, "situ", residual=res_s_ip, residual_scale=gate_s, _residual_inplace=True
            )
            self.assertEqual(got_s.data_ptr(), res_s_ip.data_ptr())
            self.assertGreater(F.cosine_similarity(ref_s.float().flatten(), got_s.float().flatten(), dim=0).item(), 0.9999)

            ar_fb.lokr_patches = [(torch.randn((2, 2), device=dev, dtype=torch.bfloat16) * 0.02,
                                   torch.randn((N // 2, K // 2), device=dev, dtype=torch.bfloat16) * 0.02, None, None, 0.5)]
            ar_fb.merge_patches(device=dev)
            x_sm = torch.randn((1, 256, K), device=dev, dtype=torch.bfloat16) * 0.2
            res_sm = torch.randn((1, 256, N), device=dev, dtype=torch.bfloat16) * 0.3
            gate_sm = torch.randn((1, 1, N), device=dev, dtype=torch.bfloat16) * 0.5
            ref_sm = torch.addcmul(res_sm, ar_fb(x_sm), gate_sm)
            got_sm = ar_fb(x_sm, residual=res_sm.clone(), residual_scale=gate_sm, residual_inplace=True)
            self.assertTrue(torch.allclose(ref_sm, got_sm, atol=1e-4, rtol=1e-4))

    def test_moss_fused_attention_horizontal_qkv_and_nag_parity(self):
        torch.manual_seed(23)
        dev = torch.device("cuda")
        from comfy.ldm.moss_image.model import MOSSImage
        apply_moss_nag = importlib.import_module(f"{_PKG_NAME}.nag.moss").apply_moss_nag

        def _make_ar(K, N, use_w4=False, with_lora=True):
            if use_w4:
                ql = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=False).to(dev)
                ql.qweight.random_(-(2**31), 2**31 - 1)
                ql.qzeros.fill_(0x77777777)
                ql.scales.copy_(torch.randn_like(ql.scales) * 0.02)
            else:
                ql = w8_mod.HipW8A8Linear(K, N, bias=False).to(dev)
                ql.weight.random_(-127, 127)
                ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.01 + 0.002)
            ar = patcher_mod.AutoRoundLinear(ql).to(dev)
            if with_lora:
                _attach_test_lora_dora(ar, dev, with_dora=False)
            return ar

        # 1. MOSS Block parity: fused_qkv=True & fused_qkv=False (horizontal QKV), W8A8 & W4A8, B=1 & B=2, ref_kv fallback
        for fused_qkv in (True, False):
            for use_w4 in (False, True):
                dm = MOSSImage(
                    dim=256, ffn_dim=512, num_heads=4, num_layers=2, text_dim=128,
                    latent_channels=16, fused_qkv=fused_qkv, dtype=torch.bfloat16, device=dev,
                    operations=comfy.ops.disable_weight_init,
                ).to(device=dev, dtype=torch.bfloat16)
                for p in dm.parameters():
                    torch.nn.init.ones_(p)
                for blk in dm.layers:
                    if fused_qkv:
                        blk.proj["qkv"] = _make_ar(256, 768, use_w4=use_w4)
                    else:
                        for k in ("q", "k", "v"):
                            blk.proj[k] = _make_ar(256, 256, use_w4=use_w4)
                    blk.proj["o"] = _make_ar(256, 256, use_w4=use_w4)
                    blk.proj["ffn_up_gate"] = _make_ar(256, 1024, use_w4=use_w4)
                    blk.proj["ffn_down"] = _make_ar(512, 256, use_w4=use_w4)

                for B in (1, 2):
                    H, W, txt_len = 8, 8, 8
                    # M = B * (64 + 8) = 72 or 144; also test M=1024 for W4A8 prequant path
                    if use_w4 and B == 1:
                        H, W, txt_len = 32, 32, 8
                    x_seq = torch.randn((B, H * W + txt_len, 256), device=dev, dtype=torch.bfloat16) * 0.2
                    mod = [torch.randn((B, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(6)]
                    pe = dm.rope(H, W, txt_len, dev)

                    prev_flag = fused_ops._AUTOROUND_FUSED_OPS
                    fused_ops._AUTOROUND_FUSED_OPS = False
                    try:
                        ref = dm.layers[0](x_seq.clone(), mod, pe)
                    finally:
                        fused_ops._AUTOROUND_FUSED_OPS = prev_flag

                    fused_ops._patch_moss_blocks(dm)
                    got = dm.layers[0](x_seq.clone(), mod, pe)
                    self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.998)
                    if not fused_qkv and (not use_w4 or x_seq.shape[0] * x_seq.shape[1] >= 1024):
                        self.assertIsNotNone(getattr(dm.layers[0], "_autoround_fused_qkv", None))

                    # ref_kv fallback check
                    if B == 1 and not use_w4:
                        ref_kv = torch.randn((B, 2, 4, 256), device=dev, dtype=torch.bfloat16) * 0.1
                        ref_rk = dm.layers[0](x_seq.clone(), mod, pe, ref_kv=ref_kv)
                        self.assertEqual(ref_rk.shape, x_seq.shape)

                if not fused_qkv:
                    fused_ops.clear_fused_caches(dm)
                    self.assertIsNone(getattr(dm.layers[0], "_autoround_fused_qkv", None))

        # 2. AutoRoundNAG on MOSS (global + regional spatial_mask, B=1 & B=2) BHSD vs eager 3D parity
        class _DummyMS:
            def percent_to_sigma(self, p):
                return 1.0 - p

        class _DummyMP:
            def __init__(self, dm):
                self.model = types.SimpleNamespace(diffusion_model=dm)
                self.object_patches = {}
                self.wrappers = []

            def get_model_object(self, name):
                return _DummyMS()

            def add_object_patch(self, key, fn):
                self.object_patches[key] = fn

            def add_wrapper_with_key(self, mp_type, key, fn):
                self.wrappers.append((mp_type, fn))

            def add_callback_with_key(self, *args, **kwargs):
                pass

        for with_spatial_mask in (False, True):
            for B in (1, 2):
                dm = MOSSImage(
                    dim=256, ffn_dim=512, num_heads=4, num_layers=2, text_dim=128,
                    latent_channels=16, fused_qkv=False, dtype=torch.bfloat16, device=dev,
                    operations=comfy.ops.disable_weight_init,
                ).to(device=dev, dtype=torch.bfloat16)
                for p in dm.parameters():
                    torch.nn.init.ones_(p)
                for blk in dm.layers:
                    for k in ("q", "k", "v", "o"):
                        blk.proj[k] = _make_ar(256, 256, use_w4=False, with_lora=True)
                    blk.proj["ffn_up_gate"] = _make_ar(256, 1024, use_w4=False, with_lora=True)
                    blk.proj["ffn_down"] = _make_ar(512, 256, use_w4=False, with_lora=True)
                fused_ops._patch_moss_blocks(dm)

                H, W, txt_len, neg_len = 8, 8, 8, 6
                img_len = H * W
                x_seq = torch.randn((B, img_len + txt_len, 256), device=dev, dtype=torch.bfloat16) * 0.2
                mod = [torch.randn((B, 1, 256), device=dev, dtype=torch.bfloat16) * 0.1 for _ in range(6)]
                pe = dm.rope(H, W, txt_len, dev)

                cond_dict = {}
                if with_spatial_mask:
                    m_spatial = torch.zeros((1, 1, H, W), device=dev, dtype=torch.float32)
                    m_spatial[:, :, :4, :4] = 1.0
                    cond_dict["mask"] = m_spatial
                    cond_dict["mask_strength"] = 1.0
                nag_neg = [(torch.randn((1, neg_len, 128), device=dev, dtype=torch.bfloat16) * 0.2, cond_dict)]

                mp = _DummyMP(dm)
                self.assertTrue(apply_moss_nag(mp, nag_neg, nag_scale=3.0, nag_tau=2.5, nag_alpha=0.5, start_percent=0.0, end_percent=1.0))

                for _, wfn in mp.wrappers:
                    if hasattr(wfn, "__name__") and "apply_model" in wfn.__name__:
                        wfn(lambda *a, **kw: None, torch.zeros((B, 16, H, W), device=dev), torch.tensor([0.5], device=dev), transformer_options={})

                def _run_dm_nag(x_in):
                    for _, wfn in mp.wrappers:
                        if hasattr(wfn, "__name__") and "diffusion_model" in wfn.__name__:
                            return wfn(
                                lambda *a, **kw: mp.object_patches["diffusion_model.layers.0.forward"](x_in, mod, pe),
                                torch.zeros((B, 16, H, W), device=dev, dtype=torch.bfloat16),
                                torch.tensor([0.5], device=dev),
                                context=torch.zeros((B, txt_len, 128), device=dev, dtype=torch.bfloat16),
                            )

                got_bhsd = _run_dm_nag(x_seq.clone())

                # Force eager 3D fallback in nag/moss.py via k_norm.eps != q_norm.eps (1e-6 + 1e-12)
                orig_k_eps = dm.layers[0].k_norm.eps
                dm.layers[0].k_norm.eps = orig_k_eps + 1e-12
                try:
                    ref_3d = _run_dm_nag(x_seq.clone())
                finally:
                    dm.layers[0].k_norm.eps = orig_k_eps

                self.assertGreater(F.cosine_similarity(ref_3d.float().flatten(), got_bhsd.float().flatten(), dim=0).item(), 0.999)

    def test_seedvr2_dit_block_fusions_and_convrot_guardrail(self):
        torch.manual_seed(29)
        dev = torch.device("cuda")

        # 1. Kernel parity: gelu_quant_int8(approximate="tanh"), swiglu_bf16, swiglu_quant_int8,
        #    seedvr2_res_rms_adaln, rms_norm_rope_interleaved_partial
        x_g = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) * 0.5
        qi_t, qs_t, qb_t = fused_ops.gelu_quant_int8(x_g, return_bf16=True, approximate="tanh")
        ref_gt = F.gelu(x_g.float(), approximate="tanh").to(torch.bfloat16)
        self.assertGreater(F.cosine_similarity(ref_gt.float().flatten(), qb_t.float().flatten(), dim=0).item(), 0.99999)
        self.assertGreater(F.cosine_similarity(ref_gt.float().flatten(), _ref_dequant(qi_t, qs_t, 128).float().flatten(), dim=0).item(), 0.999)

        gate_s = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) * 0.5
        up_s = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) * 0.5
        ref_sw = (F.silu(gate_s.float()) * up_s.float()).to(torch.bfloat16)
        got_sw = fused_ops.swiglu_bf16(gate_s, up_s, inplace=False)
        self.assertTrue(torch.allclose(ref_sw, got_sw, atol=2e-2, rtol=1e-2))
        sq_i, sq_s, sq_b = fused_ops.swiglu_quant_int8(gate_s, up_s, return_bf16=True, M_pad=160)
        self.assertTrue(torch.allclose(ref_sw, sq_b, atol=2e-2, rtol=1e-2))
        self.assertGreater(F.cosine_similarity(ref_sw.float().flatten(), _ref_dequant(sq_i, sq_s, 128).float().flatten(), dim=0).item(), 0.999)

        x_r = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) * 0.3
        y_r = torch.randn((128, 512), device=dev, dtype=torch.bfloat16) * 0.3
        g_r = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.5
        sc_r = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
        sh_r = torch.randn((512,), device=dev, dtype=torch.bfloat16) * 0.1
        ref_xn = torch.addcmul(x_r, y_r, g_r)
        ref_rm = (F.rms_norm(ref_xn.float(), (512,), eps=1e-6) * sc_r.float() + sh_r.float()).to(torch.bfloat16)
        x_in_ip = x_r.clone()
        got_xn, got_rm = fused_ops.seedvr2_res_rms_adaln(x_in_ip, y_r, g_r, sc_r, sh_r, eps=1e-6, inplace_x=True)
        self.assertEqual(got_xn.data_ptr(), x_in_ip.data_ptr())
        self.assertTrue(torch.allclose(ref_xn, got_xn, atol=2e-2, rtol=1e-2))
        self.assertTrue(torch.allclose(ref_rm, got_rm, atol=3e-2, rtol=1e-2))

        from comfy.ldm.seedvr import model as sv_model
        L, H, D = 64, 4, 128
        q_i = torch.randn((L, H, D), device=dev, dtype=torch.bfloat16) * 0.3
        k_i = torch.randn((L, H, D), device=dev, dtype=torch.bfloat16) * 0.3
        qw_i = torch.rand((D,), device=dev, dtype=torch.bfloat16) + 0.5
        kw_i = torch.rand((D,), device=dev, dtype=torch.bfloat16) + 0.5
        for rot_pairs in (30, 63, 0):  # 7B partial (60), 3B partial (126), txt (None)
            freqs = None
            if rot_pairs > 0:
                ang = torch.randn((L, rot_pairs), device=dev, dtype=torch.float32)
                freqs = torch.stack([torch.cos(ang), -torch.sin(ang), torch.sin(ang), torch.cos(ang)], dim=-1).reshape(L, rot_pairs, 2, 2)
            ref_qn = F.rms_norm(q_i.float(), (D,), weight=qw_i.float(), eps=1e-6).to(torch.bfloat16)
            ref_kn = F.rms_norm(k_i.float(), (D,), weight=kw_i.float(), eps=1e-6).to(torch.bfloat16)
            if freqs is not None:
                ref_qn = sv_model._apply_rope1_partial(ref_qn, freqs)
                ref_kn = sv_model._apply_rope1_partial(ref_kn, freqs)
            got_qn, got_kn = fused_ops.rms_norm_rope_interleaved_partial(q_i.clone(), k_i.clone(), freqs, qw_i, kw_i, eps=1e-6, inplace=True)
            self.assertGreater(F.cosine_similarity(ref_qn.float().flatten(), got_qn.float().flatten(), dim=0).item(), 0.9999)
            self.assertGreater(F.cosine_similarity(ref_kn.float().flatten(), got_kn.float().flatten(), dim=0).item(), 0.9999)

        # 2. Full NaMMSRTransformerBlock parity (7B normal/rope3d & 3B swiglu/mmrope3d, stock & AutoRoundLinear)
        self.assertTrue(fused_ops.install_seedvr2_dit_hooks())

        def _convert_block_to_ar(blk):
            for name, mod in list(blk.named_modules()):
                if isinstance(mod, torch.nn.Linear):
                    w_f = mod.weight.detach().float()
                    sc = w_f.abs().amax(dim=1).clamp(min=1e-8) / 127.0
                    qi = torch.clamp(torch.round(w_f / sc[:, None]), -127, 127).to(torch.int8)
                    ql = w8_mod.HipW8A8Linear(mod.in_features, mod.out_features, bias=(mod.bias is not None)).to(dev)
                    ql.weight.copy_(qi)
                    ql.weight_scale.copy_(sc)
                    if mod.bias is not None:
                        ql.bias.copy_(mod.bias.detach().to(torch.bfloat16))
                    ar = patcher_mod.AutoRoundLinear(ql).to(dev)
                    _attach_test_lora_dora(ar, dev, with_dora=False)
                    parent_n, attr_n = name.rsplit(".", 1)
                    setattr(blk.get_submodule(parent_n), attr_n, ar)

        for cfg_name, mlp_type, rope_type, ver7b, shared_w, is_last, use_ar in [
            ("7B-stock", "normal", "rope3d", True, False, False, False),
            ("7B-AR", "normal", "rope3d", True, False, False, True),
            ("3B-stock", "swiglu", "mmrope3d", False, True, False, False),
            ("3B-last-AR", "swiglu", "mmrope3d", False, True, True, True),
        ]:
            blk = sv_model.NaMMSRTransformerBlock(
                vid_dim=256, txt_dim=256, emb_dim=1536, heads=4, head_dim=64,
                expand_ratio=2, norm=comfy.ops.disable_weight_init.RMSNorm, norm_eps=1e-6,
                ada=sv_model.AdaSingle, qk_bias=False, qk_norm=comfy.ops.disable_weight_init.RMSNorm,
                mlp_type=mlp_type, shared_weights=shared_w, rope_type=rope_type, rope_dim=64,
                is_last_layer=is_last, window=(1, 2, 2), window_method="720pwin_by_size_bysize",
                version=ver7b, device=dev, dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init,
            ).to(device=dev, dtype=torch.bfloat16)
            for p in blk.parameters():
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
            if use_ar:
                _convert_block_to_ar(blk)

            for B in (1, 2):
                vid_shape = torch.tensor([[1, 4, 4]] * B, device=dev, dtype=torch.long)
                txt_shape = torch.tensor([[6]] * B, device=dev, dtype=torch.long)
                vid_in = torch.randn((B * 16, 256), device=dev, dtype=torch.bfloat16) * 0.2
                txt_in = torch.randn((B * 6, 256), device=dev, dtype=torch.bfloat16) * 0.2
                emb = torch.randn((B, 1536), device=dev, dtype=torch.bfloat16) * 0.1

                prev_flag = fused_ops._AUTOROUND_FUSED_OPS
                fused_ops._AUTOROUND_FUSED_OPS = False
                try:
                    rv, rt, _, _ = blk(vid_in.clone(), txt_in.clone(), vid_shape, txt_shape, emb, sv_model.Cache(disable=True))
                finally:
                    fused_ops._AUTOROUND_FUSED_OPS = prev_flag

                gv, gt, _, _ = blk(vid_in.clone(), txt_in.clone(), vid_shape, txt_shape, emb, sv_model.Cache(disable=True))
                self.assertGreater(
                    F.cosine_similarity(rv.float().flatten(), gv.float().flatten(), dim=0).item(),
                    0.998,
                    f"vid mismatch on {cfg_name} B={B}",
                )
                self.assertGreater(
                    F.cosine_similarity(rt.float().flatten(), gt.float().flatten(), dim=0).item(),
                    0.998,
                    f"txt mismatch on {cfg_name} B={B}",
                )

        # 3. loader.py convrot guardrail
        import json, tempfile
        from safetensors.torch import save_file
        loader_mod = importlib.import_module(f"{_PKG_NAME}.loader")
        tmp_f = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
        tmp_f.close()
        try:
            cq_bytes = torch.tensor(list(json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}).encode("utf-8")), dtype=torch.uint8)
            save_file({"blocks.0.attn.proj_qkv.vid.comfy_quant": cq_bytes}, tmp_f.name)
            with self.assertRaises(NotImplementedError):
                loader_mod.load_autoround_base_model(tmp_f.name, "seedvr2_test_convrot.safetensors")
        finally:
            if os.path.exists(tmp_f.name):
                os.remove(tmp_f.name)

    def test_w4_to_w8_nk_fast_path_and_outlier_fallback(self):
        torch.manual_seed(11)
        dev = torch.device("cuda")
        M, K, N = 2048, 256, 128
        x = torch.randn((1, M, K), device=dev, dtype=torch.bfloat16) * 0.4

        for sym_zp in (True, False):
            for gs in (64, 128):
                w4 = w4_mod.TritonW4A16Linear(K, N, group_size=gs, bias=True).to(dev)
                w4.qweight.random_(-(2**31), 2**31 - 1)
                if sym_zp:
                    w4.qzeros.fill_(0x77777777)
                else:
                    w4.qzeros.random_(-(2**31), 2**31 - 1)
                # Mix positive and negative scales to verify sign preservation
                sc = (torch.rand_like(w4.scales) * 0.02 + 0.005)
                sc[0, : N // 4] *= -1.0
                w4.scales.copy_(sc)
                w4.bias.normal_(0, 0.01)

                ref = F.linear(x, w4.dequantize_weight(), w4.bias)
                self.assertTrue(w4._is_w4_to_w8_safe(w4.scales))
                got = w4(x)
                self.assertGreater(
                    F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(),
                    0.999,
                    f"W4->W8 mismatch for sym_zp={sym_zp}, gs={gs}",
                )

                # Compare against _ENABLE_W4_TO_W8=False fallback
                prev_flag = w4_mod._ENABLE_W4_TO_W8
                w4_mod._ENABLE_W4_TO_W8 = False
                try:
                    ref_fb = w4(x)
                finally:
                    w4_mod._ENABLE_W4_TO_W8 = prev_flag
                self.assertGreater(
                    F.cosine_similarity(ref_fb.float().flatten(), got.float().flatten(), dim=0).item(),
                    0.999,
                )

        # LoRA + DoRA + in-place gated residual epilogue through W4->W8
        w4_ep = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4_ep.qweight.random_(-(2**31), 2**31 - 1)
        w4_ep.qzeros.fill_(0x77777777)
        w4_ep.scales.copy_(torch.rand_like(w4_ep.scales) * 0.02 + 0.005)
        w4_ep.bias.normal_(0, 0.01)
        ar = patcher_mod.AutoRoundLinear(w4_ep).to(dev)
        ar.patches = [
            (torch.randn((N, 16), device=dev, dtype=torch.bfloat16) * 0.03,
             torch.randn((16, K), device=dev, dtype=torch.bfloat16) * 0.03,
             16.0, 0.8)
        ]
        ar.dora_scales = [torch.rand((N,), device=dev, dtype=torch.float32) * 0.4 + 0.8]
        ar.merge_patches(device=dev)

        res = torch.randn((1, M, N), device=dev, dtype=torch.bfloat16) * 0.5
        gate = torch.randn((1, 1, N), device=dev, dtype=torch.bfloat16) * 0.5
        prev_flag = w4_mod._ENABLE_W4_TO_W8
        w4_mod._ENABLE_W4_TO_W8 = False
        try:
            ref_ep = torch.addcmul(res, ar(x), gate)
        finally:
            w4_mod._ENABLE_W4_TO_W8 = prev_flag

        res_inplace = res.clone()
        res_ptr = res_inplace.data_ptr()
        x_i8, x_sc = w8_mod.quantize_row_int8(x.reshape(M, K))
        got_ep = ar.forward_prequant(
            x_i8, x_sc, x.reshape(M, K), (1, M), torch.bfloat16,
            residual=res_inplace, residual_scale=gate, residual_inplace=True,
        )
        self.assertEqual(got_ep.data_ptr(), res_ptr)
        self.assertGreater(
            F.cosine_similarity(ref_ep.float().flatten(), got_ep.float().flatten(), dim=0).item(),
            0.999,
        )

        # Outlier fallback: >=2% of columns with >16x scale spike disables W4->W8 automatically
        sc_out = w4_ep.scales.clone()
        sc_out[0, : max(4, N // 10)] *= 100.0
        w4_ep.scales.copy_(sc_out)
        w4_ep.invalidate_caches()
        self.assertIsNone(w4_ep._w4_to_w8_safe_cache)
        self.assertFalse(w4_ep._is_w4_to_w8_safe(w4_ep.scales))
        ref_out = F.linear(x, w4_ep.dequantize_weight(), w4_ep.bias)
        got_out = w4_ep(x)
        self.assertGreater(
            F.cosine_similarity(ref_out.float().flatten(), got_out.float().flatten(), dim=0).item(),
            0.9999,
        )

    def test_w4_scratch_reuse_hard_outlier_exclude_and_profiler(self):
        torch.manual_seed(13)
        dev = torch.device("cuda")

        # 1. Grow-only scratch buffer reuse & release
        w4_mod.clear_w8_scratch()
        self.assertEqual(len(w4_mod._W8_SCRATCH), 0)
        w_small, sc_small = w4_mod._get_w8_scratch(dev, 128, 256)
        self.assertEqual(tuple(w_small.shape), (128, 256))
        self.assertEqual(tuple(sc_small.shape), (128,))
        ptr_small = w4_mod._W8_SCRATCH[dev].data_ptr()
        sc_ptr_small = w4_mod._W8_SCALE_SCRATCH[dev].data_ptr()

        w_big, sc_big = w4_mod._get_w8_scratch(dev, 512, 1024)
        self.assertEqual(tuple(w_big.shape), (512, 1024))
        self.assertEqual(tuple(sc_big.shape), (512,))
        ptr_big = w4_mod._W8_SCRATCH[dev].data_ptr()
        sc_ptr_big = w4_mod._W8_SCALE_SCRATCH[dev].data_ptr()
        self.assertGreaterEqual(w4_mod._W8_SCRATCH[dev].numel(), 512 * 1024)

        # Shrinking must reuse the exact same backing buffers without reallocation
        w_shrunk, sc_shrunk = w4_mod._get_w8_scratch(dev, 256, 512)
        self.assertEqual(tuple(w_shrunk.shape), (256, 512))
        self.assertEqual(w4_mod._W8_SCRATCH[dev].data_ptr(), ptr_big)
        self.assertEqual(w4_mod._W8_SCALE_SCRATCH[dev].data_ptr(), sc_ptr_big)
        self.assertEqual(w_shrunk.data_ptr(), ptr_big)
        self.assertEqual(sc_shrunk.data_ptr(), sc_ptr_big)
        del w_small, sc_small, w_big, sc_big, w_shrunk, sc_shrunk

        w4_mod.clear_w8_scratch()
        self.assertEqual(len(w4_mod._W8_SCRATCH), 0)
        self.assertEqual(len(w4_mod._W8_SCALE_SCRATCH), 0)

        # 2. Sub-2% extreme outlier (1 / 128 = 0.78% < 2%, max_ratio > 64.0) triggers fallback
        K, N = 256, 128
        w4 = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4.qweight.random_(-(2**31), 2**31 - 1)
        w4.qzeros.fill_(0x77777777)
        w4.scales.copy_(torch.rand_like(w4.scales) * 0.02 + 0.005)
        w4.bias.normal_(0, 0.01)
        self.assertTrue(w4._is_w4_to_w8_safe(w4.scales))

        sc_one = w4.scales.clone()
        sc_one[0, 0] *= 100.0  # 1/128 = 0.78% < 2%, but ratio > 64.0
        w4.scales.copy_(sc_one)
        w4.invalidate_caches()
        self.assertEqual(len(w4_mod._W8_SCRATCH), 0)
        self.assertFalse(w4._is_w4_to_w8_safe(w4.scales))
        self.assertGreater(w4._last_sc_max_ratio, 64.0)

        x = torch.randn((2048, K), device=dev, dtype=torch.bfloat16) * 0.4
        ref = F.linear(x, w4.dequantize_weight(), w4.bias)
        got = w4(x)
        self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.9999)

        # Inference tensors (ComfyUI sampler runs under torch.inference_mode) do not track _version
        with torch.inference_mode():
            w4_inf = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
            w4_inf.qweight.random_(-(2**31), 2**31 - 1)
            w4_inf.qzeros.fill_(0x77777777)
            w4_inf.scales.copy_(torch.rand_like(w4_inf.scales) * 0.02 + 0.005)
            w4_inf.bias.normal_(0, 0.01)
            self.assertTrue(w4_inf.scales.is_inference())
            x_inf = torch.randn((2048, K), device=dev, dtype=torch.bfloat16) * 0.4
            got_inf = w4_inf(x_inf)
            ref_inf = F.linear(x_inf, w4_inf.dequantize_weight(), w4_inf.bias)
            self.assertGreater(F.cosine_similarity(ref_inf.float().flatten(), got_inf.float().flatten(), dim=0).item(), 0.999)

        # 3. Exclude filter (AUTOROUND_W4_TO_W8_EXCLUDE) pins matching layers to exact W4A16
        w4_ex = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4_ex.qweight.random_(-(2**31), 2**31 - 1)
        w4_ex.qzeros.fill_(0x77777777)
        w4_ex.scales.copy_(torch.rand_like(w4_ex.scales) * 0.02 + 0.005)
        w4_ex.bias.normal_(0, 0.01)
        w4_ex._layer_name = "layers.0.proj.ffn_down"

        w4_keep = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=True).to(dev)
        w4_keep.qweight.copy_(w4_ex.qweight)
        w4_keep.qzeros.copy_(w4_ex.qzeros)
        w4_keep.scales.copy_(w4_ex.scales)
        w4_keep.bias.copy_(w4_ex.bias)
        w4_keep._layer_name = "layers.0.proj.q"

        prev_env = os.environ.get("AUTOROUND_W4_TO_W8_EXCLUDE")
        os.environ["AUTOROUND_W4_TO_W8_EXCLUDE"] = "cross_attn, ffn_down"
        try:
            self.assertFalse(w4_ex.can_use_prequant(2048, True))
            self.assertTrue(w4_keep.can_use_prequant(2048, True))
            ref_ex = F.linear(x, w4_ex.dequantize_weight(), w4_ex.bias)
            got_ex = w4_ex(x)
            self.assertTrue(torch.allclose(ref_ex, got_ex, atol=5e-2, rtol=5e-2))
        finally:
            if prev_env is None:
                os.environ.pop("AUTOROUND_W4_TO_W8_EXCLUDE", None)
            else:
                os.environ["AUTOROUND_W4_TO_W8_EXCLUDE"] = prev_env

        # 4. Opt-in real-activation outlier & drift profiler
        prof_mod = importlib.import_module(f"{_PKG_NAME}.benchmarks.profile_act_outliers")
        dummy_dm = torch.nn.Module()
        dummy_dm.block0 = torch.nn.Module()
        dummy_dm.block0.mlp_up = w4_keep
        w4_keep._layer_name = ""
        prev_prof = w4_mod._PROFILE_ACT_OUTLIERS
        try:
            labeled = prof_mod.attach_profiler(dummy_dm, reset_stats=True)
            self.assertEqual(labeled, 1)
            self.assertEqual(w4_keep._layer_name, "block0.mlp_up")
            x_out = x.clone()
            x_out[0, 0] = 30.0
            _ = w4_keep(x_out)
            stats = w4_mod.get_act_outlier_stats()
            self.assertIn("block0.mlp_up", stats)
            st = stats["block0.mlp_up"]
            self.assertEqual(st["calls"], 1)
            self.assertGreater(st["crest_max"], 10.0)
            self.assertGreater(st["cos_min"], 0.999)
            summary = w4_mod.format_act_outlier_summary(top_n=5)
            self.assertIn("Top by input crest factor", summary)
            self.assertIn("Top by W4->W8 vs W4A16 rel_l2 drift", summary)
            self.assertIn("block0.mlp_up", summary)
        finally:
            prof_mod.detach_profiler()
            w4_mod._PROFILE_ACT_OUTLIERS = prev_prof
            w4_mod.reset_act_outlier_profiler()
            w4_mod.clear_w8_scratch()

    def test_fused_qkv_3way_prequant_w4_to_w8_and_fallbacks(self):
        torch.manual_seed(17)
        dev = torch.device("cuda")
        K, N = 256, 128
        for sym_zp in (True, False):
            for M in (512, 1024):
                owner = nn.Module()
                mods = []
                for _ in range(3):
                    ql = w4_mod.TritonW4A16Linear(K, N, group_size=128, bias=False).to(dev)
                    ql.qweight.random_(-(2**31), 2**31 - 1)
                    if sym_zp:
                        ql.qzeros.fill_(0x77777777)
                    else:
                        ql.qzeros.random_(-(2**31), 2**31 - 1)
                    ql.scales.copy_(torch.rand_like(ql.scales) * 0.02 + 0.005)
                    mods.append(patcher_mod.AutoRoundLinear(ql).to(dev))
                q_ar, k_ar, v_ar = mods
                x = torch.randn((M, K), device=dev, dtype=torch.bfloat16) * 0.4
                x_i8, x_sc = w8_mod.quantize_row_int8(x)

                ref = torch.cat([
                    q_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                    k_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                    v_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                ], dim=-1)
                got = fused_ops._fused_qkv_3way_prequant(owner, q_ar, k_ar, v_ar, x_i8, x_sc, None, torch.bfloat16)
                self.assertIsNotNone(got)
                self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.999)

                # disable_w4_to_w8=True falls back to _w4a8_gemm_kernel and still matches
                q_ar.qlinear.disable_w4_to_w8 = True
                got_w4a8 = fused_ops._fused_qkv_3way_prequant(owner, q_ar, k_ar, v_ar, x_i8, x_sc, None, torch.bfloat16)
                self.assertIsNotNone(got_w4a8)
                self.assertGreater(F.cosine_similarity(ref.float().flatten(), got_w4a8.float().flatten(), dim=0).item(), 0.999)
                q_ar.qlinear.disable_w4_to_w8 = False

                # Outlier spike disables W4->W8 automatically without failing
                k_ar.qlinear.scales[0, : max(4, N // 10)] *= 100.0
                k_ar.qlinear.invalidate_caches()
                owner._autoround_fused_qkv = None
                ref_out = torch.cat([
                    q_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                    k_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                    v_ar.forward_prequant(x_i8, x_sc, None, (M,), torch.bfloat16),
                ], dim=-1)
                got_out = fused_ops._fused_qkv_3way_prequant(owner, q_ar, k_ar, v_ar, x_i8, x_sc, None, torch.bfloat16)
                self.assertIsNotNone(got_out)
                self.assertGreater(F.cosine_similarity(ref_out.float().flatten(), got_out.float().flatten(), dim=0).item(), 0.999)

                # force_w4a16=True returns None so caller falls back to W4A16
                v_ar.qlinear.force_w4a16 = True
                self.assertIsNone(fused_ops._fused_qkv_3way_prequant(owner, q_ar, k_ar, v_ar, x_i8, x_sc, None, torch.bfloat16))

    def test_krea2_fused_blocks_and_pair_act_quant(self):
        import comfy.ldm.krea2.model as krea2_m

        torch.manual_seed(23)
        dev = torch.device("cuda")
        B, L, D, H = 1, 512, 256, 4
        head_dim = D // H

        # 1. sigmoid_mul_quant_int8 & swiglu_quant_int8 parity
        a = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16) * 0.5
        b = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16) * 0.5
        s_i8, s_sc, _ = fused_ops.sigmoid_mul_quant_int8(a, b)
        s_deq = s_i8.to(torch.float32) * s_sc.view(-1, 1)
        s_ref = (a.float() * torch.sigmoid(b.float())).reshape(-1, D)
        self.assertGreater(F.cosine_similarity(s_ref.flatten(), s_deq.flatten(), dim=0).item(), 0.999)

        g_i8, g_sc, _ = fused_ops.swiglu_quant_int8(a, b)
        g_deq = g_i8.to(torch.float32) * g_sc.view(-1, 1)
        g_ref = (F.silu(a.float()) * b.float()).reshape(-1, D)
        self.assertGreater(F.cosine_similarity(g_ref.flatten(), g_deq.flatten(), dim=0).item(), 0.999)

        # 2. Full _patch_krea2_blocks parity vs reference SingleStreamBlock
        def _make_w8(in_f, out_f):
            ql = w8_mod.HipW8A8Linear(in_f, out_f, bias=False).to(dev)
            ql.weight.random_(-127, 127)
            ql.weight_scale.copy_(torch.rand_like(ql.weight_scale) * 0.015 + 0.001)
            return patcher_mod.AutoRoundLinear(ql).to(dev)

        class _DummyKrea2RMS(nn.Module):
            def __init__(self, dim):
                super().__init__()
                self.eps = 1e-5
                self.scale = nn.Parameter(torch.randn(dim, device=dev, dtype=torch.bfloat16) * 0.05)

            def forward(self, x):
                w = self.scale.float() + 1.0
                return F.rms_norm(x.float(), (x.shape[-1],), weight=w, eps=self.eps).to(x.dtype)

        class _DummyKrea2DM(nn.Module):
            def __init__(self):
                import comfy.ops
                super().__init__()
                blk = krea2_m.SingleStreamBlock(
                    D, H, 2, bias=False, device="cpu", dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init
                )
                blk.prenorm = _DummyKrea2RMS(D)
                blk.postnorm = _DummyKrea2RMS(D)
                blk.mod.lin = nn.Parameter(torch.randn(6 * D, device=dev, dtype=torch.bfloat16) * 0.02)
                blk.attn.wq = _make_w8(D, D)
                blk.attn.wk = _make_w8(D, D)
                blk.attn.wv = _make_w8(D, D)
                blk.attn.gate = _make_w8(D, D)
                blk.attn.wo = _make_w8(D, D)
                blk.attn.qknorm = krea2_m.QKNorm(
                    head_dim, device=dev, dtype=torch.bfloat16, operations=comfy.ops.disable_weight_init
                )
                for p in blk.attn.qknorm.parameters():
                    nn.init.normal_(p, std=0.05)
                mlpdim = blk.mlp.gate.out_features
                blk.mlp.gate = _make_w8(D, mlpdim)
                blk.mlp.up = _make_w8(D, mlpdim)
                blk.mlp.down = _make_w8(mlpdim, D)
                self.blocks = nn.ModuleList([blk])
                self.txtfusion = True
                self.txtmlp = True
                self._unpack_context = True
                self.pe_embedder = True

        dm = _DummyKrea2DM()
        x = torch.randn((B, L, D), device=dev, dtype=torch.bfloat16) * 0.3
        vec = torch.randn((B, 1, 6 * D), device=dev, dtype=torch.bfloat16) * 0.05
        with torch.no_grad():
            ref = dm.blocks[0](x.clone(), vec, freqs=None, mask=None)
            fused_ops.patch_fused_blocks(dm)
            got = dm.blocks[0](x.clone(), vec, freqs=None, mask=None)
        self.assertGreater(F.cosine_similarity(ref.float().flatten(), got.float().flatten(), dim=0).item(), 0.998)

    def test_ace_music_flash_vae_fused_ops_and_patch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA/ROCm required")
        import comfy.ops
        from comfy.ldm.ace.music_flash_decoder import AceMusicFlashDecoder
        import AutoRoundDiTLoader.seedvr2d as seedvr2d_mod

        dev = torch.device("cuda:0")

        # 1. fused_folded_snake 3D channelwise + 4D spectral (fp16 & fp32)
        for dt in (torch.float16, torch.float32):
            x3 = torch.randn((2, 64, 300), device=dev, dtype=dt) * 0.5
            a3 = torch.randn((64,), device=dev, dtype=dt) * 0.5
            ib3 = torch.randn((64,), device=dev, dtype=dt) * 0.5
            ref3 = x3 + torch.sin(x3 * a3.view(1, -1, 1)).square() * ib3.view(1, -1, 1)
            got3 = fused_ops.fused_folded_snake(x3, a3, ib3, channelwise=True)
            self.assertLess((ref3.float() - got3.float()).abs().max().item(), 2e-3 if dt == torch.float16 else 1e-5)

            x4 = torch.randn((1, 32, 17, 300), device=dev, dtype=dt) * 0.5
            a4 = torch.randn((300,), device=dev, dtype=dt) * 0.5
            ib4 = torch.randn((300,), device=dev, dtype=dt) * 0.5
            ref4 = x4 + torch.sin(x4 * a4.view(1, 1, 1, -1)).square() * ib4.view(1, 1, 1, -1)
            got4 = fused_ops.fused_folded_snake(x4, a4, ib4, channelwise=False)
            self.assertLess((ref4.float() - got4.float()).abs().max().item(), 2e-3 if dt == torch.float16 else 1e-5)

        # 2. fused_conv2d_small_cout (C_out=2, non-pow2 H/W, with and without bias)
        xc = torch.randn((1, 64, 19, 301), device=dev, dtype=torch.float16) * 0.3
        wc = torch.randn((2, 64, 7, 7), device=dev, dtype=torch.float16) * 0.1
        bc = torch.randn((2,), device=dev, dtype=torch.float16) * 0.1
        for b_use in (bc, None):
            ref_c = F.conv2d(xc, wc, b_use, stride=(1, 1), padding=(3, 3))
            got_c = fused_ops.fused_conv2d_small_cout(xc, wc, b_use, padding=(3, 3))
            self.assertEqual(got_c.shape, ref_c.shape)
            self.assertLess((ref_c.float() - got_c.float()).abs().max().item(), 5e-3)

        # 3. SeedVR2DVAE patching AceMusicFlashDecoder (enabled=True vs enabled=False)
        torch.manual_seed(42)
        dec = AceMusicFlashDecoder(comfy.ops.disable_weight_init).to(device=dev, dtype=torch.float16).eval()
        for p in dec.parameters():
            p.data.normal_(0, 0.02)
        for b in dec.buffers():
            b.data.fill_(1.0)
        win = torch.hann_window(4096, device=dev, dtype=torch.float32)
        z = torch.randn((1, 128, 8), device=dev, dtype=torch.float16)

        class _DummyVAE:
            def __init__(self, fsm):
                self.first_stage_model = fsm

            def decode(self, z_in):
                return self.first_stage_model.decode_chunk(z_in, win)

            def clone(self):
                return _DummyVAE(self.first_stage_model)

        vae_wrap = _DummyVAE(dec)
        node = seedvr2d_mod.SeedVR2DVAE()
        vae_disabled = node.patch_vae(vae_wrap, enabled=False)[0]
        vae_enabled = node.patch_vae(vae_wrap, enabled=True)[0]
        with torch.no_grad():
            out_off = vae_disabled.decode(z)
            out_on = vae_enabled.decode(z)
        cos = F.cosine_similarity(out_off.float().reshape(1, -1), out_on.float().reshape(1, -1)).item()
        self.assertGreater(cos, 0.999)
        self.assertFalse(dec._autoround_vae_fused_enabled)


if __name__ == "__main__":
    unittest.main()
