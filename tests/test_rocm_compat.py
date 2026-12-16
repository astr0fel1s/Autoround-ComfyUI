"""Tests for backends/rocm_compat.py (HIP mesh3d ops, INT8 slice, sage alignment)."""

import math
import os
import sys
import unittest

import torch
import torch.nn.functional as F

_COMFY_ROOT = "/home/ruben/.local/share/ComfyUI"
if _COMFY_ROOT not in sys.path:
    sys.path.insert(0, _COMFY_ROOT)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from backends.rocm_compat import (  # noqa: E402
    _patch_hip_sage_int8_alignment,
    _patch_int8_tensorwise_slice,
    _patch_mesh3d_kitchen_op,
    install_rocm_compat_hooks,
)


def _make_uv_sphere(dev: torch.device, n_lat: int = 24, n_lon: int = 48):
    """Build a closed UV sphere mesh (~2.2k faces) inside [-0.4, 0.4]^3."""
    verts = [[0.0, 0.4, 0.0]]
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        y = 0.4 * math.cos(theta)
        r = 0.4 * math.sin(theta)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            verts.append([r * math.cos(phi), y, r * math.sin(phi)])
    verts.append([0.0, -0.4, 0.0])

    faces = []
    # Top cap
    for j in range(n_lon):
        faces.append([0, 1 + (j + 1) % n_lon, 1 + j])
    # Middle quads -> 2 tris
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([row0 + j, row0 + jn, row1 + j])
            faces.append([row0 + jn, row1 + jn, row1 + j])
    # Bottom cap
    bot = len(verts) - 1
    row_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        faces.append([bot, row_last + j, row_last + (j + 1) % n_lon])

    return (
        torch.tensor(verts, dtype=torch.float32, device=dev),
        torch.tensor(faces, dtype=torch.int64, device=dev),
    )


@unittest.skipUnless(torch.cuda.is_available(), "GPU required")
class TestRocmCompat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_rocm_compat_hooks()

    def test_mesh3d_kitchen_op_routed_to_hip(self):
        if not getattr(torch.version, "hip", None):
            self.skipTest("ROCm/HIP only")
        import comfy_extras.mesh3d.postprocess.qem_decimate as qem_decimate
        import comfy_extras.mesh3d.postprocess.remesh as remesh
        import comfy_extras.nodes_mesh_postprocess as nodes_mp

        # Calling twice must remain idempotent
        _patch_mesh3d_kitchen_op()
        _patch_mesh3d_kitchen_op()

        probe = torch.empty((1,), device="cuda:0")
        ops = (
            "mesh_bvh",
            "closest_point_on_mesh",
            "closest_hit_on_mesh",
            "edge_collapse_checks",
            "connected_components",
            "min_cut",
            "delaunay3d",
        )
        for mod in (qem_decimate, remesh, nodes_mp):
            for op in ops:
                fn = mod._kitchen_op(op, probe)
                self.assertIsNotNone(fn, f"{mod.__name__}._kitchen_op({op!r}) returned None")

    def test_hip_mesh_bvh_raycast_and_closest_point(self):
        import comfy_extras.nodes_mesh_postprocess as nodes_mp

        dev = torch.device("cuda:0")
        v, f = _make_uv_sphere(dev)
        tri = v[f]
        bvh = nodes_mp._build_triangle_bvh(tri)
        self.assertIn("ck", bvh)

        orig = torch.zeros((256, 3), device=dev)
        dirs = F.normalize(torch.randn((256, 3), device=dev), dim=-1)
        t_hit, f_hit, hit = nodes_mp._closest_hit_rays_bvh(orig, dirs, tri, bvh, tmin=0.0, tmax=2.0)
        self.assertTrue(bool(hit.all()))
        self.assertTrue(bool(torch.isfinite(t_hit).all()))
        self.assertTrue(bool((f_hit >= 0).all()))

        pts = torch.randn((256, 3), device=dev)
        bp, bf = nodes_mp._closest_points_on_mesh_bvh(pts, tri, bvh, return_face=True)
        self.assertTrue(bool(torch.isfinite(bp).all()))
        self.assertTrue(bool((bf >= 0).all()))

    def test_hip_remesh_solid_and_qem_simplify(self):
        from comfy_extras.mesh3d.postprocess.qem_decimate import qem_simplify
        from comfy_extras.mesh3d.postprocess.remesh import remesh_narrow_band_dc

        dev = torch.device("cuda:0")
        v, f = _make_uv_sphere(dev)

        # Exercises mesh_bvh, connected_components, min_cut, delaunay3d
        rv, rf, _ = remesh_narrow_band_dc(
            v, f, resolution=64, sign_mode="solid", smooth_iters=2
        )
        self.assertGreater(rv.shape[0], 100)
        self.assertGreater(rf.shape[0], 100)
        self.assertTrue(bool(torch.isfinite(rv).all()))

        # Exercises edge_collapse_checks + connected_components
        dv, df, _ = qem_simplify(rv, rf, target_faces=500)
        self.assertGreater(dv.shape[0], 50)
        self.assertLessEqual(df.shape[0], 600)
        self.assertTrue(bool(torch.isfinite(dv).all()))

    def test_int8_tensorwise_zero_copy_slice(self):
        from comfy_kitchen.tensor.base import QuantizedTensor
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

        _patch_int8_tensorwise_slice()
        dev = torch.device("cuda:0")
        x = torch.randn((1, 1, 256), device=dev, dtype=torch.bfloat16)
        qdata = torch.randint(-127, 127, (1024, 256), device=dev, dtype=torch.int8)
        scale = torch.rand((1024, 1), device=dev, dtype=torch.float32) * 0.02 + 0.001
        qt = QuantizedTensor(
            qdata,
            "TensorWiseINT8Layout",
            TensorWiseINT8Layout.Params(
                scale=scale,
                orig_dtype=torch.bfloat16,
                orig_shape=(1024, 256),
                convrot=True,
                convrot_groupsize=256,
            ),
        )
        s = qt[:640]
        self.assertIsInstance(s, QuantizedTensor)
        self.assertEqual(s.shape, (640, 256))
        self.assertEqual(s._qdata.data_ptr(), qt._qdata.data_ptr())
        diff = (F.linear(x, qt)[..., :640] - F.linear(x, s)).abs().max().item()
        self.assertEqual(diff, 0.0)

    def test_hip_sage_int8_alignment_idempotent(self):
        if not getattr(torch.version, "hip", None):
            self.skipTest("ROCm/HIP only")
        import comfy_kitchen.backends.hip as hip_backend

        _patch_hip_sage_int8_alignment()
        fn = hip_backend.sage_int8_quantize
        self.assertTrue(getattr(fn, "_ck_align_patched", False))
        _patch_hip_sage_int8_alignment()
        self.assertIs(hip_backend.sage_int8_quantize, fn)


if __name__ == "__main__":
    unittest.main()
