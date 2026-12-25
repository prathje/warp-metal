# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: findings of the review of the mujoco_warp v4.2 constructs (CPU vs Metal).

- element writes to a tile parameter of a ``@wp.func`` reach the caller's tile;
- such writes with a lane's own operands, or on one lane only, do not run on
  per-lane copies of a shared tile in a block kernel;
- kernels with many small tiles are guarded against Apple's compiler, too;
- the artifact cache key covers every Metal codegen source;
- CPU launches wait for Metal work on arrays held by an array of structs or
  set as raw ctypes.
"""

import os
import textwrap
import unittest
from unittest import mock

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR16V42GapsReview(unittest.TestCase):
    def test_element_writes_through_func_tile_parameter(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            wp.config.enable_backward = False

            N = 6
            Tile = wp.tile(dtype=float, shape=(N, N), storage="shared")

            @wp.func
            def red(x: float) -> float:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.func
            def lane_elem(t: Tile, l: int, v: float):
                for i in range(l, N, wp.block_dim()):
                    t[i, 1] = v + float(i)

            @wp.func
            def nested(t: Tile, l: int, v: float):
                lane_elem(t, l, v)

            @wp.func
            def lane0_elem(t: Tile, l: int, v: float):
                if l == 0:
                    t[2, 1] = v

            @wp.func
            def whole_add(t: Tile, l: int, v: float):
                t += wp.tile_full(shape=(N, N), value=v, dtype=float)

            def make(fn, in_callee):
                @wp.func
                def whole(a: wp.array3d[float], o: wp.array3d[float], w: int, l: int, v: float):
                    t = wp.tile_load(a[w], shape=(N, N), storage="shared")
                    fn(t, l, v)
                    wp.tile_store(o[w], t)

                def in_func(a: wp.array3d[float], o: wp.array3d[float]):
                    w, l = wp.tid()
                    s = float(0.0)
                    for i in range(l, N, wp.block_dim()):
                        s += a[w, i, 0]
                    whole(a, o, w, l, red(s))

                def in_body(a: wp.array3d[float], o: wp.array3d[float]):
                    w, l = wp.tid()
                    t = wp.tile_load(a[w], shape=(N, N), storage="shared")
                    fn(t, l, 3.0)
                    wp.tile_store(o[w], t)

                return in_func if in_callee else in_body

            an = (np.random.default_rng(0).integers(0, 64, (5, N, N)) / 8.0).astype(np.float32)
            for fn in (lane_elem, nested, lane0_elem, whole_add):
                for in_callee in (False, True):
                    name = f"{fn.key}_{int(in_callee)}"
                    k = wp.Kernel(make(fn, in_callee), key=name, module=wp.get_module("m_" + name))
                    res = {}
                    for dev in ("cpu", "metal:0"):
                        o = wp.zeros((5, N, N), dtype=float, device=dev)
                        wp.launch_tiled(k, dim=5, inputs=[wp.array(an, device=dev), o], block_dim=32, device=dev)
                        res[dev] = o.numpy()
                    assert not np.array_equal(res["cpu"], an), name
                    np.testing.assert_array_equal(res["cpu"], res["metal:0"], err_msg=name)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_cpu_launch_waits_for_arrays_without_a_recorded_device(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.struct
            class Holder:
                x: wp.array[float]

            @wp.kernel
            def slow(x: wp.array[float], n: int):
                i = wp.tid()
                v = x[i]
                for _ in range(n):
                    v = wp.sin(v) + 1.0
                x[i] = v * 0.0 + x[i] + 1.0

            @wp.kernel
            def copy(a: wp.array[float], b: wp.array[float]):
                b[wp.tid()] = a[wp.tid()]

            @wp.kernel
            def copy_held(a: wp.array[Holder], b: wp.array[float]):
                b[wp.tid()] = a[0].x[wp.tid()]

            N = 200000
            warm = wp.zeros(N, dtype=float, device="metal:0")
            wp.launch(slow, dim=N, inputs=[warm, 1], device="metal:0")
            wp.synchronize()
            wp.launch(copy, dim=1, inputs=[wp.zeros(1, device="cpu"), wp.zeros(1, device="cpu")], device="cpu")
            for _ in range(3):
                for held in (True, False):
                    b = wp.zeros(N, dtype=float, device="cpu")
                    x = wp.zeros(N, dtype=float, device="metal:0")
                    if held:
                        h = Holder()
                        h.x = x
                        arr = wp.array([h], dtype=Holder, device="cpu")
                        wp.load_module(device="cpu")
                        wp.launch(slow, dim=N, inputs=[x, 400], device="metal:0")
                        wp.launch(copy_held, dim=N, inputs=[arr, b], device="cpu")
                    else:
                        cmd = wp.launch(copy, dim=N, inputs=[wp.zeros(N, device="cpu"), b], device="cpu", record_cmd=True)
                        cmd.set_param_at_index_from_ctype(0, x.__ctype__())
                        wp.launch(slow, dim=N, inputs=[x, 400], device="metal:0")
                        cmd.launch()
                    np.testing.assert_array_equal(b.numpy(), 1.0)
            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_many_small_tiles_keep_their_writes(self):
        # Reduced from a random kernel. Apple's compiler lost ``t[1, 0] = -1`` in ``last``: no
        # private array is large here, but together the 3x3 tiles fill the registers.
        snippet = textwrap.dedent(
            """
            import numpy as np
            wp.config.enable_backward = False

            N = 3
            Tile = wp.tile(dtype=float, shape=(N, N), storage="shared")

            @wp.func
            def red(x: float) -> float:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.func
            def f6(a: wp.array3d[float], s: wp.array2d[float], o: wp.array3d[float], w: int, l: int) -> float:
                t = wp.tile_load(a[w], shape=(N, N), storage="shared")
                if l == 0:
                    s[w, 2] = 0.75
                u = float(0.75)
                for i in range(l, N, wp.block_dim()):
                    t[i, 0] = a[w, i, 2] * u
                wp.tile_store(o[w], t)
                return u * 0.5 + 0.5

            @wp.func
            def f1(a: wp.array3d[float], s: wp.array2d[float], o: wp.array3d[float], w: int, l: int) -> float:
                t = wp.tile_zeros(shape=(N, N), dtype=float, storage="shared")
                for k in range(3):
                    x5 = t[1, 2]
                    for b in range(0, N, wp.block_dim()):
                        i = b + l
                        ii = wp.min(i, N - 1)
                        wp.tile_scatter_add(t, ii, 0, a[w, ii, 0] * x5, i < N, False)
                    u7 = f6(a, s, o, w, l)
                for i in range(l, N, wp.block_dim()):
                    t[i, 2] = a[w, i, 1] * 0.75
                e = float(0.0)
                for i in range(l, N, wp.block_dim()):
                    e += a[w, i, 2] * 0.625
                u = red(e) / float(N)
                return u * 0.5 - 0.375

            @wp.func
            def f28(a: wp.array3d[float], nit: wp.array[int], w: int, l: int, p: Tile, q: float) -> float:
                t = wp.tile_load(a[w], shape=(N, N), storage="shared")
                k = int(0)
                while k < nit[w]:
                    e = float(0.0)
                    for i in range(l, N, wp.block_dim()):
                        e += t[i, 2] * 0.25
                    k += 1
                if q * 0.5 + 0.125 > 0.125:
                    for b in range(0, N, wp.block_dim()):
                        i = b + l
                        ii = wp.min(i, N - 1)
                        wp.tile_scatter_add(t, ii, 0, a[w, ii, 1], i < N, False)
                return p[2, 1]

            @wp.func
            def last(a: wp.array3d[float], nit: wp.array[int], o: wp.array3d[float], w: int, l: int) -> float:
                t = wp.tile_zeros(shape=(N, N), dtype=float, storage="shared")
                e = float(0.0)
                for i in range(l, N, wp.block_dim()):
                    e += t[i, 0] * 0.625
                u = red(e) / float(N)
                v = -1.0
                if l == 0:
                    t[1, 0] = v
                r = f28(a, nit, w, l, t, u)
                wp.tile_store(o[w], t)
                return t[1, 1]

            @wp.kernel(module="unique")
            def k(a: wp.array3d[float], nit: wp.array[int], s: wp.array2d[float], o: wp.array3d[float]):
                w, l = wp.tid()
                u = f1(a, s, o, w, l)
                x = u * 0.5 + a[w, 2, 0]
                if l == 0:
                    s[w, 2] = x
                r = last(a, nit, o, w, l)

            an = (np.random.default_rng(1221).integers(0, 9, (5, N, N)) / 8.0).astype(np.float32)
            nit = np.arange(5, dtype=np.int32)
            res = {}
            for dev in ("cpu", "metal:0"):
                s = wp.zeros((5, N), dtype=float, device=dev)
                o = wp.zeros((5, N, N), dtype=float, device=dev)
                wp.launch_tiled(
                    k, dim=5, inputs=[wp.array(an, device=dev), wp.array(nit, device=dev), s, o], block_dim=32, device=dev
                )
                res[dev] = (s.numpy(), o.numpy())
            np.testing.assert_array_equal(res["cpu"][1][:, 1, 0], -1.0)
            np.testing.assert_array_equal(res["cpu"][1], res["metal:0"][1])
            np.testing.assert_allclose(res["cpu"][0], res["metal:0"][0], rtol=1e-6)
            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_small_arrays_are_guarded_next_to_large_ones(self):
        from warp._src.metal_unroll_guard import guard  # noqa: PLC0415

        def source(small, large):
            body = "".join(f"    T s{i}; s{i}.c[0] = o[{i}];\n" for i in range(small))
            body += "    float b[64]; b[1] = o[0];\n" if large else ""
            body += "".join(f"    o[{i}] = s{i}.c[0];\n" for i in range(small))
            return "struct T { float c[9]; };\nkernel void k(device float* o [[buffer(0)]]) {\n" + body + "}\n"

        with mock.patch.dict(os.environ, {"WARP_METAL_UNROLL_GUARD": "auto"}):
            for large in (False, True):
                self.assertNotIn("s0.c[0]", guard(source(15, large), "crowded"))
                self.assertIn("s0.c[0]", guard(source(2, large), "few"))

    def test_artifact_key_covers_codegen_sources(self):
        # A kernel cached before a change to one of these must not be reused after it.
        import warp._src.codegen_metal as cm  # noqa: PLC0415

        read = set()
        real_open = open

        def spy(path, *args, **kwargs):
            read.add(os.path.basename(str(path)))
            return real_open(path, *args, **kwargs)

        with mock.patch.object(cm, "_codegen_source_hash_cached", None), mock.patch("builtins.open", spy):
            cm._codegen_source_hash()
        src_dir = os.path.dirname(cm.__file__)
        expected = {f for f in os.listdir(src_dir) if f.startswith("codegen_metal") and f.endswith(".py")}
        self.assertEqual(expected - read, set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
