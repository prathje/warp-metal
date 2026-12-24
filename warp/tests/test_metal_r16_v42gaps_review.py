# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: findings of the review of the mujoco_warp v4.2 constructs (CPU vs Metal).

- element writes to a tile parameter of a ``@wp.func`` reach the caller's tile;
- such writes with a lane's own operands, or on one lane only, do not run on
  per-lane copies of a shared tile in a block kernel;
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
