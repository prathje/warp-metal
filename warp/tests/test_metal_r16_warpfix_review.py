# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Findings of the independent review of the Metal round-16 fixes."""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalBlockDimLanesReview(unittest.TestCase):
    """``wp.launch(k, dim=(n, B), block_dim=B)``: one thread runs all lanes on Metal."""

    def test_lane_state_raises_and_reductions_match(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            A = wp.array(dtype=float)
            B, D, N = 64, 4, 256
            kernels = []

            def case(raises):
                return lambda f: kernels.append((f, raises))

            @wp.func
            def bump(o: A, i: int):
                wp.atomic_add(o, i, 1.0)

            # silently different from the CPU before: must raise
            @case(True)
            def atomic_in_function(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = x[i]
                bump(o, 200 + b)

            @case(True)
            def running_sum(x: A, o: A):
                b, l = wp.tid()
                s = float(0.0)
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    s += x[i]
                    o[i] = s

            @case(True)
            def shared_random_state(x: A, o: A):
                b, l = wp.tid()
                state = wp.rand_init(3, b)
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = wp.randf(state)

            @case(True)
            def array_changed_by_one_lane(x: A, o: A):
                b, l = wp.tid()
                t = wp.zeros(shape=(4,), dtype=float)
                if l == 0:
                    t[1] += 7.0
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = t[1]

            @case(True)
            def sum_from_one(x: A, o: A):  # B lanes start at 1 each
                b, l = wp.tid()
                s = float(1.0)
                for i in range(b * 50 + l, (b + 1) * 50, wp.block_dim()):
                    s += x[i]
                o[b] = wp.tile_sum(wp.tile(s))[0]

            # the usual reduction over a block: must work
            @case(False)
            def reduction(x: A, o: A):
                b, l = wp.tid()
                s = float(0.0)
                hi = float(-1.0e9)
                for i in range(b * 50 + l, (b + 1) * 50, wp.block_dim()):
                    if x[i] > 60.0:
                        s += x[i]
                    hi = wp.max(hi, wp.sin(x[i]))
                o[b] = wp.tile_sum(wp.tile(s * 2.0))[0]
                o[b + 10] = wp.tile_max(wp.tile(hi))[0]

            @case(False)
            def struct_like_locals(x: A, o: A):
                b, l = wp.tid()
                scale = wp.vec2(2.0, 3.0)
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    y = float(0.0)
                    for j in range(3):
                        y += x[i] * float(j)
                    o[i] = y * scale[1]
                if l == 0:
                    o[200 + b] = scale[0]

            for f, raises in kernels:
                k = wp.kernel(f, module="unique", enable_backward=False)
                res = {}
                for dev in ("cpu", "metal:0"):
                    x = wp.array(np.arange(N, dtype=np.float32) + 1, device=dev)
                    o = wp.zeros(N, dtype=float, device=dev)
                    try:
                        if dev == "cpu":  # block_dim() is 1 with explicit lanes on the CPU: tiled is the reference
                            wp.launch_tiled(k, dim=[D], inputs=[x, o], block_dim=B, device=dev)
                        else:
                            wp.launch(k, dim=(D, B), inputs=[x, o], block_dim=B, device=dev)
                    except MetalCodegenError:
                        assert dev != "cpu" and raises, f.__name__
                        continue
                    assert dev == "cpu" or not raises, f.__name__
                    res[dev] = o.numpy()
                if not raises:
                    np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-6, err_msg=f.__name__)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
