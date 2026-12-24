# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal round-16 fixes: ``wp.block_dim()`` with an explicit lane dim."""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalBlockDimLanes(unittest.TestCase):
    """``wp.launch(k, dim=(n, B), block_dim=B)`` of a kernel that calls ``wp.block_dim()``.

    Metal folds the lane dim (one thread per block, ``wp.block_dim() == 1``).
    That is right only for lane-strided loops; index arithmetic with the
    width silently wrote 1 of B elements before.
    """

    def test_folds_only_lane_strided_loops(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            A = wp.array(dtype=float)
            B, D, N = 64, 4, 256
            kernels = []

            def case(raises):
                return lambda f: kernels.append((f.__name__, wp.kernel(f, module="unique"), raises))

            @case(False)
            def strided(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 32 + l, (b + 1) * 32, wp.block_dim()):
                    if i % 5 == 1:
                        continue
                    o[i] = x[i] * 2.0

            @case(False)
            def guards(x: A, o: A):
                b, l = wp.tid()
                bd = wp.block_dim()
                for i in range(b * 8 + l, (b + 1) * 8, bd):
                    o[i] = x[i]
                if l == 0:
                    wp.atomic_add(o, 100 + b, 1.0)
                if l == bd - 1:
                    o[200 + b] = 3.0

            @case(False)
            def width_only(x: A, o: A):
                b, l = wp.tid()
                o[b] = x[b] * float(wp.block_dim())

            @case(True)
            def index_arith(x: A, o: A):
                b, l = wp.tid()
                i = b * wp.block_dim() + l
                o[i] = float(i)

            @case(True)
            def lane_index(x: A, o: A):
                b, l = wp.tid()
                o[b * 64 + l] = float(wp.block_dim())

            @case(True)
            def strided_break(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 64 + l, (b + 1) * 64, wp.block_dim()):
                    if i % 5 == 1:
                        break
                    o[i] = x[i] * 2.0

            @case(True)
            def guard_else(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = x[i]
                if l == 0:
                    o[100 + b] = 1.0
                else:
                    o[200 + b] = 2.0

            @case(True)
            def guard_return(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = x[i]
                if l == 0:
                    return
                o[200 + b] = 2.0

            @case(True)
            def atomic_per_lane(x: A, o: A):
                b, l = wp.tid()
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = x[i]
                wp.atomic_add(o, 200 + b, 1.0)

            def run(k, dev, tiled):
                x = wp.array(np.arange(N, dtype=np.float32) + 1, device=dev)
                o = wp.full(N, -1.0, dtype=float, device=dev)
                if tiled:
                    wp.launch_tiled(k, dim=[D], inputs=[x, o], block_dim=B, device=dev)
                else:
                    wp.launch(k, dim=(D, B), inputs=[x, o], block_dim=B, device=dev)
                return o.numpy()

            for name, k, raises in kernels:
                # launch_tiled gives CPU one lane per block: always the fold
                np.testing.assert_array_equal(run(k, "metal:0", True), run(k, "cpu", True), err_msg=name)
                if raises:
                    try:
                        run(k, "metal:0", False)
                    except MetalCodegenError as e:
                        assert "wp.block_dim()" in str(e), str(e)
                    else:
                        raise AssertionError(f"{name} did not raise")
                else:
                    np.testing.assert_array_equal(run(k, "metal:0", False), run(k, "cpu", False), err_msg=name)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)


if __name__ == "__main__":
    unittest.main(verbosity=2)
