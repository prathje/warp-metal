# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: explicit lane-dim launches that read ``wp.tile(<per-thread value>)`` across lanes.

``wp.launch(k, dim=(n, B), block_dim=B)`` of a tile kernel that reads the lane
runs every lane as its own one-thread block on Metal (CPU semantics). A
``wp.tile(x)`` of a per-thread value then holds one lane, where CUDA holds the
whole block, so reductions, scans, extracts and stores of it would silently
differ from CUDA (Warp 1.20's batched ``TiledDot`` hit this). Such launches
must raise; the cooperative ``block_dim=32`` lowering (CUDA semantics), the
sum-into-memory pattern and lane-local tile math keep working.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalLaneValueTile(unittest.TestCase):
    def test_lane_value_tile_reductions_raise_or_match_cuda(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            def make(B):
                @wp.kernel(module="unique")
                def k_sum(x: wp.array[float], out: wp.array[float]):
                    i, lane = wp.tid()
                    v = x[i * B + lane]
                    s = wp.tile_sum(wp.tile(v))
                    if lane == 0:
                        out[i] = s[0]

                @wp.kernel(module="unique")
                def k_store(x: wp.array[float], out: wp.array[float]):
                    i, lane = wp.tid()
                    v = x[i * B + lane]
                    wp.tile_store(out, wp.tile_sum(wp.tile(v)), offset=i)

                @wp.func
                def block_max(v: float):
                    return wp.tile_max(wp.tile(v))[0]

                @wp.kernel(module="unique")
                def k_func(x: wp.array[float], out: wp.array[float]):
                    i, lane = wp.tid()
                    m = block_max(x[i * B + lane])
                    if lane == 0:
                        out[i] = m

                @wp.kernel(module="unique")
                def k_local(x: wp.array[float], out: wp.array[float]):
                    # lane-local tile math only: same on every backend
                    i, lane = wp.tid()
                    v = x[i * B + lane]
                    t = wp.tile(v)
                    u = wp.tile_map(wp.sin, t) + t
                    out[i * B + lane] = wp.untile(u * 2.0)

                @wp.kernel(module="unique")
                def k_atomic(x: wp.array[float], out: wp.array[float]):
                    # sums into memory: per-lane atomics give the block total
                    i, lane = wp.tid()
                    v = x[i * B + lane]
                    wp.tile_atomic_add(out, wp.tile_sum(wp.tile(v)), offset=0)

                return k_sum, k_store, k_func, k_local, k_atomic

            n = 4
            for B in (64, 32):
                k_sum, k_store, k_func, k_local, k_atomic = make(B)
                xs = (np.arange(n * B, dtype=np.float32) * 0.5 + 1.0)
                cuda_sum = xs.reshape(n, B).sum(1)
                cuda_max = xs.reshape(n, B).max(1)
                x = wp.array(xs, device="metal:0")
                for k in (k_sum, k_store, k_func):
                    out = wp.zeros(n, dtype=float, device="metal:0")
                    try:
                        wp.launch(k, dim=(n, B), inputs=[x, out], block_dim=B, device="metal:0")
                    except MetalCodegenError as e:
                        assert "wp.tile() of a per-thread value" in str(e), e
                        # the per-lane model refuses; a block_dim=32 kernel-scope sum is cooperative
                        assert B != 32 or k is not k_sum, (B, k.key)
                        continue
                    # whatever runs must have CUDA's block semantics
                    assert B == 32, (B, k.key, out.numpy())
                    ref = cuda_max if k is k_func else cuda_sum
                    np.testing.assert_array_equal(out.numpy(), ref)

                res = {}
                for dev in ("cpu", "metal:0"):
                    xd = wp.array(xs, device=dev)
                    o1 = wp.zeros(n * B, dtype=float, device=dev)
                    wp.launch(k_local, dim=(n, B), inputs=[xd, o1], block_dim=B, device=dev)
                    o2 = wp.zeros(1, dtype=float, device=dev)
                    wp.launch(k_atomic, dim=(n, B), inputs=[xd, o2], block_dim=B, device=dev)
                    res[dev] = (o1.numpy(), o2.numpy())
                np.testing.assert_allclose(res["metal:0"][0], res["cpu"][0], rtol=1e-6)
                np.testing.assert_allclose(res["metal:0"][1], [xs.astype(np.float64).sum()], rtol=1e-6)
                np.testing.assert_allclose(res["cpu"][1], [xs.astype(np.float64).sum()], rtol=1e-6)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_segmented_tiled_dot_kernel_refuses_per_lane_launch(self):
        # Warp 1.20's segmented TiledDot kernels sum wp.tile(lane value) per
        # block; TiledDot routes batched dots around them on Metal, and a
        # direct per-lane launch must not silently sum one lane per block.
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError
            from warp._src.optim.linear import _create_segmented_tiled_dot_kernels

            tile = 64
            _, seg_dot, _ = _create_segmented_tiled_dot_kernels(tile)
            dev = "metal:0"
            a = wp.array(np.ones((1, 256), dtype=np.float32), device=dev)
            partial = wp.zeros((1, 4), dtype=float, device=dev)
            in_offs = wp.array([0, 256], dtype=int, device=dev)
            out_offs = wp.array([0, 4], dtype=int, device=dev)
            try:
                wp.launch(seg_dot, dim=(1, 4, tile), inputs=[a, a, partial, in_offs, out_offs],
                          block_dim=tile, device=dev)
                wp.synchronize_device(dev)
            except MetalCodegenError as e:
                assert "wp.tile() of a per-thread value" in str(e), e
            else:
                raise AssertionError(f"expected MetalCodegenError, got {partial.numpy()}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_one_dimensional_block_launches_refuse_lane_value_tiles(self):
        # wp.launch(k, dim=B, block_dim=B) has no lane dim to fold: CUDA reduces
        # the block, Metal (serial model) would reduce one thread per block.
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            @wp.kernel(module="unique")
            def k_scan(x: wp.array[float], out: wp.array[float]):
                lane = wp.tid()
                v = x[lane]
                s = wp.tile_scan_exclusive(wp.tile(v))
                out[lane] = wp.tile_extract(s, lane)

            @wp.kernel(module="unique")
            def k_plain(x: wp.array[float], out: wp.array[float]):
                i = wp.tid()
                v = x[i]
                out[i] = wp.untile(wp.tile(v) * 2.0)

            xs = np.arange(64, dtype=np.float32) + 1.0
            dev = "metal:0"
            x = wp.array(xs, device=dev)
            out = wp.zeros(64, dtype=float, device=dev)
            for kwargs in ({"block_dim": 64}, {}):  # explicit and default (256) block_dim
                try:
                    wp.launch(k_scan, dim=64, inputs=[x, out], device=dev, **kwargs)
                    wp.synchronize_device(dev)
                except MetalCodegenError as e:
                    assert "wp.tile() of a per-thread value" in str(e), e
                else:
                    raise AssertionError(f"expected MetalCodegenError ({kwargs}), got {out.numpy()[-4:]}")
            # block_dim=1 asks for per-thread tiles: allowed, same as CPU
            res = {}
            for d in ("cpu", dev):
                xd = wp.array(xs, device=d)
                o = wp.zeros(64, dtype=float, device=d)
                wp.launch(k_scan, dim=64, inputs=[xd, o], block_dim=1, device=d)
                o2 = wp.zeros(64, dtype=float, device=d)
                wp.launch(k_plain, dim=64, inputs=[xd, o2], block_dim=64, device=d)
                res[d] = (o.numpy(), o2.numpy())
            np.testing.assert_array_equal(res[dev][0], res["cpu"][0])
            np.testing.assert_array_equal(res[dev][1], xs * 2.0)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)


class TestMetalErfcinvTail(unittest.TestCase):
    @unittest.skipUnless(_is_apple_silicon() and _has_mlx(), "Metal backend requires Apple Silicon + MLX")
    def test_erfcinv_small_arguments_match_cpu(self):
        # Warp 1.20 (GH-2201) forms the erfcinv tails from log(x / 2); Metal
        # used erfinv(1 - x), which returned inf for x < ~6e-8.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k(x: wp.array[float], y: wp.array[float]):
                i = wp.tid()
                y[i] = wp.erfcinv(x[i])

            rng = np.random.default_rng(1)
            xs = np.concatenate([[0.0, 2.0, -0.1, 2.1, np.nan, 1.0, 1e-30, 1e-20, 1e-10, 1e-7, 1e-6, 0.2706706,
                                  1.7293294, 2.0 - 1e-7],
                                 10.0 ** rng.uniform(-37, 0.3, 2000), rng.uniform(0.0, 2.0, 2000)]).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                x = wp.array(xs, device=dev)
                y = wp.zeros(len(xs), dtype=float, device=dev)
                wp.launch(k, dim=len(xs), inputs=[x, y], device=dev)
                res[dev] = y.numpy()
            c, m = res["cpu"], res["metal:0"]
            np.testing.assert_array_equal(np.isnan(m), np.isnan(c))
            fin = np.isfinite(c)
            np.testing.assert_array_equal(m[~fin & ~np.isnan(c)], c[~fin & ~np.isnan(c)])
            np.testing.assert_allclose(m[fin], c[fin], rtol=2e-6, atol=0)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)


if __name__ == "__main__":
    unittest.main(verbosity=2)
