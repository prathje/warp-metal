# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: Warp constructs first used by mujoco_warp v4.2 (CPU / NumPy vs Metal).

- ``wp.tile()`` of a lane value inside a ``@wp.func`` that a block kernel
  calls: reductions (float / int / vec6 / mat33), a scan and indexed reads,
  including reads where not every lane is active;
- callee tile ops the lanes cannot do each on their own (one thread runs
  the block, as on CPU);
- an in-place tile Cholesky and solve in a ``@wp.func`` of a block kernel,
  loaded from arrays the kernel also updates with atomics;
- ``@wp.func_native`` with a tile parameter;
- ``wp.array(ptr=arr[i].ptr + offset, ...)`` row views and atomics on them;
- ``wp.launch_tiled`` kernels whose lanes exchange values without reading
  ``wp.block_dim()``;
- tile ops in a branch that compares compile-time constants to false
  (``warp.fem`` dispatch assembly);
- ``max_blocks`` (not applied on Metal: warns when it would bind);
- CPU launches that take Metal arrays (wait for the pending Metal work);
- bounds-checked loads of vector-element tiles (clipped range copies).

Where a block of one thread (CPU) cannot be the reference, the expected
values come from NumPy.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native

_REFUSED = """
def refused(fn, *needles):
    from warp._src.codegen_metal import MetalCodegenError
    try:
        fn()
    except MetalCodegenError as e:
        assert all(n in str(e) for n in needles), str(e)
        return True
    return False
"""


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR16V42Gaps(unittest.TestCase):
    def test_lane_value_reduce_in_func(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            vec6 = wp.types.vector(length=6, dtype=float)

            @wp.func
            def red_f(x: float) -> float:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.func
            def red_i(x: int) -> int:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.func
            def red_v6(x: vec6) -> vec6:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.func
            def red_m33(x: wp.mat33) -> wp.mat33:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            # lanes stride over N items, so a block of one lane (CPU) and of 32 agree
            @wp.kernel
            def k(a: wp.array2d[float], N: int, of: wp.array[float], oi: wp.array[int], ov: wp.array[vec6],
                  om: wp.array[wp.mat33], od: wp.array[float]):
                w, l = wp.tid()
                sf = float(0.0)
                si = int(0)
                sv = vec6(0.0)
                sm = wp.mat33(0.0)
                for i in range(l, N, wp.block_dim()):
                    x = a[w, i]
                    sf += x
                    si += int(x * 10.0)
                    sv += vec6(x, 2.0 * x, 3.0 * x, 4.0 * x, 5.0 * x, float(i))
                    sm += wp.mat33(x, 0.0, 1.0, float(i), x, x, 2.0, 3.0, x)
                d = wp.tile_reduce(wp.add, wp.tile(sf, preserve_type=True))[0]
                f = red_f(sf)
                ii = red_i(si)
                v = red_v6(sv)
                m = red_m33(sm)
                if l == 0:
                    of[w] = f
                    oi[w] = ii
                    ov[w] = v
                    om[w] = m
                    od[w] = d

            rng = np.random.default_rng(0)
            NW, N = 5, 77
            an = (rng.integers(0, 64, (NW, N)) / 8.0).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(an, device=dev)
                outs = [wp.zeros(NW, dtype=t, device=dev) for t in (float, int, vec6, wp.mat33, float)]
                wp.launch_tiled(k, dim=NW, inputs=[a, N, *outs], block_dim=32, device=dev)
                res[dev] = [o.numpy() for o in outs]
            for x, y in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(res["metal:0"][0], an.sum(axis=1))
            assert np.abs(res["metal:0"][2][:, 5] - (N * (N - 1) / 2)).max() == 0
            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_lane_value_scan_and_indexed_reads(self):
        # ``blocks[owner]`` of mujoco_warp's _scatter_qfrc_blocks: a lane reads
        # another lane's element, also where that lane is not in the branch.
        snippet = textwrap.dedent(
            """
            import numpy as np

            BD = 32

            @wp.func
            def owner_block(n: int, rec: wp.vec3i, src: int, active: bool) -> wp.vec3i:
                ends = wp.tile_scan_inclusive(wp.tile(n))
                blocks = wp.tile(rec, preserve_type=True)
                out = wp.vec3i(0)
                if active:
                    b = blocks[src]
                    out = wp.vec3i(b[0], b[1], ends[src])
                return out

            # mujoco_warp's cone lists: each lane's slot after the lanes before it
            @wp.func
            def first_slot(n: int) -> int:
                prefix = wp.tile_scan_inclusive(wp.tile(n))
                return wp.untile(prefix) - n

            @wp.kernel
            def k_untile(a: wp.array2d[int], out: wp.array2d[int]):
                w, l = wp.tid()
                out[w, l] = first_slot(int(a[w, l])) + 0 * wp.block_dim()

            @wp.kernel
            def k_func(a: wp.array2d[int], n_active: wp.array[int], src: wp.array2d[int], out: wp.array2d[wp.vec3i]):
                w, l = wp.tid()
                x = int(a[w, l])
                out[w, l] = owner_block(x, wp.vec3i(x, 2 * x + l, l), src[w, l], l < n_active[w])

            @wp.kernel
            def k_body(a: wp.array2d[int], n_active: wp.array[int], src: wp.array2d[int], out: wp.array2d[int]):
                w, l = wp.tid()
                x = int(a[w, l])
                s = wp.tile_scan_inclusive(wp.tile(x))
                if l < n_active[w]:
                    acc = int(0)
                    i = int(0)
                    while i < 3:
                        acc += s[(src[w, l] + i) % wp.block_dim()]
                        i += 1
                    out[w, l] = acc

            rng = np.random.default_rng(1)
            NW = 64
            a = rng.integers(0, 100, (NW, BD)).astype(np.int32)
            na = rng.integers(0, BD + 1, NW).astype(np.int32)
            src = rng.integers(0, BD, (NW, BD)).astype(np.int32)
            cs = np.cumsum(a, axis=1)
            dev = "metal:0"
            args = [wp.array(a, device=dev), wp.array(na, device=dev), wp.array(src, device=dev)]

            out = wp.zeros((NW, BD), dtype=int, device=dev)
            wp.launch_tiled(k_untile, dim=NW, inputs=[args[0], out], block_dim=BD, device=dev)
            np.testing.assert_array_equal(out.numpy(), cs - a)

            out = wp.zeros((NW, BD), dtype=wp.vec3i, device=dev)
            wp.launch_tiled(k_func, dim=NW, inputs=[*args, out], block_dim=BD, device=dev)
            exp = np.zeros((NW, BD, 3), np.int32)
            for w in range(NW):
                for l in range(na[w]):
                    s = src[w, l]
                    exp[w, l] = (a[w, s], 2 * a[w, s] + s, cs[w, s])
            np.testing.assert_array_equal(out.numpy(), exp)

            out = wp.zeros((NW, BD), dtype=int, device=dev)
            wp.launch_tiled(k_body, dim=NW, inputs=[*args, out], block_dim=BD, device=dev)
            exp = np.zeros((NW, BD), np.int32)
            for w in range(NW):
                for l in range(na[w]):
                    exp[w, l] = sum(cs[w, (src[w, l] + i) % BD] for i in range(3))
            np.testing.assert_array_equal(out.numpy(), exp)
            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_callee_tile_ops_without_lane_form_run_serially(self):
        # A kernel is tried as real lanes when a @wp.func it calls exchanges
        # lane values. Where the inlined body then holds something the lanes
        # cannot do each on their own (a cross-lane op where the lanes have
        # parted, a tile every lane holds in full that a lane updates with
        # its own entries), one thread runs the block, as on CPU.
        snippet = textwrap.dedent(
            """
            import numpy as np

            N = 12

            @wp.func
            def red(x: float) -> float:
                return wp.tile_reduce(wp.add, wp.tile(x, preserve_type=True))[0]

            @wp.kernel
            def k_reduce(a: wp.array2d[float], out: wp.array2d[float]):
                w, l = wp.tid()
                x = a[w, l]
                if x > 0.5:
                    out[w, l] = red(x)

            # mujoco_warp's _add_cone_contacts: lanes list their entries, then
            # each adds its own to the tile that is factored
            @wp.func
            def add_entries(H: wp.array2d[float], vals: wp.array2d[float], rank: int, x: wp.array[float]):
                lanes = wp.block_dim()
                mine = int(0)
                for e in range(rank, N * N, lanes):
                    if vals[e // N, e % N] != 0.0:
                        mine += 1
                total = wp.tile_scan_inclusive(wp.tile(mine))[lanes - 1]
                t = wp.tile_load(H, shape=(N, N), storage="shared")
                if total == 0:
                    return
                for it in range((N * N + lanes - 1) // lanes):
                    e = it * lanes + rank
                    has = e < N * N
                    r = int(0)
                    c = int(0)
                    v = float(0.0)
                    if has:
                        r = e // N
                        c = e % N
                        v = vals[r, c]
                    wp.tile_scatter_add(t, r, c, v, has, False)
                wp.tile_cholesky_inplace(t, fill_mode="upper", zero_opposite=False)
                rhs = wp.tile_ones(shape=N, dtype=float)
                wp.tile_store(x, wp.tile_cholesky_solve(t, rhs, fill_mode="upper"))

            @wp.kernel
            def k_scatter(H: wp.array3d[float], vals: wp.array3d[float], x: wp.array2d[float]):
                w, l = wp.tid()
                add_entries(H[w], vals[w], l, x[w])

            rng = np.random.default_rng(5)
            an = rng.random((2, 32)).astype(np.float32)
            NW = 4
            Hn = np.tile((4.0 * np.eye(N, dtype=np.float32))[None], (NW, 1, 1))
            B = rng.standard_normal((NW, N, N)).astype(np.float32) * 0.3
            Vn = np.triu(np.einsum("wij,wkj->wik", B, B)).astype(np.float32)
            Vn[3] = 0.0  # a world without entries
            res = {}
            for dev in ("cpu", "metal:0"):
                o = wp.zeros((2, 32), dtype=float, device=dev)
                wp.launch_tiled(k_reduce, dim=2, inputs=[wp.array(an, device=dev), o], block_dim=32, device=dev)
                x = wp.zeros((NW, N), dtype=float, device=dev)
                wp.launch_tiled(k_scatter, dim=NW, inputs=[wp.array(Hn, device=dev), wp.array(Vn, device=dev), x],
                                block_dim=32, device=dev)
                res[dev] = (o.numpy(), x.numpy())
            assert k_reduce._metal_artifact.coop_block_n == 0
            assert k_scatter._metal_artifact.coop_block_n == 0
            np.testing.assert_array_equal(res["cpu"][0], res["metal:0"][0])
            np.testing.assert_allclose(res["cpu"][1], res["metal:0"][1], rtol=1e-4, atol=1e-6)
            for w in range(3):
                up = np.triu(Hn[w] + Vn[w]).astype(np.float64)
                A = up + np.triu(up, 1).T
                np.testing.assert_allclose(res["metal:0"][1][w], np.linalg.solve(A, np.ones(N)), rtol=1e-4, atol=1e-5)
            assert np.all(res["metal:0"][1][3] == 0.0)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_block_kernel_cholesky_in_func(self):
        self._block_kernel_cholesky_in_func("")

    def test_block_kernel_cholesky_in_outlined_func(self):
        # The function works on threadgroup memory with the other lanes and
        # stays in the kernel when every eligible @wp.func is outlined.
        self._block_kernel_cholesky_in_func('wp.config.metal_outline_funcs = "all"')

    def _block_kernel_cholesky_in_func(self, setup):
        # The shape of mujoco_warp's Newton megakernel: lanes update H and the
        # gradient with atomics, then a @wp.func factors a tile of H in place,
        # solves and reduces. N = 40: private tiles of more than 32 elements.
        snippet = setup + textwrap.dedent(
            """
            import numpy as np

            N = 40

            @wp.func_native(snippet="WP_TILE_SYNC();")
            def tile_sync(): ...

            @wp.func
            def newton(H: wp.array2d[float], g: wp.array[float], x: wp.array[float]) -> float:
                h = wp.tile_load(H, shape=(N, N), storage="shared")
                wp.tile_cholesky_inplace(h, fill_mode="upper", zero_opposite=False)
                gt = wp.tile_load(g, shape=N)
                s = wp.tile_cholesky_solve(h, gt, fill_mode="upper")
                wp.tile_store(x, wp.tile_map(wp.neg, s))
                return wp.tile_sum(wp.tile_map(wp.mul, s, gt))[0]

            @wp.kernel
            def k(J: wp.array3d[float], d: wp.array2d[float], rounds: int, H: wp.array3d[float], g: wp.array2d[float],
                  x: wp.array2d[float], dots: wp.array2d[float]):
                w, l = wp.tid()
                for it in range(rounds):
                    # one row of J per round: H += d * J^T J (upper triangle), g += d * J
                    for e in range(l, N * (N + 1) // 2, wp.block_dim()):
                        col = (int(wp.sqrt(float(1 + 8 * e))) - 1) // 2
                        row = e - (col * (col + 1)) // 2
                        wp.atomic_add(H, w, row, col, d[w, it] * J[w, it, row] * J[w, it, col])
                    for i in range(l, N, wp.block_dim()):
                        wp.atomic_add(g, w, i, d[w, it] * J[w, it, i])
                    tile_sync()
                    dot = newton(H[w], g[w], x[w])
                    if l == 0:
                        dots[w, it] = dot
                    tile_sync()

            rng = np.random.default_rng(4)
            NW, R = 6, 3
            Jn = rng.standard_normal((NW, R, N)).astype(np.float32)
            dn = (0.5 + rng.random((NW, R))).astype(np.float32)
            H0 = np.zeros((NW, N, N), np.float32)
            H0[:, np.arange(N), np.arange(N)] = 2.0 + np.arange(N) / N
            H0 += np.tril(rng.standard_normal((NW, N, N)).astype(np.float32), -1)  # below the diagonal: not read
            g0 = rng.standard_normal((NW, N)).astype(np.float32)

            def run(dev, rounds):
                H = wp.array(H0, device=dev)
                g = wp.array(g0, device=dev)
                x = wp.zeros((NW, N), dtype=float, device=dev)
                dots = wp.zeros((NW, R), dtype=float, device=dev)
                wp.launch_tiled(k, dim=NW, inputs=[wp.array(Jn, device=dev), wp.array(dn, device=dev), rounds, H, g, x, dots],
                                block_dim=32, device=dev)
                return x.numpy(), dots.numpy(), H.numpy()

            # the last round's solution and every round's reduction, in float64
            ref_x = np.zeros((NW, N))
            ref_dot = np.zeros((NW, R))
            for w in range(NW):
                Hd = np.diag(np.diag(H0[w]).astype(np.float64))
                gd = g0[w].astype(np.float64)
                for it in range(R):
                    j = Jn[w, it].astype(np.float64)
                    Hd += dn[w, it] * np.outer(j, j)
                    gd += dn[w, it] * j
                    s = np.linalg.solve(Hd, gd)
                    ref_dot[w, it] = s @ gd
                ref_x[w] = -s

            res = {dev: run(dev, R) for dev in ("cpu", "metal:0")}
            for dev, (x, dots, H) in res.items():
                np.testing.assert_allclose(x, ref_x, rtol=5e-4, atol=5e-4, err_msg=dev)
                np.testing.assert_allclose(dots, ref_dot, rtol=5e-4, err_msg=dev)
                # H below the diagonal is neither read nor written
                np.testing.assert_array_equal(np.tril(H, -1), np.tril(H0, -1))
            np.testing.assert_allclose(res["cpu"][0], res["metal:0"][0], rtol=2e-4, atol=2e-5)
            np.testing.assert_allclose(res["cpu"][1], res["metal:0"][1], rtol=2e-4)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_native_snippet_tile_parameter(self):
        snippet = _REFUSED + textwrap.dedent(
            """
            import numpy as np
            from typing import Any

            K = 40

            @wp.func_native(snippet="t.data(wp::tile_coord(i)) = v;")
            def tile_set(t: Any, i: int, v: int): ...

            @wp.func_native(snippet="t.data(wp::tile_coord(i, j)) += v;")
            def tile_add2(t: Any, i: int, j: int, v: float): ...

            # mujoco_warp island._tile_set: lane 0 fills a shared tile serially
            @wp.kernel
            def k1(a: wp.array2d[int], out: wp.array2d[int], out7: wp.array2d[int], tot: wp.array[int]):
                w, lane = wp.tid()
                acc = wp.tile_zeros(shape=K, dtype=int, storage="shared")
                small = wp.tile_zeros(shape=7, dtype=int, storage="shared")  # same snippet, another shape
                one = wp.tile_zeros(shape=1, dtype=int, storage="shared")  # a plain scalar on Metal
                if lane == 0:
                    for i in range(K):
                        k = a[w, i]
                        if k >= 0 and k < K:
                            tile_set(acc, k, acc[k] + i + 1)
                            tile_set(small, k % 7, i)
                            tile_set(one, 0, one[0] + k)
                wp.tile_store(out[w], acc)
                wp.tile_store(out7[w], small)
                s = wp.tile_sum(acc)[0] + 1000 * one[0]
                if lane == 0:
                    tot[w] = s

            @wp.kernel
            def k2(a: wp.array2d[float], out: wp.array3d[float]):
                w = wp.tid()
                t = wp.tile_zeros(shape=(3, 13), dtype=float, storage="shared")
                for i in range(3):
                    for j in range(13):
                        tile_add2(t, i, j, a[w, i * 13 + j])
                        tile_add2(t, i, (j + 1) % 13, 1.0)
                wp.tile_store(out[w], t)

            # lanes that are real threads each hold their own copy of the tile
            @wp.func
            def bump(a: wp.array2d[float], out: wp.array2d[float], n: float):
                t = wp.tile_load(a, shape=(8, 1), offset=(0, 0), storage="shared")
                tile_add2(t, 0, 0, n)
                wp.tile_store(out, t, offset=(0, 0))

            @wp.kernel
            def k_block(a: wp.array3d[float], out: wp.array3d[float]):
                w, lane = wp.tid()
                n = wp.tile_reduce(wp.add, wp.tile(float(a[w, lane, 0])))[0]
                bump(a[w], out[w], n)

            rng = np.random.default_rng(1)
            an = rng.integers(-2, K + 2, size=(5, K)).astype(np.int32)
            fn = rng.standard_normal((5, 39)).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(an, device=dev)
                o = wp.zeros((5, K), dtype=int, device=dev)
                o7 = wp.zeros((5, 7), dtype=int, device=dev)
                t = wp.zeros(5, dtype=int, device=dev)
                wp.launch_tiled(k1, dim=[5], inputs=[a, o, o7, t], block_dim=32, device=dev)
                o2 = wp.zeros((5, 3, 13), dtype=float, device=dev)
                wp.launch_tiled(k2, dim=[5], inputs=[wp.array(fn, device=dev), o2], block_dim=1, device=dev)
                res[dev] = (o.numpy(), o7.numpy(), t.numpy(), o2.numpy())
            for x, y in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(x, y)
            exp = np.zeros((5, K), np.int64)
            for w in range(5):
                for i in range(K):
                    if 0 <= an[w, i] < K:
                        exp[w, an[w, i]] += i + 1
            np.testing.assert_array_equal(res["metal:0"][0], exp)
            ksum = np.array([sum(int(k) for k in an[w] if 0 <= k < K) for w in range(5)])
            np.testing.assert_array_equal(res["metal:0"][2], exp.sum(axis=1) + 1000 * ksum)
            np.testing.assert_allclose(res["metal:0"][3], fn.reshape(5, 3, 13) + 1.0, rtol=1e-6)

            dev = "metal:0"
            a3 = wp.zeros((5, 32, 1), dtype=float, device=dev)
            o3 = wp.zeros((5, 32, 1), dtype=float, device=dev)
            assert refused(
                lambda: wp.launch_tiled(k_block, dim=[5], inputs=[a3, o3], block_dim=32, device=dev),
                "native snippet",
            )
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_array_ptr_row_views(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            N = 40

            @wp.kernel
            def k(J: wp.array3d[float], src: wp.array2d[float], adr: wp.array2d[int], out: wp.array2d[float]):
                w, g = wp.tid()
                a = adr[w, g]
                # mujoco_warp make_constraint: a row of the world's Jacobian block as an array
                row = wp.array(ptr=J[w, 0].ptr + wp.uint64(a) * wp.uint64(4), shape=(N,), dtype=float)
                wp.tile_store(row, wp.tile_load(src[w], shape=N, offset=g))
                s = float(0.0)
                for i in range(N):
                    row[i] = row[i] + float(g)
                    s += row[i]
                wp.atomic_add(row, g, 2.5)
                wp.atomic_sub(row, g + 5, 1.0)
                V = wp.array(ptr=J[w, 1].ptr + wp.uint64(8), shape=(2, 3), dtype=float)
                if g < 2:
                    wp.atomic_add(V, g, 2, float(g + 1))
                out[w, g] = s

            rng = np.random.default_rng(2)
            sn = rng.standard_normal((3, N + 4)).astype(np.float32)
            an = np.tile(np.array([0, 50, 100, 163], dtype=np.int32), (3, 1))
            res = {}
            for dev in ("cpu", "metal:0"):
                J = wp.zeros((3, 5, 41), dtype=float, device=dev)
                o = wp.zeros((3, 4), dtype=float, device=dev)
                wp.launch_tiled(k, dim=[3, 4], inputs=[J, wp.array(sn, device=dev), wp.array(an, device=dev), o],
                                block_dim=1, device=dev)
                res[dev] = (J.numpy(), o.numpy())
            np.testing.assert_array_equal(res["cpu"][0], res["metal:0"][0])
            np.testing.assert_allclose(res["cpu"][1], res["metal:0"][1], rtol=1e-6)
            exp = np.zeros((3, 5 * 41), np.float32)
            for w in range(3):
                for g, a in enumerate(an[w]):
                    exp[w, a : a + N] = sn[w, g : g + N] + np.float32(g)
                    exp[w, a + g] += np.float32(2.5)
                    exp[w, a + g + 5] -= np.float32(1.0)
                exp[w, 43 + 2] += 1.0
                exp[w, 43 + 5] += 2.0
            np.testing.assert_allclose(res["metal:0"][0].reshape(3, -1), exp, rtol=1e-6, atol=1e-6)
            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_lane_exchange_kernel(self):
        # mujoco_warp smooth._kinematics_lanes: one work item per lane, the
        # lanes pass poses to each other through a wp.tile() in a @wp.func.
        snippet = _REFUSED + textwrap.dedent(
            """
            import numpy as np

            G = 8

            @wp.func
            def lane_pose(pos: wp.vec3, quat: wp.quat, laneid: int):
                pose = wp.tile_extract(wp.tile(wp.transform(pos, quat), preserve_type=True), laneid)
                return wp.transform_get_translation(pose), wp.transform_get_rotation(pose)

            @wp.kernel
            def k(p: wp.array2d[wp.vec3], anc: wp.array2d[int], out: wp.array2d[wp.vec3], outq: wp.array2d[wp.quat]):
                b, selfid = wp.tid()
                groupadr = selfid - selfid % G
                pos = p[b, selfid]
                quat = wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 0.1 * float(selfid))
                for i in range(3):
                    a = anc[i, selfid % G]
                    src = selfid
                    if a >= 0:
                        src = groupadr + a
                    pa, qa = lane_pose(pos, quat, src)
                    if a >= 0:
                        pos = wp.quat_rotate(qa, pos) + pa
                        quat = wp.normalize(qa * quat)
                out[b, selfid] = pos
                outq[b, selfid] = quat

            def quat_rot(q, v):
                u = q[:3]
                return v + 2.0 * np.cross(u, np.cross(u, v) + q[3] * v)

            def quat_mul(a, b):
                ax, ay, az, aw = a
                bx, by, bz, bw = b
                return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                                 aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])

            def reference(pn, an, BD):
                ref = np.zeros(pn.shape)
                refq = np.zeros(pn.shape[:2] + (4,))
                for b in range(pn.shape[0]):
                    pos = pn[b].astype(np.float64).copy()
                    quat = np.array([[0, 0, np.sin(0.05 * s), np.cos(0.05 * s)] for s in range(BD)])
                    for i in range(3):
                        npos, nq = pos.copy(), quat.copy()
                        for s in range(BD):
                            a = an[i, s % G]
                            if a >= 0:
                                src = s - s % G + a
                                npos[s] = quat_rot(quat[src], pos[s]) + pos[src]
                                q = quat_mul(quat[src], quat[s])
                                nq[s] = q / np.linalg.norm(q)
                        pos, quat = npos, nq
                    ref[b], refq[b] = pos, quat
                return ref, refq

            rng = np.random.default_rng(3)
            NB = 5
            an = np.stack([np.where(np.arange(G) >= (1 << i), np.arange(G) - (1 << i), -1) for i in range(3)])
            an = an.astype(np.int32)
            dev = "metal:0"

            def launch(BD):
                pn = rng.standard_normal((NB, BD, 3)).astype(np.float32)
                o = wp.zeros((NB, BD), dtype=wp.vec3, device=dev)
                oq = wp.zeros((NB, BD), dtype=wp.quat, device=dev)
                wp.launch_tiled(k, dim=[NB], inputs=[wp.array(pn, dtype=wp.vec3, device=dev), wp.array(an, device=dev), o, oq],
                                block_dim=BD, device=dev)
                return pn, o.numpy(), oq.numpy()

            pn, o, oq = launch(32)
            ref, refq = reference(pn, an, 32)
            np.testing.assert_allclose(o, ref, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(oq, refq, rtol=1e-4, atol=1e-4)
            # other widths run lane 0 alone: the default CPU model (a block of one thread) ...
            for BD in (64, 16):
                pn, o, oq = launch(BD)
                oc = wp.zeros((NB, BD), dtype=wp.vec3, device="cpu")
                oqc = wp.zeros((NB, BD), dtype=wp.quat, device="cpu")
                wp.launch_tiled(k, dim=[NB], inputs=[wp.array(pn, dtype=wp.vec3, device="cpu"), wp.array(an, device="cpu"), oc, oqc],
                                block_dim=BD, device="cpu")
                np.testing.assert_allclose(o, oc.numpy(), rtol=1e-5, atol=1e-6)
            # ... and are refused when CPU is asked for real lanes, which the fold would not match
            wp.config.enable_cpu_blocks = True
            for BD in (64, 16):
                assert refused(lambda: launch(BD), "every lane does its own share"), BD
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_dead_tile_branch_and_fem_dispatch(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            import warp.fem as fem
            import warp.sparse as sp

            TILE = 1

            # ``if wp.static(TILE) > 1`` keeps the tile branch in the IR
            @wp.kernel
            def k(a: wp.array2d[float], out: wp.array2d[float]):
                i, j, lane = wp.tid()
                v = a[i, j]
                if wp.static(TILE) > 1:
                    v = wp.tile_sum(wp.tile(v, preserve_type=True))[0]
                out[i, j] = 2.0 * v

            an = np.arange(12, dtype=np.float32).reshape(3, 4)
            for dev in ("cpu", "metal:0"):
                out = wp.zeros((3, 4), dtype=float, device=dev)
                wp.launch(k, dim=(3, 4, 1), inputs=[wp.array(an, device=dev), out], device=dev)
                np.testing.assert_array_equal(out.numpy(), 2.0 * an)

            @fem.integrand
            def mass(s: fem.Sample, u: fem.Field, v: fem.Field):
                return u(s) * v(s)

            @fem.integrand
            def diffusion(s: fem.Sample, u: fem.Field, v: fem.Field):
                return wp.dot(fem.grad(u, s), fem.grad(v, s))

            @fem.integrand
            def load(s: fem.Sample, domain: fem.Domain, v: fem.Field):
                x = domain(s)
                return v(s) * (x[0] + 2.0 * x[1])

            res = {}
            for dev in ("cpu", "metal:0"):
                with wp.ScopedDevice(dev):
                    geo = fem.Grid2D(res=wp.vec2i(6, 5))
                    space = fem.make_polynomial_space(geo, degree=2)
                    dom = fem.Cells(geo)
                    u = fem.make_trial(space, domain=dom)
                    v = fem.make_test(space, domain=dom)
                    out = []
                    for form in (mass, diffusion):
                        M = fem.integrate(form, fields={"u": u, "v": v}, assembly="dispatch", output_dtype=float)
                        x = wp.array(np.linspace(0.5, 1.5, M.nrow).astype(np.float32))
                        y = wp.zeros(M.nrow, dtype=float)
                        sp.bsr_mv(M, x, y)
                        out.append(y.numpy())
                    out.append(fem.integrate(load, fields={"v": v}, assembly="dispatch", output_dtype=float).numpy())
                    res[dev] = out
            for x, y in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-5)
            assert abs(res["metal:0"][2].sum() - 1.5) < 1e-5
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_max_blocks_warns_and_runs_every_item(self):
        snippet = textwrap.dedent(
            """
            import contextlib
            import io
            import numpy as np

            @wp.kernel(grid_stride=True)
            def k(a: wp.array[int]):
                a[wp.tid()] = wp.tid() + 1

            dev = "metal:0"
            assert wp.get_device(dev).sm_count == 0
            assert wp.get_suggested_block_size(k, dev) == (1, 1)
            a = wp.zeros(5000, dtype=int, device=dev)
            b = wp.zeros(100, dtype=int, device=dev)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                for _ in range(2):
                    wp.launch(k, dim=5000, inputs=[a], max_blocks=2, block_dim=64, device=dev)
                wp.launch(k, dim=100, inputs=[b], max_blocks=2, block_dim=64, device=dev)
            np.testing.assert_array_equal(a.numpy(), np.arange(5000) + 1)
            np.testing.assert_array_equal(b.numpy(), np.arange(100) + 1)
            assert buf.getvalue().count("max_blocks smaller than") == 1, buf.getvalue()
            """
        )
        _run_with_metal_native(self, snippet, timeout=120)

    def test_cpu_launch_on_metal_arrays_waits_for_metal(self):
        # Metal arrays are unified memory, so a CPU launch may take them; it
        # must see the Metal launches, fills and copies queued before it.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel
            def heavy(a: wp.array[float], n: int):
                i = wp.tid()
                s = float(0.0)
                for k in range(n):
                    s += wp.sin(float(k + i)) * 1.0e-9
                a[i] = a[i] + 1.0 + s * 0.0

            @wp.kernel
            def read(a: wp.array[float], out: wp.array[float]):
                i = wp.tid()
                out[i] = a[i]

            @wp.struct
            class S:
                a: wp.array[float]

            @wp.kernel
            def read_s(s: S, out: wp.array[float]):
                i = wp.tid()
                out[i] = s.a[i]

            N = 1 << 16
            bad = 0
            for trial in range(20):
                a = wp.zeros(N, dtype=float, device="metal:0")
                out = wp.zeros(N, dtype=float, device="cpu")
                for _ in range(5):
                    wp.launch(heavy, dim=N, inputs=[a, 2000], device="metal:0")
                if trial % 3 == 0:
                    wp.launch(read, dim=N, inputs=[a, out], device="cpu")
                elif trial % 3 == 1:
                    s = S(); s.a = a
                    wp.launch(read_s, dim=N, inputs=[s, out], device="cpu")
                else:
                    cmd = wp.launch(read, dim=N, inputs=[a, out], device="cpu", record_cmd=True)
                    wp.launch(heavy, dim=N, inputs=[a, 2000], device="metal:0")
                    cmd.launch()
                    out.assign(out.numpy() - 1.0)
                bad += int(not np.all(out.numpy() == 5.0))
            assert bad == 0, f"{bad} of 20 CPU launches read Metal arrays before the pending Metal work had run"

            # CPU writes are seen by the next Metal launch
            a = wp.zeros(N, dtype=float, device="metal:0")
            o2 = wp.zeros(N, dtype=float, device="metal:0")
            wp.launch(heavy, dim=N, inputs=[a, 10], device="cpu")
            wp.launch(read, dim=N, inputs=[a, o2], device="metal:0")
            assert np.all(o2.numpy() == 1.0), "a CPU launch's writes were lost"

            try:
                with wp.ScopedCapture(device="metal:0") as cap:
                    wp.launch(heavy, dim=N, inputs=[a, 10], device="metal:0")
                    wp.launch(read, dim=N, inputs=[a, out], device="cpu")
                raise AssertionError("a CPU launch on Metal arrays inside a Metal capture must raise")
            except RuntimeError as e:
                assert "graph capture is active" in str(e), e

            """
        )
        _run_with_metal_native(self, snippet, timeout=180)

    def test_vector_tile_load_partly_outside(self):
        # Bounds-checked loads of vec3 / spatial-vector tiles that reach past
        # the end of the source read zeros there. 16 x vec6 is the load of
        # mujoco_warp's dense flex contact Jacobian, whose per-component
        # range tests kept Apple's compiler busy for minutes.
        snippet = textwrap.dedent(
            """
            import time
            import numpy as np

            K = 16

            @wp.kernel
            def k(a6: wp.array2d[wp.spatial_vector], a3: wp.array3d[wp.vec3], off: wp.array[int], n: int,
                  o6: wp.array2d[wp.spatial_vector], o3: wp.array3d[wp.vec3], osum: wp.array[float]):
                i = wp.tid()
                w = i % 3
                t6 = wp.tile_load(a6[w], shape=K, offset=off[i], bounds_check=True)
                t3 = wp.tile_load(a3[w], shape=(4, 5), offset=(off[i] // 4, off[i] % 3), bounds_check=True)
                acc = wp.tile_zeros(shape=K, dtype=wp.vec3)
                for r in range(n):
                    acc = wp.tile_map(wp.add, acc, wp.tile_map(wp.spatial_top, t6))
                    acc = wp.tile_map(wp.add, acc, wp.tile_map(wp.spatial_bottom, t6))
                wp.tile_store(o6[i], t6)
                wp.tile_store(o3[i], t3)
                s = wp.tile_sum(acc)[0]
                e6 = t6[5]
                e3 = t3[3, 4]
                osum[i] = s[0] + s[1] + s[2] + e6[3] + e3[1]

            rng = np.random.default_rng(7)
            N6, R3, C3 = 21, 9, 6
            a6n = rng.standard_normal((3, N6, 6)).astype(np.float32)
            a3n = rng.standard_normal((3, R3, C3, 3)).astype(np.float32)
            offn = np.array([0, 5, 6, 3, 10, 13, 21, 40, 16, 15, 20, 1], dtype=np.int32)
            NI = len(offn)
            res = {}
            for dev in ("cpu", "metal:0"):
                o6 = wp.zeros((NI, K), dtype=wp.spatial_vector, device=dev)
                o3 = wp.zeros((NI, 4, 5), dtype=wp.vec3, device=dev)
                osum = wp.zeros(NI, dtype=float, device=dev)
                t0 = time.time()
                wp.launch_tiled(k, dim=[NI], inputs=[wp.array(a6n, dtype=wp.spatial_vector, device=dev),
                                wp.array(a3n, dtype=wp.vec3, device=dev), wp.array(offn, device=dev), 2, o6, o3, osum],
                                block_dim=1, device=dev)
                res[dev] = (o6.numpy(), o3.numpy(), osum.numpy())
                assert time.time() - t0 < 60.0, f"{dev}: {time.time() - t0:.0f} s"
            np.testing.assert_array_equal(res["cpu"][0], res["metal:0"][0])
            np.testing.assert_array_equal(res["cpu"][1], res["metal:0"][1])
            np.testing.assert_allclose(res["cpu"][2], res["metal:0"][2], rtol=1e-5, atol=1e-5)
            e6 = np.zeros((NI, K, 6), np.float32)
            e3 = np.zeros((NI, 4, 5, 3), np.float32)
            for i, off in enumerate(offn):
                w = i % 3
                for r in range(K):
                    if 0 <= off + r < N6:
                        e6[i, r] = a6n[w, off + r]
                for r in range(4):
                    for c in range(5):
                        rr, cc = off // 4 + r, off % 3 + c
                        if 0 <= rr < R3 and 0 <= cc < C3:
                            e3[i, r, c] = a3n[w, rr, cc]
            np.testing.assert_array_equal(res["metal:0"][0], e6)
            np.testing.assert_array_equal(res["metal:0"][1], e3)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_ir_blocks_one_line_braces(self):
        from warp._src.codegen_metal import _IRBlocks  # noqa: PLC0415

        lines = [
            "    int __pa1_shape[2] = {0, 0};",
            "    for (var_i = 0; var_i < 4; ++var_i) {",
            "        var_t = wp::tile_load(var_a, var_i);",
            "        var_u = wp::tile_transpose(var_t);",
            "        if (var_c) { var_x = 1; }",
            "        wp::tile_matmul(var_u, var_t, var_o);",
            "    }",
        ]
        blocks = _IRBlocks(lines)
        self.assertTrue(blocks.ok)
        # the reload of ``var_t`` in the next iteration runs the transpose again before the read
        self.assertFalse(blocks.reach(2, 5, 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
