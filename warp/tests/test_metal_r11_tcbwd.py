# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: cooperative (32-lane) reverse of ``wp.tile_cholesky`` / ``wp.tile_lower_solve``.

A backward kernel whose factors are in the cooperative range (24..88) runs in
the cooperative tile model like its forward: the fused threadgroup-resident
reverse (``wp_tile_adjchol_res``) for a top-level load -> cholesky -> store
chain (factor resident too up to N = 64; above, private factor and the duals in
the factorization scratch), the by-value cooperative helpers
(``wp_tile_adjchol_coop`` / ``wp_tile_adjlsolve_coop``) otherwise. Cooperative kernels replicate the
body across the 32 lanes: forward atomics run on lane 0 with their results
broadcast (r11-mblock), backward bodies with non-lane-safe gradient side
effects stay serial. Each test compares values and gradients with CPU in a
subprocess and checks which lowering the artifact used.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native

_COMMON = textwrap.dedent(
    """
    import numpy as np

    def spd(rng, b, n):
        g = rng.standard_normal((b, n, n))
        return (g @ g.transpose(0, 2, 1) / n + np.eye(n)).astype(np.float32)

    def same(a, b, what, rtol=1e-4):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=what + " (NaN pattern)")
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b), err_msg=what + " (inf pattern)")
        f = np.isfinite(b)
        scale = max(1.0, float(np.abs(b[f]).max())) if f.any() else 1.0
        np.testing.assert_allclose(a[f], b[f], rtol=rtol, atol=rtol * scale, err_msg=what)

    def adj_src(k):
        (art, _pso), = k._metal_adj_cache.values()
        return art, art.source + (art.header or "")

    def make_chol(n):
        @wp.kernel(module="unique")
        def k(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
            i = wp.tid()
            wp.tile_store(out[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(n, n))))
        return k

    def run_chol(k, a0, w0):
        res = {}
        for dev in ("cpu", "metal:0"):
            a = wp.array(a0, device=dev, requires_grad=True)
            out = wp.zeros(a0.shape, dtype=float, device=dev, requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch_tiled(k, dim=a0.shape[0], inputs=[a], outputs=[out], device=dev, block_dim=64)
            tape.backward(grads={out: wp.array(w0, device=dev)})
            res[dev] = (out.numpy(), a.grad.numpy())
        return res
    """
)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR11TileCholBackward(unittest.TestCase):
    def test_cholesky_reverse_cooperative_matches_cpu(self):
        # N <= 64: fused reverse with a resident factor; 72 / 88: fused
        # reverse with the private factor, duals in the factorization scratch.
        # N = 88 failed before ("Compute function exceeds available stack space").
        snippet = _COMMON + textwrap.dedent(
            """
            for n, helper in ((24, "wp_tile_adjchol_res_24"), (33, "wp_tile_adjchol_res_33"),
                              (64, "wp_tile_adjchol_res_64"), (72, "wp_tile_adjchol_res_pl_72"),
                              (88, "wp_tile_adjchol_res_pl_88")):
                rng = np.random.default_rng(n)
                k = make_chol(n)
                res = run_chol(k, spd(rng, 3, n), rng.standard_normal((3, n, n)).astype(np.float32))
                same(res["metal:0"][0], res["cpu"][0], f"L n={n}")
                same(res["metal:0"][1], res["cpu"][1], f"adjA n={n}")
                art, src = adj_src(k)
                assert art.coop_chol_n == n, (n, art.coop_chol_n)
                assert helper in src, (n, helper)
                assert "wp_tile_adjchol_" + str(n) + "_float(" not in src, n
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_cholesky_reverse_invalid_input_matches_cpu(self):
        # Non-SPD / singular / non-finite input: the NaN / inf pattern of the
        # gradient must be CPU's (no pivot clamp, zero-pivot rule as native).
        snippet = _COMMON + textwrap.dedent(
            """
            for n in (24, 48, 72):
                rng = np.random.default_rng(n + 1)
                a0 = spd(rng, 4, n)
                a0[1] -= 3.0 * np.eye(n, dtype=np.float32)
                a0[2, n // 2, n // 2] = -1.0
                a0[3, 0, 0] = np.inf
                res = run_chol(make_chol(n), a0, rng.standard_normal((4, n, n)).astype(np.float32))
                same(res["metal:0"][0], res["cpu"][0], f"L n={n}")
                same(res["metal:0"][1], res["cpu"][1], f"adjA n={n}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_cholesky_lower_solve_chain_cooperative_matches_cpu(self):
        # chol -> lower_solve -> store: the by-value cooperative helpers for
        # both reverses (K = 1 vector and K = 5 matrix right-hand sides).
        snippet = _COMMON + textwrap.dedent(
            """
            def make(n, k2):
                @wp.kernel(module="unique")
                def k(a: wp.array3d(dtype=float), y: wp.array3d(dtype=float), z: wp.array3d(dtype=float),
                      l: wp.array3d(dtype=float)):
                    i = wp.tid()
                    lt = wp.tile_cholesky(wp.tile_load(a[i], shape=(n, n)))
                    wp.tile_store(l[i], lt)
                    wp.tile_store(z[i], wp.tile_lower_solve(lt, wp.tile_load(y[i], shape=(n, k2))))
                return k

            for n, k2 in ((24, 1), (40, 5), (80, 3)):
                rng = np.random.default_rng(n)
                a0 = spd(rng, 3, n)
                y0 = rng.standard_normal((3, n, k2)).astype(np.float32)
                wz = rng.standard_normal((3, n, k2)).astype(np.float32)
                wl = rng.standard_normal((3, n, n)).astype(np.float32)
                k = make(n, k2)
                res = {}
                for dev in ("cpu", "metal:0"):
                    a = wp.array(a0, device=dev, requires_grad=True)
                    y = wp.array(y0, device=dev, requires_grad=True)
                    z = wp.zeros((3, n, k2), dtype=float, device=dev, requires_grad=True)
                    l = wp.zeros((3, n, n), dtype=float, device=dev, requires_grad=True)
                    tape = wp.Tape()
                    with tape:
                        wp.launch_tiled(k, dim=3, inputs=[a, y], outputs=[z, l], device=dev, block_dim=64)
                    tape.backward(grads={z: wp.array(wz, device=dev), l: wp.array(wl, device=dev)})
                    res[dev] = (z.numpy(), a.grad.numpy(), y.grad.numpy())
                for q, what in enumerate(("z", "dA", "dy")):
                    same(res["metal:0"][q], res["cpu"][q], f"{what} n={n} k={k2}", rtol=2e-4)
                art, src = adj_src(k)
                assert art.coop_chol_n == n
                assert "wp_tile_adjlsolve_coop" in src and "wp_tile_adjchol_coop" in src, n
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_cooperative_kernels_with_atomics_apply_once(self):
        # Every lane of a cooperative kernel runs the body: before r11 a
        # forward atomic_add and the tile gradient scatter of a backward
        # with tile_cholesky_inplace applied 32 times.
        snippet = _COMMON + textwrap.dedent(
            """
            n = 32

            @wp.kernel(module="unique")
            def k_atomic(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float), cnt: wp.array(dtype=float),
                         s: wp.array(dtype=float)):
                i = wp.tid()
                wp.tile_store(out[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(n, n))))
                wp.atomic_add(cnt, 0, s[i])

            @wp.kernel(module="unique")
            def k_inplace(a: wp.array3d(dtype=float), c: wp.array3d(dtype=float), out: wp.array3d(dtype=float),
                          o2: wp.array3d(dtype=float)):
                i = wp.tid()
                t = wp.tile_load(a[i], shape=(n, n))
                wp.tile_cholesky_inplace(t)
                wp.tile_store(out[i], t)
                wp.tile_store(o2[i], wp.tile_load(c[i], shape=(n, 1)))

            a0 = spd(np.random.default_rng(3), 3, n)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(a0, device=dev, requires_grad=True)
                out = wp.zeros_like(a)
                cnt = wp.zeros(1, dtype=float, device=dev, requires_grad=True)
                s = wp.array([1.0, 2.0, 3.0], dtype=float, device=dev, requires_grad=True)
                tape = wp.Tape()
                with tape:
                    wp.launch_tiled(k_atomic, dim=3, inputs=[a, out, cnt, s], device=dev, block_dim=64)
                tape.backward(grads={cnt: wp.ones(1, dtype=float, device=dev)})
                c = wp.array(np.arange(3 * n, dtype=np.float32).reshape(3, n, 1), device=dev, requires_grad=True)
                o2 = wp.zeros((3, n, 1), dtype=float, device=dev, requires_grad=True)
                out2 = wp.zeros((3, n, n), dtype=float, device=dev, requires_grad=True)
                tape2 = wp.Tape()
                with tape2:
                    wp.launch_tiled(k_inplace, dim=3, inputs=[a, c, out2, o2], device=dev, block_dim=64)
                tape2.backward(grads={o2: wp.full((3, n, 1), 2.0, dtype=float, device=dev)})
                res[dev] = (cnt.numpy(), s.grad.numpy(), out.numpy(), c.grad.numpy(), out2.numpy(), o2.numpy())
            for q, what in enumerate(("cnt", "ds", "L", "dc", "L2", "o2")):
                same(res["metal:0"][q], res["cpu"][q], what)
            assert res["metal:0"][0][0] == 6.0
            assert np.all(res["metal:0"][3] == 2.0)
            assert k_atomic._metal_artifact.coop_chol_n == n  # lane-0 atomics (r11-mblock)
            assert adj_src(k_inplace)[0].coop_chol_n == n  # replicable backward stays cooperative
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)

    def test_cooperative_atomic_min_max_results_match_cpu(self):
        # atomic min / max / and / or leave the same memory whether one lane
        # or 32 apply them, but only the first lane gets the original value
        # back: a cooperative kernel that reads the returned value stored the
        # updated one (CPU 5, Metal 3). Both stay cooperative: the atomic
        # runs on lane 0 and its result is broadcast (r11-mblock).
        snippet = _COMMON + textwrap.dedent(
            """
            n = 32

            @wp.kernel(module="unique")
            def k_used(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float), m: wp.array(dtype=float),
                       mi: wp.array(dtype=int), old: wp.array(dtype=float), oldi: wp.array(dtype=int)):
                i = wp.tid()
                t = wp.tile_load(a[i], shape=(n, n))
                o = wp.atomic_max(mi, i, 7)
                if o < 7:
                    t = wp.tile_diag_add(t, wp.tile_ones(shape=n, dtype=float))
                wp.tile_store(out[i], wp.tile_cholesky(t))
                old[i] = wp.atomic_min(m, i, 3.0)
                oldi[i] = wp.atomic_or(mi, i, 8)

            @wp.kernel(module="unique")
            def k_unused(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float), m: wp.array(dtype=float)):
                i = wp.tid()
                wp.tile_store(out[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(n, n))))
                wp.atomic_min(m, i, 3.0)

            a0 = spd(np.random.default_rng(5), 3, n)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(a0, device=dev)
                out = wp.zeros_like(a)
                m = wp.full(3, 5.0, dtype=float, device=dev)
                mi = wp.full(3, 1, dtype=int, device=dev)
                old = wp.zeros(3, dtype=float, device=dev)
                oldi = wp.zeros(3, dtype=int, device=dev)
                wp.launch_tiled(k_used, dim=3, inputs=[a, out, m, mi, old, oldi], device=dev, block_dim=64)
                out2 = wp.zeros_like(a)
                m2 = wp.full(3, 5.0, dtype=float, device=dev)
                wp.launch_tiled(k_unused, dim=3, inputs=[a, out2, m2], device=dev, block_dim=64)
                res[dev] = (out.numpy(), m.numpy(), mi.numpy(), old.numpy(), oldi.numpy(), out2.numpy(), m2.numpy())
            for q, what in enumerate(("L", "m", "mi", "old", "oldi", "L2", "m2")):
                same(res["metal:0"][q], res["cpu"][q], what)
            assert np.all(res["metal:0"][3] == 5.0) and np.all(res["metal:0"][4] == 7)
            assert k_used._metal_artifact.coop_chol_n == n
            assert k_unused._metal_artifact.coop_chol_n == n
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)

    def test_dead_cholesky_reverse_is_dropped(self):
        # Featherstone's shape: tile_diag_add has no adjoint, so the Cholesky
        # reverse feeds nothing; the backward computes neither it nor the
        # replayed factorization, and its gradients still match CPU.
        snippet = _COMMON + textwrap.dedent(
            """
            nb, nd = 3, 24

            @wp.func
            def inertia(j: wp.array2d(dtype=float), m: wp.array2d(dtype=float)):
                h = wp.tile_zeros(shape=(nd, nd), dtype=float, storage="shared")
                for b in range(nb):
                    mb = wp.tile_load(m, shape=(6, 6), offset=(b * 6, b * 6))
                    jb = wp.tile_load(j, shape=(6, nd), offset=(b * 6, 0))
                    wp.tile_matmul(wp.tile_transpose(jb), wp.tile_matmul(mb, jb), h)
                return h

            @wp.kernel(module="unique")
            def k(j: wp.array3d(dtype=float), m: wp.array3d(dtype=float), arm: wp.array(dtype=float),
                  h: wp.array3d(dtype=float), l: wp.array3d(dtype=float)):
                idx = wp.tid()
                ht = inertia(j[idx], m[idx])
                wp.tile_store(h[idx], ht)
                r = wp.tile_load(arm, shape=nd, offset=0, storage="shared")
                wp.tile_store(l[idx], wp.tile_cholesky(wp.tile_diag_add(ht, r)))

            rng = np.random.default_rng(4)
            b = 3
            j0 = rng.standard_normal((b, 6 * nb, nd)).astype(np.float32)
            m0 = np.zeros((b, 6 * nb, 6 * nb), np.float32)
            for q in range(nb):
                m0[:, q * 6:(q + 1) * 6, q * 6:(q + 1) * 6] = spd(rng, b, 6)
            wh = rng.standard_normal((b, nd, nd)).astype(np.float32)
            wl = rng.standard_normal((b, nd, nd)).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                jj = wp.array(j0, device=dev, requires_grad=True)
                mm = wp.array(m0, device=dev, requires_grad=True)
                arm = wp.full(nd, 0.1, dtype=float, device=dev, requires_grad=True)
                h = wp.zeros((b, nd, nd), dtype=float, device=dev, requires_grad=True)
                l = wp.zeros((b, nd, nd), dtype=float, device=dev, requires_grad=True)
                tape = wp.Tape()
                with tape:
                    wp.launch_tiled(k, dim=b, inputs=[jj, mm, arm], outputs=[h, l], device=dev, block_dim=64)
                tape.backward(grads={h: wp.array(wh, device=dev), l: wp.array(wl, device=dev)})
                res[dev] = (h.numpy(), l.numpy(), jj.grad.numpy(), mm.grad.numpy(), arm.grad.numpy(),
                            l.grad.numpy())
            for q, what in enumerate(("H", "L", "dJ", "dM", "darm", "dL consumed")):
                same(res["metal:0"][q], res["cpu"][q], what, rtol=2e-4)
            _art, src = adj_src(k)
            assert "adjchol" not in src and "_cholesky" not in src
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)


if __name__ == "__main__":
    unittest.main(verbosity=2)
