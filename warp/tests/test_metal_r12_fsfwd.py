# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: threadgroup-resident tiles for gemm-shaped cooperative forward kernels.

In a cooperative (tile_cholesky, 32-lane) forward kernel, tiles produced by
``tile_zeros`` / ``tile_load`` / ``tile_matmul`` / ``tile_diag_add`` and
consumed by ``tile_matmul`` / ``tile_store`` / ``tile_cholesky`` live once in
threadgroup memory and those ops run lane-parallel instead of being replayed
by every lane (Newton Featherstone's ``eval_dense_gemm_and_cholesky_tile``).
Factorizations above N = 64 no longer reserve a by-value scratch when the
factor is resident. Each test compares with CPU and, bitwise, with the
replicated private model (``wp.config.metal_threadgroup_tiles = False``), in a
subprocess, and checks which lowering the artifact used.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native

_COMMON = textwrap.dedent(
    """
    import numpy as np

    def same(a, b, what, rtol=1e-4):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=what + " (NaN pattern)")
        np.testing.assert_array_equal(np.isinf(a), np.isinf(b), err_msg=what + " (inf pattern)")
        f = np.isfinite(b)
        scale = max(1.0, float(np.abs(b[f]).max())) if f.any() else 1.0
        np.testing.assert_allclose(a[f], b[f], rtol=rtol, atol=rtol * scale, err_msg=what)

    def bitwise(a, b, what):
        a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
        assert np.array_equal(a.view(np.int32), b.view(np.int32)), (what, int((a.view(np.int32) != b.view(np.int32)).sum()))

    def run(factory, inputs, out_shapes, b, block_dim=64, priv=True):
        # CPU, Metal (resident), Metal with threadgroup tiles off (private model;
        # ``priv=False`` where Apple's compiler cannot build that one).
        res, srcs = {}, {}
        models = (("cpu", True), ("metal:0", True)) + ((("metal:0", False),) if priv else ())
        for dev, tg in models:
            wp.config.metal_threadgroup_tiles = tg
            # A distinct constant per model: an identical module would reuse the
            # artifact compiled under the other setting.
            k = factory(0 if tg else 1)
            ins = [wp.array(x, device=dev) for x in inputs]
            outs = [wp.zeros(s, dtype=float, device=dev) for s in out_shapes]
            wp.launch_tiled(k, dim=b, inputs=ins, outputs=outs, device=dev, block_dim=block_dim)
            key = dev if dev == "cpu" else ("res" if tg else "priv")
            res[key] = [o.numpy() for o in outs]
            if dev != "cpu":
                srcs[key] = k._metal_artifact.source + (k._metal_artifact.header or "")
        wp.config.metal_threadgroup_tiles = True
        for q in range(len(out_shapes)):
            same(res["res"][q], res["cpu"][q], f"out{q} vs cpu", rtol=2e-4)
            if priv:
                bitwise(res["res"][q], res["priv"][q], f"out{q} resident vs private")
        if priv:
            assert "wp_tile_smem_arena" not in srcs["priv"]
        return res, srcs

    def fs_factory(nb, nd):
        def f(tag=0):
            @wp.func
            def inertia(j: wp.array2d(dtype=float), m: wp.array2d(dtype=float)):
                h = wp.tile_zeros(shape=(nd, nd), dtype=float, storage="shared")
                for b in range(nb):
                    mb = wp.tile_load(m, shape=(6, 6), offset=(b * 6, b * 6))
                    jb = wp.tile_load(j, shape=(6, nd), offset=(b * 6, 0))
                    wp.tile_matmul(wp.tile_transpose(jb), wp.tile_matmul(mb, jb), h)
                return h

            @wp.kernel(module="unique")
            def fsk(j: wp.array3d(dtype=float), m: wp.array3d(dtype=float), arm: wp.array(dtype=float),
                    h: wp.array3d(dtype=float), l: wp.array3d(dtype=float)):
                idx = wp.tid()
                _variant = tag
                ht = inertia(j[idx], m[idx])
                wp.tile_store(h[idx], ht)
                r = wp.tile_load(arm, shape=nd, offset=0, storage="shared")
                wp.tile_store(l[idx], wp.tile_cholesky(wp.tile_diag_add(ht, r)))
            return fsk
        return f

    def fs_inputs(rng, b, nb, nd):
        j0 = rng.standard_normal((b, 6 * nb, nd)).astype(np.float32)
        m0 = np.zeros((b, 6 * nb, 6 * nb), np.float32)
        for q in range(nb):
            g = rng.standard_normal((b, 6, 6)).astype(np.float32)
            m0[:, q * 6:(q + 1) * 6, q * 6:(q + 1) * 6] = g @ g.transpose(0, 2, 1) + np.eye(6, dtype=np.float32)
        return [j0, m0, rng.uniform(0.01, 0.2, nd).astype(np.float32)]
    """
)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR12FeatherstoneForward(unittest.TestCase):
    def test_featherstone_gemm_cholesky_resident(self):
        # nb <= 16 unrolls the body loop (one slot per body, reused across
        # bodies), nb = 20 keeps a runtime loop; nd = 80 / 88 exceed the old
        # N^2 scratch + resident budget; at 88 the per-body tiles stay private.
        # The private model of the two large ones crashes Apple's compiler
        # (XPC_ERROR_CONNECTION_INTERRUPTED), so they compare with CPU only.
        snippet = _COMMON + textwrap.dedent(
            """
            for nb, nd in ((4, 24), (10, 36), (16, 48), (20, 48), (14, 80), (15, 88)):
                rng = np.random.default_rng(nb * 100 + nd)
                b = 3
                res, srcs = run(fs_factory(nb, nd), fs_inputs(rng, b, nb, nd), [(b, nd, nd), (b, nd, nd)], b, priv=nd < 80)
                src = srcs["res"]
                assert "wp_tile_matmulres_" in src and f"wp_tile_{nd}x{nd}_float_cholesky_smem(" in src, (nb, nd)
                assert "wp_tile_chol_smem" not in src, (nb, nd)
                if nd < 88:
                    assert "wp_tile_matmulres_ss_ta_" in src, (nb, nd)
            """
        )
        _run_with_metal_native(self, snippet, timeout=1500)

    def test_featherstone_small_articulations_cooperative(self):
        # Below the cooperative Cholesky range (N < 24) a kernel with a
        # tile_matmul becomes cooperative for the resident gemm; the factor
        # is resident too, with the serial helper's arithmetic (multiply by
        # 1 / ljj), so results are bitwise the serial model's. A small
        # Cholesky without a gemm stays serial.
        snippet = _COMMON + textwrap.dedent(
            """
            for nb, nd in ((3, 8), (2, 16), (9, 14), (20, 12), (4, 23)):
                rng = np.random.default_rng(nb * 100 + nd)
                b = 3
                res, srcs = run(fs_factory(nb, nd), fs_inputs(rng, b, nb, nd), [(b, nd, nd), (b, nd, nd)], b)
                src = srcs["res"]
                assert "wp_tile_matmulres_" in src, (nb, nd)
                assert f"wp_tile_{nd}x{nd}_float_cholesky_inplace_smem(" in src, (nb, nd)
                assert "_coop_lane" not in srcs["priv"], (nb, nd)

            @wp.kernel(module="unique")
            def k_chol(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
                i = wp.tid()
                wp.tile_store(out[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(16, 16))))

            a0 = np.tile(np.eye(16, dtype=np.float32) * 4.0, (2, 1, 1))
            a = wp.array(a0, device="metal:0")
            out = wp.zeros_like(a)
            wp.launch_tiled(k_chol, dim=2, inputs=[a], outputs=[out], device="metal:0", block_dim=64)
            np.testing.assert_allclose(out.numpy(), a0 / 2.0)
            assert k_chol._metal_artifact.coop_chol_n == 0

            # Newton IK LM shape: the factor feeds tile_cholesky_solve (private),
            # so the kernel stays serial.
            @wp.kernel(module="unique")
            def k_ik(jac: wp.array3d(dtype=float), res: wp.array3d(dtype=float), out: wp.array2d(dtype=float)):
                row = wp.tid()
                J = wp.tile_load(jac[row], shape=(6, 7))
                Jt = wp.tile_transpose(J)
                JtJ = wp.tile_zeros(shape=(7, 7), dtype=float)
                wp.tile_matmul(Jt, J, JtJ)
                A = wp.tile_diag_add(JtJ, wp.tile_ones(shape=(7,), dtype=float))
                g = wp.tile_zeros(shape=(7, 1), dtype=float)
                wp.tile_matmul(Jt, wp.tile_load(res[row], shape=(6, 1)), g)
                L = wp.tile_cholesky(A)
                wp.tile_store(out[row], wp.tile_cholesky_solve(L, wp.tile_reshape(g, shape=(7,))))

            rng = np.random.default_rng(5)
            ins = [rng.standard_normal((4, 6, 7)).astype(np.float32), rng.standard_normal((4, 6, 1)).astype(np.float32)]
            o = {}
            for dev in ("cpu", "metal:0"):
                out = wp.zeros((4, 7), dtype=float, device=dev)
                wp.launch_tiled(k_ik, dim=4, inputs=[wp.array(x, device=dev) for x in ins], outputs=[out],
                                device=dev, block_dim=64)
                o[dev] = out.numpy()
            same(o["metal:0"], o["cpu"], "ik")
            assert k_ik._metal_artifact.coop_chol_n == 0
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_small_articulations_with_atomics_stay_serial(self):
        # A small-N gemm + Cholesky kernel with atomics keeps the serial model:
        # once r11-silent is merged a serial tile kernel launched with an
        # explicit lane dim runs every lane (its atomics per lane, as CPU),
        # which a cooperative kernel cannot do (it raises). Widening it would
        # break such launches; idempotent atomic_max is replicable on its own
        # and was widened before this check.
        snippet = _COMMON + textwrap.dedent(
            """
            n = 8
            for op in ("add", "max"):
                @wp.kernel(module="unique")
                def k(j: wp.array3d(dtype=float), h: wp.array3d(dtype=float), l: wp.array3d(dtype=float),
                      acc: wp.array(dtype=float)):
                    i = wp.tid()
                    J = wp.tile_load(j[i], shape=(6, n))
                    H = wp.tile_zeros(shape=(n, n), dtype=float)
                    wp.tile_matmul(wp.tile_transpose(J), J, H)
                    wp.tile_store(h[i], H)
                    wp.tile_store(l[i], wp.tile_cholesky(wp.tile_diag_add(H, wp.tile_ones(shape=n, dtype=float))))
                    if wp.static(op == "add"):
                        wp.atomic_add(acc, 0, 1.0)
                    else:
                        wp.atomic_max(acc, 0, float(i))

                rng = np.random.default_rng(11)
                j0 = rng.standard_normal((4, 6, n)).astype(np.float32)
                o = {}
                for dev in ("cpu", "metal:0"):
                    outs = [wp.zeros((4, n, n), dtype=float, device=dev) for _ in range(2)]
                    acc = wp.zeros(1, dtype=float, device=dev)
                    wp.launch_tiled(k, dim=4, inputs=[wp.array(j0, device=dev)], outputs=outs + [acc],
                                    device=dev, block_dim=64)
                    o[dev] = [x.numpy() for x in outs] + [acc.numpy()]
                for q in range(3):
                    same(o["metal:0"][q], o["cpu"][q], f"{op} out{q}")
                assert k._metal_artifact.coop_chol_n == 0, op
                assert "wp_tile_matmulres_" not in k._metal_artifact.source, op
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_large_cholesky_resident_without_scratch(self):
        # load -> cholesky -> store above N = 64: the factor is resident (it
        # was by-value through the N^2 scratch before, ~20-35x slower).
        snippet = _COMMON + textwrap.dedent(
            """
            def chol_factory(n):
                def f(tag=0):
                    @wp.kernel(module="unique")
                    def k(a: wp.array3d(dtype=float), out: wp.array3d(dtype=float)):
                        i = wp.tid()
                        _variant = tag
                        wp.tile_store(out[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(n, n))))
                    return k
                return f

            for n in (72, 80, 88):
                rng = np.random.default_rng(n)
                g = rng.standard_normal((3, n, n))
                a0 = (g @ g.transpose(0, 2, 1) / n + np.eye(n)).astype(np.float32)
                a0[1] -= 3.0 * np.eye(n, dtype=np.float32)  # not SPD: NaN pattern as CPU
                res, srcs = run(chol_factory(n), [a0], [(3, n, n)], 3)
                assert f"wp_tile_{n}x{n}_float_cholesky_smem(" in srcs["res"], n
                assert "wp_tile_chol_smem" not in srcs["res"], n
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_resident_gemm_variants(self):
        # Shapes the planner must get right: a fresh product (``beta = 0``)
        # that is factored, a transposed B operand, ``tile_ones``, a
        # diag_add source that is still read afterwards (no in-place alias),
        # an accumulator in a runtime loop, and a tile used by an op the
        # resident path does not support (stays private).
        snippet = _COMMON + textwrap.dedent(
            """
            n, kd = 32, 8

            def f_fresh(tag=0):
                @wp.kernel(module="unique")
                def k(a: wp.array3d(dtype=float), d: wp.array2d(dtype=float),
                      h: wp.array3d(dtype=float), l: wp.array3d(dtype=float)):
                    i = wp.tid()
                    _variant = tag
                    at = wp.tile_load(a[i], shape=(kd, n))
                    hh = wp.tile_matmul(wp.tile_transpose(at), at)
                    lt = wp.tile_cholesky(wp.tile_diag_add(hh, wp.tile_load(d[i], shape=n)))
                    wp.tile_store(l[i], lt)
                    wp.tile_store(h[i], hh)
                return k

            def f_transb(tag=0):
                @wp.kernel(module="unique")
                def k(a: wp.array3d(dtype=float), bt: wp.array3d(dtype=float), d: wp.array2d(dtype=float),
                      h: wp.array3d(dtype=float), l: wp.array3d(dtype=float)):
                    i = wp.tid()
                    _variant = tag
                    acc = wp.tile_ones(shape=(n, n), dtype=float)
                    for r in range(3):
                        x = wp.tile_load(a[i], shape=(n, kd), offset=(0, r * kd))
                        y = wp.tile_load(bt[i], shape=(n, kd), offset=(0, r * kd))
                        wp.tile_matmul(x, wp.tile_transpose(y), acc)
                    wp.tile_store(h[i], acc)
                    lt = wp.tile_cholesky(wp.tile_diag_add(acc, wp.tile_load(d[i], shape=n)))
                    wp.tile_store(l[i], lt)
                return k

            def f_dyn(tag=0):
                @wp.kernel(module="unique")
                def k(a: wp.array3d(dtype=float), cnt: wp.array(dtype=int), d: wp.array2d(dtype=float),
                      h: wp.array3d(dtype=float), l: wp.array3d(dtype=float)):
                    i = wp.tid()
                    _variant = tag
                    acc = wp.tile_zeros(shape=(n, n), dtype=float)
                    for r in range(cnt[i]):
                        x = wp.tile_load(a[i], shape=(kd, n), offset=(r * kd, 0))
                        wp.tile_matmul(wp.tile_transpose(x), x, acc)
                    lt = wp.tile_cholesky(wp.tile_diag_add(acc, wp.tile_load(d[i], shape=n)))
                    wp.tile_store(l[i], lt)
                    wp.tile_store(h[i], wp.tile_map(wp.mul, acc, acc))
                return k

            rng = np.random.default_rng(7)
            b = 3
            a0 = rng.standard_normal((b, kd * 4, n)).astype(np.float32)
            d0 = rng.uniform(0.5, 1.0, (b, n)).astype(np.float32)
            res, srcs = run(f_fresh, [a0, d0], [(b, n, n), (b, n, n)], b)
            assert "wp_tile_matmulres_" in srcs["res"]

            g0 = rng.standard_normal((b, n, 3 * kd)).astype(np.float32)
            res, srcs = run(f_transb, [g0, g0, d0 + n], [(b, n, n), (b, n, n)], b)
            assert "wp_tile_matmulres_ss_tb_" in srcs["res"]

            cnt = np.array([4, 2, 3], np.int32)
            res, srcs = run(f_dyn, [a0, cnt, d0], [(b, n, n), (b, n, n)], b)
            # acc feeds tile_map: it and the products into it stay private.
            assert "wp_tile_matmulres_" not in srcs["res"]
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_featherstone_backward_unchanged(self):
        # The reverse replays the forward privately; gradients match CPU.
        snippet = _COMMON + textwrap.dedent(
            """
            for nb, nd in ((4, 24), (3, 8)):
                rng = np.random.default_rng(1)
                ins = fs_inputs(rng, 2, nb, nd)
                k = fs_factory(nb, nd)()
                res = {}
                for dev in ("cpu", "metal:0"):
                    arrs = [wp.array(x, device=dev, requires_grad=True) for x in ins]
                    h = wp.zeros((2, nd, nd), dtype=float, device=dev, requires_grad=True)
                    l = wp.zeros((2, nd, nd), dtype=float, device=dev, requires_grad=True)
                    tape = wp.Tape()
                    with tape:
                        wp.launch_tiled(k, dim=2, inputs=arrs, outputs=[h, l], device=dev, block_dim=64)
                    tape.backward(grads={h: wp.ones_like(h), l: wp.ones_like(l)})
                    res[dev] = [h.numpy(), l.numpy(), arrs[0].grad.numpy(), arrs[1].grad.numpy()]
                for q, what in enumerate(("H", "L", "dJ", "dM")):
                    same(res["metal:0"][q], res["cpu"][q], what, rtol=2e-4)
                assert "wp_tile_matmulres_" in k._metal_artifact.source
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)


if __name__ == "__main__":
    unittest.main(verbosity=2)
