# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal parity with the CPU for behaviour Warp 1.20.0 changed after 1.19.0.

Each test runs the same code on ``cpu`` and ``metal:0`` in a subprocess and
compares the results with each other and with expected values. They cover
the IR forms Warp 1.20 emits (structured ``else``, guard snapshots, wide
loads, ``fixedarray_zeros``/``fixedarray_empty``, ``wp.value``) and the
upstream fixes ported to the Metal backend.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalUpstream1200(unittest.TestCase):
    def test_if_else_guard_reassigned_in_loops_matches_cpu(self):
        # GH-2156: a dynamic loop in a branch overwrites the named guard. Warp 1.20
        # snapshots the guard; Metal keeps paired ifs on that snapshot. Values,
        # flags and gradients for both branches, for and while loops, plus an
        # array guard (``if b:`` with b None or bound) and a comparison guard.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k_while(x: wp.array[float], out: wp.array[float], flags: wp.array[int], initial: int, n: int):
                i = wp.tid()
                flag = int(initial)
                j = int(0)
                if flag:
                    while j < n:
                        flag = int(0)
                        j += 1
                    result = 2.0 * x[i]
                else:
                    while j < n:
                        flag = int(1)
                        j += 1
                    result = 3.0 * x[i]
                out[i] = result
                flags[i] = flag

            @wp.kernel(module="unique")
            def k_for(x: wp.array[float], b: wp.array[float], out: wp.array[float], n: int):
                i = wp.tid()
                flag = x[i] > 1.5
                v = x[i]
                if flag:
                    for _ in range(n):
                        flag = not flag
                        v = v * 2.0
                else:
                    v = v + 100.0
                if b:
                    v = v * b[i]
                else:
                    v = v - 1.0
                w = v if v > 10.0 else -v
                out[i] = w

            for initial in (-2, 0, 1):
                for n in (0, 1, 3):
                    res = {}
                    for dev in ("cpu", "metal:0"):
                        x = wp.array([1.0, 2.0], dtype=float, device=dev, requires_grad=True)
                        out = wp.zeros(2, dtype=float, device=dev, requires_grad=True)
                        flags = wp.zeros(2, dtype=int, device=dev)
                        with wp.Tape() as tape:
                            wp.launch(k_while, dim=2, inputs=[x, out, flags, initial, n], device=dev)
                        tape.backward(grads={out: wp.ones(2, dtype=float, device=dev)})
                        res[dev] = (out.numpy(), flags.numpy(), x.grad.numpy())
                    scale = 2.0 if initial else 3.0
                    np.testing.assert_array_equal(res["cpu"][0], [scale, 2.0 * scale])
                    np.testing.assert_array_equal(res["cpu"][2], [scale, scale])
                    for a, b in zip(res["cpu"], res["metal:0"]):
                        np.testing.assert_array_equal(b, a)

            xs = np.array([0.5, 2.0, 3.0, 1.0], dtype=np.float32)
            for n in (0, 1, 2):
                res = {}
                for dev in ("cpu", "metal:0"):
                    x = wp.array(xs, dtype=float, device=dev, requires_grad=True)
                    bb = wp.array(np.full(4, 3.0, np.float32), dtype=float, device=dev)
                    outs = []
                    for b in (None, bb):
                        out = wp.zeros(4, dtype=float, device=dev, requires_grad=True)
                        with wp.Tape() as tape:
                            wp.launch(k_for, dim=4, inputs=[x, b, out, n], device=dev)
                        tape.backward(grads={out: wp.ones(4, dtype=float, device=dev)})
                        outs += [out.numpy(), x.grad.numpy().copy()]
                        tape.zero()
                    res[dev] = outs
                for a, b in zip(res["cpu"], res["metal:0"]):
                    np.testing.assert_array_equal(b, a)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_fixed_arrays_zeros_and_empty_match_cpu(self):
        # Warp 1.20 emits wp.zeros() as fixedarray_zeros and adds wp.empty()
        # (fixedarray_empty); both are lowered to Metal thread-local storage.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k(x: wp.array[float], out: wp.array[float]):
                i = wp.tid()
                z = wp.zeros(4, dtype=float)
                e = wp.empty(4, dtype=float)
                for j in range(4):
                    e[j] = x[i] * float(j + 1)
                for j in range(4):
                    z[j] = z[j] + x[i] * float(j)
                s = float(0.0)
                for j in range(4):
                    s += z[j] + e[j]
                out[i] = s

            # multi-dimensional wp.empty (forward; Metal has no reverse mode through 2-D locals)
            @wp.kernel(enable_backward=False, module="unique")
            def k2(x: wp.array[float], out: wp.array[float]):
                i = wp.tid()
                e = wp.empty(shape=(2, 3), dtype=wp.vec2)
                for r in range(2):
                    for c in range(3):
                        e[r, c] = wp.vec2(x[i] * float(r), float(c))
                s = float(0.0)
                for r in range(2):
                    for c in range(3):
                        s += e[r, c][0] + e[r, c][1]
                out[i] = s

            res = {}
            for dev in ("cpu", "metal:0"):
                x = wp.array(np.arange(1, 9, dtype=np.float32), dtype=float, device=dev, requires_grad=True)
                out = wp.zeros(8, dtype=float, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(k, dim=8, inputs=[x, out], device=dev)
                tape.backward(grads={out: wp.ones(8, dtype=float, device=dev)})
                out2 = wp.zeros(8, dtype=float, device=dev)
                wp.launch(k2, dim=8, inputs=[x, out2], device=dev)
                res[dev] = (out.numpy(), x.grad.numpy(), out2.numpy())
            np.testing.assert_array_equal(res["cpu"][0], np.arange(1, 9) * 16.0)
            np.testing.assert_array_equal(res["cpu"][1], np.full(8, 16.0))
            np.testing.assert_array_equal(res["cpu"][2], np.arange(1, 9) * 3.0 + 6.0)
            for a, b in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(b, a)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_svd2_scaled_orthogonal_and_extreme_inputs_match_cpu(self):
        # GH-1734: repeated singular values (scaled rotations / reflections),
        # rank-deficient inputs, tiny and huge entries, and the zero matrix.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k(a: wp.array[wp.mat22], u: wp.array[wp.mat22], s: wp.array[wp.vec2], v: wp.array[wp.mat22]):
                i = wp.tid()
                U = wp.mat22()
                S = wp.vec2()
                V = wp.mat22()
                wp.svd2(a[i], U, S, V)
                u[i] = U
                s[i] = S
                v[i] = V

            c, sn = np.cos(0.7), np.sin(0.7)
            rot = np.array([[c, -sn], [sn, c]])
            refl = np.array([[c, sn], [sn, -c]])
            mats = [3.0 * rot, 2.5 * refl, -1.5 * np.eye(2), np.zeros((2, 2)),
                    np.array([[1.0, 2.0], [2.0, 4.0]]), np.array([[1e-25, 2e-25], [3e-25, -1e-25]]),
                    np.array([[1e20, 3e19], [-2e19, 5e19]]), np.array([[4.0, 1.0], [0.5, 3.0]])]
            A = np.array(mats, dtype=np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(A, dtype=wp.mat22, device=dev)
                u = wp.zeros(len(A), dtype=wp.mat22, device=dev)
                s = wp.zeros(len(A), dtype=wp.vec2, device=dev)
                v = wp.zeros(len(A), dtype=wp.mat22, device=dev)
                wp.launch(k, dim=len(A), inputs=[a, u, s, v], device=dev)
                res[dev] = (u.numpy(), s.numpy(), v.numpy())
            for i, m in enumerate(A):
                U, S, V = (r[i] for r in res["metal:0"])
                assert np.all(np.isfinite(S)) and np.all(S >= 0.0), (i, S)
                rec = U @ np.diag(S) @ V.T
                scale = max(np.abs(m).max(), 1e-30)
                np.testing.assert_allclose(rec / scale, m / scale, atol=2e-5, err_msg=str(i))
            # singular values everywhere; the factors only where they are unique (the
            # first three inputs have repeated singular values: any rotation pair works)
            np.testing.assert_allclose(res["metal:0"][1], res["cpu"][1], rtol=2e-5, atol=1e-30)
            for a, b in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_allclose(b[3:], a[3:], rtol=2e-5, atol=1e-30)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_new_tile_factorizations_fail_loudly(self):
        # tile_lu / tile_ldlt have no Metal lowering and must raise.
        # tile_cholesky_inplace matches CPU with zero_opposite=True and, since
        # r16, with zero_opposite=False (see test_metal_r16_v4gaps).
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            N = 4

            @wp.kernel(module="unique")
            def k_keep(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(N, N))
                wp.tile_cholesky_inplace(t, fill_mode="lower", zero_opposite=False)
                wp.tile_store(out, t)

            @wp.kernel(module="unique")
            def k_zero(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(N, N))
                wp.tile_cholesky_inplace(t, fill_mode="lower", zero_opposite=True)
                wp.tile_store(out, t)

            @wp.kernel(module="unique")
            def k_lu(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(N, N))
                lu, piv, info = wp.tile_lu(t)
                wp.tile_store(out, lu)

            @wp.kernel(module="unique")
            def k_ldlt(a: wp.array2d[float], out: wp.array2d[float]):
                t = wp.tile_load(a, shape=(N, N))
                ld, piv, info = wp.tile_ldlt(t)
                wp.tile_store(out, ld)

            M = np.array([[4, 1, 0, 0], [1, 3, 1, 0], [0, 1, 2, 0.5], [0, 0, 0.5, 1]], dtype=np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                a = wp.array(M, dtype=float, device=dev)
                out = wp.zeros((N, N), dtype=float, device=dev)
                wp.launch_tiled(k_zero, dim=[1], inputs=[a, out], block_dim=32, device=dev)
                out2 = wp.zeros((N, N), dtype=float, device=dev)
                wp.launch_tiled(k_keep, dim=[1], inputs=[a, out2], block_dim=32, device=dev)
                res[dev] = (out.numpy(), out2.numpy())
            np.testing.assert_allclose(res["metal:0"][0], res["cpu"][0], rtol=1e-6)
            np.testing.assert_allclose(res["metal:0"][1], res["cpu"][1], rtol=1e-6)
            assert np.triu(res["cpu"][1], 1).any() and not np.triu(res["cpu"][0], 1).any()
            for k in (k_lu, k_ldlt):
                a = wp.array(M, dtype=float, device="metal:0")
                out = wp.zeros((N, N), dtype=float, device="metal:0")
                try:
                    wp.launch_tiled(k, dim=[1], inputs=[a, out], block_dim=32, device="metal:0")
                    wp.synchronize_device("metal:0")
                except MetalCodegenError:
                    continue
                raise AssertionError(f"{k.key} should raise MetalCodegenError")
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_host_uploads_and_indexed_fills_respect_capture(self):
        # wp.array(host data) takes a direct memcpy since Warp 1.20; on Metal it
        # must stay a warp.copy() (ordered, rejected inside a capture). An
        # indexedarray fill_() ran once at record time and never replayed.
        snippet = textwrap.dedent(
            """
            import numpy as np

            dev = "metal:0"
            arr = wp.zeros(8, dtype=wp.int32, device=dev)
            idx = wp.array([0, 2, 4, 6], dtype=wp.int32, device=dev)
            ind = wp.indexedarray(arr, [idx])
            ind.fill_(7)
            np.testing.assert_array_equal(arr.numpy(), [7, 0, 7, 0, 7, 0, 7, 0])

            for op in ("upload", "indexed_fill"):
                with wp.ScopedDevice(dev):
                    wp.capture_begin()
                    try:
                        try:
                            if op == "upload":
                                wp.array(np.arange(4, dtype=np.float32), device=dev)
                            else:
                                ind.fill_(42)
                            raise AssertionError(f"{op}: expected RuntimeError inside a Metal capture")
                        except RuntimeError as e:
                            assert "capture" in str(e), e
                    finally:
                        wp.capture_end()
            np.testing.assert_array_equal(arr.numpy(), [7, 0, 7, 0, 7, 0, 7, 0])

            # an upload right after queued GPU work that reuses freed storage
            @wp.kernel(module="unique")
            def fill(a: wp.array[float], v: float):
                a[wp.tid()] = v

            for _ in range(5):
                tmp = wp.empty(1 << 16, dtype=float, device=dev)
                wp.launch(fill, dim=tmp.size, inputs=[tmp, 3.0], device=dev)
                del tmp
                up = wp.array(np.arange(1 << 16, dtype=np.float32), device=dev)
                np.testing.assert_array_equal(up.numpy(), np.arange(1 << 16, dtype=np.float32))
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_strided_reductions_and_batched_dot_match_cpu(self):
        # GH-2108: array_sum/array_inner of a strided view with axis=None (host
        # and device paths); batched TiledDot (Warp 1.20 segmented reduction).
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.optim.linear import TiledDot

            rng = np.random.default_rng(3)
            for rows in (64, 30000):
                A = rng.random((rows, 8)).astype(np.float32)
                ref_s = A[:, 1:3].astype(np.float64).sum()
                ref_i = (A[:, 1:3].astype(np.float64) * A[:, 4:6]).sum()
                for dev in ("cpu", "metal:0"):
                    a = wp.array(A, dtype=float, device=dev)
                    s = float(wp.utils.array_sum(a[:, 1:3]))
                    ip = float(wp.utils.array_inner(a[:, 1:3], a[:, 4:6]))
                    np.testing.assert_allclose(s, ref_s, rtol=1e-5, err_msg=f"{dev} {rows}")
                    np.testing.assert_allclose(ip, ref_i, rtol=1e-5, err_msg=f"{dev} {rows}")

            for length, sizes in ((5000, [1666, 3334]), (1 << 18, [1 << 18]), (70000, [3, 50000, 19997])):
                vals = np.abs(rng.standard_normal(length)).astype(np.float32)
                res = {}
                for name in ("cpu", "metal:0"):
                    dev = wp.get_device(name)
                    offs = wp.array(np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32), device=dev)
                    a = wp.array(vals, device=dev)
                    d = TiledDot(length, wp.float32, device=dev, batch_offsets=offs)
                    d.compute(a, a)
                    res[name] = d.col().numpy()[: len(sizes)].copy()
                np.testing.assert_array_equal(res["metal:0"], res["cpu"])
                ref = [np.dot(v.astype(np.float64), v.astype(np.float64))
                       for v in np.split(vals, np.cumsum(sizes)[:-1])]
                np.testing.assert_allclose(res["metal:0"], ref, rtol=1e-5)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_half_norms_value_and_float_cas_match_cpu(self):
        # GH-2244/2330/2332: float16 length/normalize/atan/atan2 (and their
        # adjoints) in float32; wp.value(); GH-2236 bitwise float atomic_cas.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k(v: wp.array[wp.vec3h], q: wp.array[wp.vec4h], s: wp.array[wp.float16],
                  units: wp.array[wp.vec3h], lens: wp.array[wp.float16], ang: wp.array[wp.float16]):
                i = wp.tid()
                units[i] = wp.normalize(v[i])
                lens[i] = wp.length(v[i]) + wp.length(q[i])
                ang[i] = wp.atan2(s[i], s[i] * wp.float16(2.0)) + wp.atan(s[i])

            @wp.kernel(module="unique")
            def k_value(x: wp.array[float], y: wp.array[float]):
                i = wp.tid()
                y[i] = wp.value(x[i]) * wp.value(x[i])

            @wp.kernel(module="unique")
            def k_cas(arr: wp.array[float], cmp: wp.array[float], old: wp.array[float]):
                i = wp.tid()
                old[i] = wp.atomic_cas(arr, i, cmp[i], 2.0)

            res = {}
            for dev in ("cpu", "metal:0"):
                v = wp.array([[60000.0, 60000.0, 0.0], [2.0**-10, 2.0**-10, 0.0], [300.0, -400.0, 0.0]],
                             dtype=wp.vec3h, device=dev, requires_grad=True)
                q = wp.array([[2.0**-16, 0.0, 0.0, 0.0], [300.0, 0.0, 400.0, 0.0], [1.0, 1.0, 1.0, 1.0]],
                             dtype=wp.vec4h, device=dev, requires_grad=True)
                s = wp.array([2.0**-9, 200.0, -0.5], dtype=wp.float16, device=dev, requires_grad=True)
                units = wp.zeros(3, dtype=wp.vec3h, device=dev, requires_grad=True)
                lens = wp.zeros(3, dtype=wp.float16, device=dev, requires_grad=True)
                ang = wp.zeros(3, dtype=wp.float16, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(k, dim=3, inputs=[v, q, s], outputs=[units, lens, ang], device=dev)
                tape.backward(grads={units: wp.array([[1.0, 0.0, 0.0]] * 3, dtype=wp.vec3h, device=dev),
                                     lens: wp.ones(3, dtype=wp.float16, device=dev),
                                     ang: wp.ones(3, dtype=wp.float16, device=dev)})
                out = [units.numpy(), lens.numpy(), ang.numpy(), v.grad.numpy(), q.grad.numpy(), s.grad.numpy()]
                # the long vector's float16 length overflows (inf); its unit vector and gradient do not
                assert np.all(np.isfinite(out[0].astype(np.float32))) and np.all(np.isfinite(out[3].astype(np.float32)))
                assert np.all(np.isfinite(out[4].astype(np.float32))), out[4]

                x = wp.array([1.5, -2.0], dtype=float, device=dev, requires_grad=True)
                y = wp.zeros(2, dtype=float, device=dev, requires_grad=True)
                with wp.Tape() as tape:
                    wp.launch(k_value, dim=2, inputs=[x, y], device=dev)
                tape.backward(grads={y: wp.ones(2, dtype=float, device=dev)})
                out += [y.numpy(), x.grad.numpy()]

                bits = np.array([0x00000000, 0x80000000, 0x7FC00001, 0x7FC00001, 0x3F800000], dtype=np.uint32)
                cmp_bits = np.array([0x80000000, 0x00000000, 0x7FC00001, 0x7FC00002, 0x3F800000], dtype=np.uint32)
                arr = wp.array(bits.view(np.float32), dtype=float, device=dev)
                cmp = wp.array(cmp_bits.view(np.float32), dtype=float, device=dev)
                old = wp.zeros(5, dtype=float, device=dev)
                wp.launch(k_cas, dim=5, inputs=[arr, cmp, old], device=dev)
                out += [arr.numpy().view(np.uint32), old.numpy().view(np.uint32)]
                res[dev] = out
            np.testing.assert_array_equal(res["cpu"][-2], [0, 0x80000000, 0x40000000, 0x7FC00001, 0x40000000])
            np.testing.assert_array_equal(res["cpu"][-1], bits)
            # float16: same up to one rounding of the float32 intermediate
            for a, b in zip(res["cpu"][:6], res["metal:0"][:6]):
                np.testing.assert_allclose(b.astype(np.float32), a.astype(np.float32), rtol=2e-3, atol=1e-7)
            for a, b in zip(res["cpu"][6:], res["metal:0"][6:]):
                np.testing.assert_array_equal(b, a)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_tape_callsite_and_custom_replay_match_cpu(self):
        # The tape records the user call site (Warp 1.20 skips the
        # __warp_function__ dispatch frames); wp.func_replay overrides now also
        # replay functions with one or several return values (GH-2056).
        snippet = textwrap.dedent(
            """
            import sys
            import numpy as np

            @wp.func
            def two(x: float):
                return x * 2.0, x * x

            @wp.func_replay(two)
            def replay_two(x: float):
                return x * 3.0, x * x * 2.0

            @wp.func
            def one(x: float):
                return x * 2.0

            @wp.func_replay(one)
            def replay_one(x: float):
                return x * 5.0

            @wp.kernel(module="unique")
            def k(x: wp.array[float], y: wp.array[float]):
                tid = wp.tid()
                a, b = two(x[tid])
                c = one(x[tid])
                y[tid] = a * b * x[tid] + c * x[tid]

            res = {}
            for dev in ("cpu", "metal:0"):
                x = wp.array([1.0, 2.0, 3.0], dtype=float, requires_grad=True, device=dev)
                y = wp.zeros(3, dtype=float, requires_grad=True, device=dev)
                tape = wp.Tape()
                with tape:
                    line = sys._getframe().f_lineno + 1
                    wp.launch(k, 3, inputs=[x, y], device=dev)
                caller = tape.launches[0][7]["caller"]
                assert caller["lineno"] == line and caller["func"] == "<module>", caller
                tape.backward(grads={y: wp.ones(3, dtype=float, device=dev)})
                res[dev] = (y.numpy(), x.grad.numpy())
            np.testing.assert_array_equal(res["cpu"][1], [23.0, 142.0, 453.0])
            for a, b in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(b, a)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)


if __name__ == "__main__":
    unittest.main(verbosity=2)
