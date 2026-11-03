# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal parity with the CPU for behaviour Warp 1.19.0 changed after 1.19.0rc1.

Each test runs the same kernel on ``cpu`` and ``metal:0`` in a subprocess and
compares the results with the expected values (and with each other). They
mirror the upstream tests added in test_grad, test_iter, test_hash_grid and
test_module_contamination.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalUpstream1190(unittest.TestCase):
    def test_sibling_loop_reassign_adjoint_matches_cpu(self):
        # GH-2048: a variable reassigned in a sibling dynamic loop inside an
        # outer dynamic loop read a stale adjoint from the previous outer
        # iteration. The Metal backend lowers the shared adjoint IR, so it must
        # see the per-outer-iteration zeroing as well.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k(n: int, x: wp.array[float], y: wp.array[float]):
                for i in range(n):
                    s = float(0.0)
                    for j in range(n):
                        v = 2.0 * x[j]
                        s += v
                    for k in range(n):
                        v = 3.0 * x[k]
                        s += v
                    y[i] = s

            n = 4
            grads = {}
            for dev in ("cpu", "metal:0"):
                x = wp.ones(n, dtype=float, device=dev, requires_grad=True)
                y = wp.zeros(n, dtype=float, device=dev, requires_grad=True)
                tape = wp.Tape()
                with tape:
                    wp.launch(k, dim=1, inputs=[n, x, y], device=dev)
                tape.backward(grads={y: wp.ones_like(y)})
                np.testing.assert_array_equal(y.numpy(), np.full(n, 5.0 * n))
                grads[dev] = x.grad.numpy()
            np.testing.assert_array_equal(grads["cpu"], np.full(n, 5.0 * n))
            np.testing.assert_array_equal(grads["metal:0"], grads["cpu"])
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_strided_loop_adjoints_skip_empty_ranges(self):
        # GH-2046: the adjoint of a dynamic range() loop replays it through
        # iter_reverse(); an empty range with |step| > 1 replayed one spurious
        # iteration at i = start. Covers a runtime step (kernel argument) and
        # a compile-time constant step, forward and reversed(range(...)).
        snippet = textwrap.dedent(
            """
            import numpy as np

            STEP = wp.constant(12)

            @wp.kernel(module="unique")
            def k_dyn(n: int, stride: int, x: wp.array[float], s: wp.array[float]):
                tid = wp.tid()
                acc = float(0.0)
                for i in range(tid, n, stride):
                    acc = acc + x[i] * 2.0
                for i in range(n - 1 - tid, -1, -stride):
                    acc = acc + x[i] * 3.0
                wp.atomic_add(s, 0, acc)

            @wp.kernel(module="unique")
            def k_const(n: int, stride: int, x: wp.array[float], s: wp.array[float]):
                tid = wp.tid()
                acc = float(0.0)
                for i in range(tid, n, STEP):
                    acc = acc + x[i] * 2.0
                for i in range(n - 1 - tid, -1, -STEP):
                    acc = acc + x[i] * 3.0
                wp.atomic_add(s, 0, acc)

            @wp.kernel(module="unique")
            def k_rev_dyn(n: int, stride: int, x: wp.array[float], s: wp.array[float]):
                tid = wp.tid()
                acc = float(0.0)
                for i in reversed(range(tid, n, stride)):
                    acc = acc + x[i] * 2.0
                wp.atomic_add(s, 0, acc)

            @wp.kernel(module="unique")
            def k_rev_const(n: int, stride: int, x: wp.array[float], s: wp.array[float]):
                tid = wp.tid()
                acc = float(0.0)
                for i in reversed(range(tid, n, 3)):
                    acc = acc + x[i] * 2.0
                wp.atomic_add(s, 0, acc)

            n = 8
            # (kernel, stride, launch dim, expected x.grad)
            fwd = np.zeros(16, np.float32)
            fwd[:n] = 5.0
            visits = np.zeros(16, np.float32)
            for tid in range(12):
                visits[tid:n:3] += 1.0
            cases = [
                (k_dyn, 12, 12, fwd),
                (k_const, 12, 12, fwd),
                (k_rev_dyn, 3, 12, 2.0 * visits),
                (k_rev_const, 3, 12, 2.0 * visits),
            ]
            for kern, stride, dim, expected in cases:
                got = {}
                for dev in ("cpu", "metal:0"):
                    # padded so that a spurious adjoint iteration with i >= n is observable
                    x = wp.ones(16, dtype=float, device=dev, requires_grad=True)
                    s = wp.zeros(1, dtype=float, device=dev, requires_grad=True)
                    tape = wp.Tape()
                    with tape:
                        wp.launch(kern, dim=dim, inputs=[n, stride, x], outputs=[s], device=dev)
                    tape.backward(loss=s)
                    got[dev] = (s.numpy().copy(), x.grad.numpy().copy())
                    np.testing.assert_array_equal(got[dev][1], expected, err_msg=f"{kern.key} on {dev}")
                np.testing.assert_array_equal(got["metal:0"][0], got["cpu"][0], err_msg=kern.key)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_reversed_range_sweep_matches_python(self):
        # GH-2046: in-kernel reversed(range(start, end, step)) for every start,
        # end in [-10, 10] and step in [-5, 5] except 0, with a runtime step and
        # with each step as a compile-time constant.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k_dyn(starts: wp.array[wp.int32], ends: wp.array[wp.int32], steps: wp.array[wp.int32],
                      counts: wp.array[wp.int32], values: wp.array2d[wp.int32]):
                tid = wp.tid()
                count = wp.int32(0)
                for i in reversed(range(starts[tid], ends[tid], steps[tid])):
                    if count < values.shape[1]:
                        values[tid, count] = i
                    count += 1
                counts[tid] = count

            def make_const(step):
                @wp.kernel(module="unique")
                def k(starts: wp.array[wp.int32], ends: wp.array[wp.int32], steps: wp.array[wp.int32],
                      counts: wp.array[wp.int32], values: wp.array2d[wp.int32]):
                    tid = wp.tid()
                    count = wp.int32(0)
                    for i in reversed(range(starts[tid], ends[tid], step)):
                        if count < values.shape[1]:
                            values[tid, count] = i
                        count += 1
                    counts[tid] = count
                return k

            steps_all = [k for k in range(-5, 6) if k != 0]
            runs = [(k_dyn, steps_all)] + [(make_const(k), [k]) for k in steps_all]
            for kern, steps in runs:
                cases = [(s, e, k) for s in range(-10, 11) for e in range(-10, 11) for k in steps]
                for dev in ("cpu", "metal:0"):
                    starts, ends, stps = (wp.array([c[j] for c in cases], dtype=wp.int32, device=dev) for j in range(3))
                    counts = wp.zeros(len(cases), dtype=wp.int32, device=dev)
                    values = wp.zeros((len(cases), 32), dtype=wp.int32, device=dev)
                    wp.launch(kern, dim=len(cases), inputs=(starts, ends, stps), outputs=(counts, values), device=dev)
                    c_np, v_np = counts.numpy(), values.numpy()
                    for tid, (s, e, k) in enumerate(cases):
                        expected = list(reversed(range(s, e, k)))
                        actual = v_np[tid, : c_np[tid]].tolist()
                        assert actual == expected, f"{dev}: reversed(range({s}, {e}, {k})) -> {actual}"
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)

    def test_runtime_step_adjoints_match_cpu_bitwise(self):
        # GH-2046 port: the adjoint of range(a, b, s) and of reversed(range(a, b, s))
        # with a runtime step of either sign (or 0), empty and non-empty, in a kernel
        # and inside a @wp.func. Each thread owns its slice of x, so the gradients do
        # not depend on atomic order and must match the CPU bit for bit.
        snippet = textwrap.dedent(
            """
            import numpy as np

            N = 13

            @wp.func
            def widx(i: int):
                r = i % N
                if r < 0:
                    r += N
                return r

            @wp.func
            def fwd_loop(x: wp.array[float], t: int, a: int, b: int, s: int):
                acc = float(0.0)
                for i in range(a, b, s):
                    acc += x[t * N + widx(i)] * float(widx(3 * i) + 1)
                return acc

            @wp.kernel(module="unique")
            def k_fwd(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
                t = wp.tid()
                acc = float(0.0)
                for i in range(A[t], B[t], S[t]):
                    acc += x[t * N + widx(i)] * float(widx(3 * i) + 1)
                y[t] = acc

            @wp.kernel(module="unique")
            def k_rev(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
                t = wp.tid()
                acc = float(0.0)
                for i in reversed(range(A[t], B[t], S[t])):
                    acc = acc * 0.5 + x[t * N + widx(i)] * float(widx(5 * i) + 1)
                y[t] = acc

            @wp.kernel(module="unique")
            def k_func(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
                t = wp.tid()
                y[t] = fwd_loop(x, t, A[t], B[t], S[t])

            cases = [(a, b, s) for a in range(-5, 6) for b in range(-5, 6) for s in (-3, -2, -1, 0, 1, 2, 3)]
            n = len(cases)
            for kern in (k_fwd, k_rev, k_func):
                out = {}
                for dev in ("cpu", "metal:0"):
                    rng = np.random.default_rng(7)
                    A, B, S = (wp.array([c[j] for c in cases], dtype=int, device=dev) for j in range(3))
                    x = wp.array(rng.integers(1, 9, N * n).astype(np.float32), device=dev, requires_grad=True)
                    y = wp.zeros(n, dtype=float, device=dev, requires_grad=True)
                    tape = wp.Tape()
                    with tape:
                        wp.launch(kern, dim=n, inputs=[A, B, S, x, y], device=dev)
                    tape.backward(grads={y: wp.array(rng.integers(1, 5, n).astype(np.float32), device=dev)})
                    out[dev] = (y.numpy(), x.grad.numpy())
                np.testing.assert_array_equal(out["metal:0"][0], out["cpu"][0], err_msg=kern.key)
                np.testing.assert_array_equal(out["metal:0"][1], out["cpu"][1], err_msg=kern.key)
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)

    def test_hash_grid_extreme_coordinates_match_cpu(self):
        # GH-2163: cell coordinates clamp to [INT_MIN, INT_MAX - 1] (NaN -> 0)
        # for build and query, and the query span compares in 64 bits. Before,
        # a coordinate past the int32 range visited the same points over and
        # over (or looped forever) and a span near INT_MAX visited one cell.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def collect(grid: wp.uint64, radius: float, queries: wp.array[wp.vec3],
                        counts: wp.array[int], out: wp.array2d[int]):
                tid = wp.tid()
                q = wp.hash_grid_query(grid, queries[tid], radius)
                idx = int(0)
                n = int(0)
                while wp.hash_grid_query_next(q, idx):
                    if n < out.shape[1]:
                        out[tid, n] = idx
                    n += 1
                    if n > 64:
                        break
                counts[tid] = n

            big = [1.0e20, -1.0e20, float("inf"), float("-inf"), 2147483648.0, -2147483648.0, 2147483520.0, float("nan")]
            for dims in ((1, 1, 1), (3, 5, 7)):
                for coord in big:
                    for axis in range(3):
                        pts = np.full((2, 3), 0.5, np.float32)
                        pts[0, axis] = coord
                        qs = pts.copy()
                        res = {}
                        for dev in ("cpu", "metal:0"):
                            grid = wp.HashGrid(*dims, device=dev)
                            p = wp.array(pts, dtype=wp.vec3, device=dev)
                            grid.build(p, 1.0)
                            counts = wp.zeros(2, dtype=int, device=dev)
                            out = wp.full((2, 8), -1, dtype=int, device=dev)
                            wp.launch(collect, dim=2, inputs=[wp.uint64(grid.id), 1.0, wp.array(qs, dtype=wp.vec3, device=dev),
                                                             counts, out], device=dev)
                            res[dev] = (counts.numpy(), np.sort(out.numpy(), axis=1))
                        what = f"dims={dims} coord={coord} axis={axis}"
                        np.testing.assert_array_equal(res["metal:0"][0], res["cpu"][0], err_msg=what)
                        np.testing.assert_array_equal(res["metal:0"][1], res["cpu"][1], err_msg=what)
                        # every query terminates and yields each candidate at most once
                        assert res["cpu"][0].max() <= 2, what

            # A wide query span starting within dim of INT_MAX visits every cell once.
            for start in (2147483520.0, -2147483520.0):
                for axis in range(3):
                    pts = np.full((4, 3), 0.5, np.float32)
                    pts[:, axis] = start + 256.0 * np.arange(4, dtype=np.float32)
                    res = {}
                    for dev in ("cpu", "metal:0"):
                        grid = wp.HashGrid(8, 8, 8, device=dev)
                        p = wp.array(pts, dtype=wp.vec3, device=dev)
                        grid.build(p, 256.0)
                        counts = wp.zeros(4, dtype=int, device=dev)
                        out = wp.full((4, 8), -1, dtype=int, device=dev)
                        wp.launch(collect, dim=4, inputs=[wp.uint64(grid.id), 256.0, p, counts, out], device=dev)
                        res[dev] = (counts.numpy(), np.sort(out.numpy(), axis=1))
                    what = f"start={start} axis={axis}"
                    np.testing.assert_array_equal(res["metal:0"][0], res["cpu"][0], err_msg=what)
                    np.testing.assert_array_equal(res["metal:0"][1], res["cpu"][1], err_msg=what)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_failed_kernel_released_after_launch_error(self):
        # GH-2171: a kept build error (IPython keeps it for %debug) must not
        # keep the failed kernel definition alive after it is redefined.
        snippet = textwrap.dedent(
            """
            import gc
            import weakref

            import numpy as np

            import warp.tests.test_module_contamination as tm

            for tiled in (False, True):
                module = tm._import_module(tm._REDEFINITION_SOURCE)
                a = wp.zeros(4, dtype=float, device="metal:0")
                ref = weakref.ref(module.exercise_kernel)
                kept = []
                try:
                    if tiled:
                        wp.launch_tiled(module.exercise_kernel, dim=1, inputs=[a], block_dim=1, device="metal:0")
                    else:
                        wp.launch(module.exercise_kernel, dim=1, inputs=[a], device="metal:0")
                except wp.WarpCodegenTypeError as error:
                    kept.append((error, tm._copy_frame_locals(error)))
                assert len(kept) == 1, "expected the build to fail"
                tm._redefine(module, tm._FIXED_EXERCISE_SOURCE)
                gc.collect()
                assert ref() is None, f"failed kernel still alive (tiled={tiled})"
                wp.launch(module.exercise_kernel, dim=4, inputs=[a], device="metal:0")
                np.testing.assert_array_equal(a.numpy(), [0.0, 2.0, 4.0, 6.0])
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)


if __name__ == "__main__":
    unittest.main(verbosity=2)
