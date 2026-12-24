# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: Apple's compiler miscompiles large private arrays.

A per-lane tile kernel (``tile_cholesky_inplace`` + ``tile_cholesky_solve`` +
``tile_reduce`` + negated ``tile_store``) returned all zeros on Metal for about
half of the sizes ``N`` in 51..94, with no error. The cause is in Apple's
shader compiler: the same pattern written by hand in plain MSL (two private
float arrays, a dot product, a store, then a store of the negated array)
fails at exactly the same sizes. ``warp._src.metal_unroll_guard`` indexes such
arrays through an opaque zero, which compiles them correctly; these tests
check the Warp kernel and the hand-written MSL against CPU / NumPy.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


class TestMetalUnrollGuardRule(unittest.TestCase):
    """Pure-Python checks of the guard rule (no GPU needed)."""

    def test_rule(self):
        from warp._src import metal_unroll_guard as g  # noqa: PLC0415

        hit = "struct T { float c[58]; };\nvoid f() {\n    T a;\n    T b;\n    for (int i = 0; i < 58; ++i) a.c[i] = 0;\n}\n"
        self.assertEqual(g.private_aggregates(hit), (232, 464))
        self.assertTrue(g.needs_guard(hit))
        out = g.disable_unrolling(hit)
        self.assertIn('_Pragma("clang loop unroll(disable)") for (', out)
        # an existing pragma is not duplicated (clang rejects duplicate loop hints)
        twice = g.disable_unrolling("#pragma clang loop unroll(disable)\n    for (;;) {}\n")
        self.assertEqual(twice.count("unroll(disable)"), 1)
        # hand-written hints (Kamino's fused PADMM kernel) are kept as they are
        hinted = "#pragma unroll\n    for (;;) {}\n  #pragma unroll 4\n  for (;;) {}\n"
        self.assertEqual(g.disable_unrolling(hinted), hinted)
        self.assertEqual(g.disable_unrolling(hinted, override_hints=True).count("unroll(disable)"), 2)
        # an exempted hand-written source is left alone unless forced
        exempt = "// " + g.EXEMPT_MARKER + "\n" + hit
        import os  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        with mock.patch.dict(os.environ, {"WARP_METAL_UNROLL_GUARD": "auto"}):
            self.assertEqual(g.guard(exempt, "k"), exempt)
            self.assertNotEqual(g.guard(hit, "k"), hit)
        with mock.patch.dict(os.environ, {"WARP_METAL_UNROLL_GUARD": "auto", "WARP_METAL_UNROLL_GUARD_EXEMPT": "k"}):
            self.assertEqual(g.guard(hit, "k"), hit)
        with mock.patch.dict(os.environ, {"WARP_METAL_UNROLL_GUARD": "force"}):
            self.assertNotEqual(g.guard(exempt, "k"), exempt)
        # small aggregates (vec6 / mat33-sized arrays), address-space-qualified and
        # many < 32-element arrays stay unrolled
        small = "void f() {\n" + "".join(f"    float a{i}[31];\n" for i in range(14)) + "}\n"
        self.assertFalse(g.needs_guard(small))
        tg = "void f() {\n    threadgroup float a[1024];\n    float b[31];\n}\n"
        self.assertEqual(g.private_aggregates(tg), (124, 124))
        self.assertFalse(g.needs_guard(tg))
        # Warp's matrix structs are not counted (Kamino's wp_mat66 kernels stay as they are)
        mat = (
            "struct wp_mat6x6_float { float c[36]; };\nvoid f() {\n    wp_mat6x6_float a;\n    wp_mat6x6_float b;\n}\n"
        )
        self.assertFalse(g.needs_guard(mat))
        # a single 33-float array is enough (stale constant-offset loads)
        self.assertTrue(g.needs_guard("void f() {\n    float b[33];\n}\n"))
        # opaque indexing: every subscript of a big aggregate goes through __wp_oz, declared per function
        src = (
            "using namespace metal;\nstruct T { float c[40]; };\n"
            "inline thread T& operator+=(thread T& a, T b) {\n    for (int i = 0; i < 40; ++i) a.c[i] += b.c[i];\n    return a;\n}\n"
            "[[kernel]] void k(device float* x [[buffer(0)]]) {\n    T a;\n    float arr[40] = {};\n"
            "    x[0] = a.c[3] + arr[ 5 ];\n}\n"
        )
        out = g.opaque_indices(src)
        self.assertIn("a.c[(i) + __wp_oz] += b.c[(i) + __wp_oz]", out)
        self.assertIn("x[0] = a.c[(3) + __wp_oz] + arr[( 5 ) + __wp_oz];", out)
        self.assertIn("float arr[40] = {};", out)
        self.assertEqual(out.count("const int __wp_oz = __wp_opaque_zero();"), 2)
        # functions with a hand-written #pragma unroll are left as written
        hand = src.replace("    T a;\n", "    T a;\n#pragma unroll\n    for (int i = 0; i < 4; ++i) x[i] = 0;\n")
        # (r16) its arrays of more than 32 elements are guarded all the same
        self.assertIn("x[0] = a.c[(3) + __wp_oz]", g.opaque_indices(hand))
        self.assertTrue(g.needs_guard("void f() {\n    float b[40];\n    float c[16][2];\n    float d[8];\n}\n"))

    def test_rewrite_declarations_nesting_members(self):
        # Review r15-tchol: arrays of native matrix types got their declaration
        # size rewritten (``float3x3 b[(8) + __wp_oz]``: MSL compile error),
        # subscripts nested in a rewritten subscript (``b[a[3]]``) kept their
        # constant index, and only struct members named ``c`` were covered.
        from warp._src import metal_unroll_guard as g  # noqa: PLC0415

        src = (
            "using namespace metal;\nstruct Q { float d[40]; int n; };\n"
            "[[kernel]] void k(device float* x [[buffer(0)]]) {\n"
            "    float3x3 m[8] = {};\n    half2x2 h[32];\n    int a[40];\n    float b[40];\n    Q q;\n"
            "    x[0] = b[a[3]] + m[1][0][0] + q.d[2] + float(h[4][0][0]);\n}\n"
        )
        out = g.opaque_indices(src)
        self.assertIn("float3x3 m[8] = {};", out)
        self.assertIn("half2x2 h[32];", out)
        self.assertIn("int a[40];", out)
        self.assertIn("b[(a[(3) + __wp_oz]) + __wp_oz]", out)
        self.assertIn("m[(1) + __wp_oz][0][0]", out)
        self.assertIn("q.d[(2) + __wp_oz]", out)
        self.assertIn("h[(4) + __wp_oz][0][0]", out)
        # the opaque zero goes after a leading ``#pragma clang fp`` (it must open
        # the body) but before a leading loop pragma (it must stay on its loop)
        fp = (
            "using namespace metal;\nstruct Q { float d[40]; };\n"
            "inline float f(thread Q& q) {\n    #pragma clang fp contract(off)\n    return q.d[3];\n}\n"
            "inline void h(device float* x) {\n#pragma clang loop unroll(disable)\n"
            "    for (int i = 0; i < 4; ++i) x[i] = 0;\n    float b[40];\n    x[0] = b[2];\n}\n"
        )
        out = g.opaque_indices(fp)
        self.assertLess(out.index("#pragma clang fp"), out.index("const int __wp_oz"))
        self.assertLess(out.rindex("const int __wp_oz"), out.index("#pragma clang loop"))


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalTileCholPrivateArrays(unittest.TestCase):
    def test_tile_cholesky_solve_reduce_matches_cpu(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.func
            def sums_fn(x: float, y: float) -> wp.vec2:
                return wp.vec2(y * y, x * y)

            def make(N):
                @wp.kernel(module="unique", enable_backward=False)
                def k(h: wp.array3d[float], g: wp.array2d[float], x: wp.array2d[float], s: wp.array[wp.vec2]):
                    w = wp.tid()
                    a = wp.tile_load(h[w], shape=(N, N))
                    wp.tile_cholesky_inplace(a, fill_mode="upper")
                    b = wp.tile_load(g[w], shape=N)
                    out = wp.tile_cholesky_solve(a, b, fill_mode="upper")
                    s[w] = wp.tile_reduce(wp.add, wp.tile_map(sums_fn, b, out))[0]
                    wp.tile_store(x[w], wp.tile_map(wp.mul, out, -1.0))
                return k

            rng = np.random.default_rng(0)
            # 51, 52, 58, 61, 67, 86, 87 returned zeros before; 48 and 60 did not
            for N in (48, 51, 52, 58, 60, 61, 67, 86, 87):
                A = rng.standard_normal((2, N, N)).astype(np.float32)
                H = np.triu(A @ A.transpose(0, 2, 1) + N * np.eye(N, dtype=np.float32))
                g = rng.standard_normal((2, N)).astype(np.float32)
                k = make(N)
                res = {}
                for dev in ("cpu", "metal:0"):
                    x = wp.zeros((2, N), dtype=float, device=dev)
                    s = wp.zeros(2, dtype=wp.vec2, device=dev)
                    wp.launch_tiled(k, dim=2, inputs=[wp.array(H, device=dev), wp.array(g, device=dev), x, s],
                                    block_dim=32, device=dev)
                    res[dev] = (x.numpy(), s.numpy())
                assert np.any(res["metal:0"][0]), N
                np.testing.assert_allclose(res["metal:0"][0], res["cpu"][0], rtol=2e-4, atol=1e-6, err_msg=str(N))
                np.testing.assert_allclose(res["metal:0"][1], res["cpu"][1], rtol=2e-4, atol=1e-6, err_msg=str(N))
            """
        )
        _run_with_metal_native(self, snippet, timeout=600)

    def test_hand_written_msl_private_arrays(self):
        # The guard sits in MetalDispatcher.compile, so hand-written MSL
        # (library kernels, mujoco_warp's register kernels) is covered too.
        snippet = textwrap.dedent(
            """
            import ctypes
            import numpy as np
            from warp._src.metal_dispatch import get_dispatcher

            SRC = '''#include <metal_stdlib>
            using namespace metal;
            [[kernel]] void k(const device float* g [[buffer(0)]], device float* x [[buffer(1)]],
                              device float* s [[buffer(2)]]) {
              float b[NN]; float o[NN];
              for (int i = 0; i < NN; ++i) b[i] = g[i];
              for (int i = 0; i < NN; ++i) o[i] = b[i];
              float s0 = 0; for (int i = 0; i < NN; ++i) s0 += o[i] * b[i];
              s[0] = s0;
              for (int i = 0; i < NN; ++i) x[i] = -o[i];
            }'''
            disp = get_dispatcher()
            for n in (50, 51, 52, 53, 58, 60, 62, 94):
                pso = disp.compile(SRC.replace("NN", str(n)), "k")
                gin = np.arange(1, n + 1, dtype=np.float32)
                bg, ag = disp.alloc(4 * n)
                ctypes.memmove(ag, gin.ctypes.data, 4 * n)
                bx, ax = disp.alloc(4 * n)
                ctypes.memset(ax, 0, 4 * n)
                bs, _ = disp.alloc(4)
                disp.dispatch(pso, [bg, bx, bs], (1, 1, 1), (1, 1, 1))
                disp.sync()
                x = np.ctypeslib.as_array((ctypes.c_float * n).from_address(ax)).copy()
                np.testing.assert_array_equal(x, -gin, err_msg=str(n))
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_local_array_constant_index_after_loops(self):
        # A local array of 33+ floats written and read in run-time loops, then
        # read at a constant index: Apple's compiler returned 0 for the read.
        snippet = textwrap.dedent(
            """
            import numpy as np

            def make(N):
                @wp.kernel(module="unique", enable_backward=False)
                def k(g: wp.array[float], x: wp.array[float]):
                    n = int(g[N - 1])
                    b = wp.zeros(shape=(N,), dtype=float)
                    for i in range(n):
                        b[i] = g[i]
                    t = float(0.0)
                    for i in range(n):
                        t += b[i]
                    x[0] = b[3]
                    x[1] = t
                return k

            for N in (8, 32, 33, 40, 64, 97):
                k = make(N)
                res = {}
                for dev in ("cpu", "metal:0"):
                    x = wp.zeros(2, dtype=float, device=dev)
                    wp.launch(k, dim=1, inputs=[wp.array(np.arange(1, N + 1, dtype=np.float32), device=dev), x],
                              device=dev)
                    res[dev] = x.numpy()
                np.testing.assert_array_equal(res["metal:0"], res["cpu"], err_msg=str(N))
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_review_guard_coverage_matches_cpu(self):
        # Review r15-tchol: a Warp local array of mat33 (float3x3 in MSL) did
        # not compile with the guard; hand-written MSL with a nested constant
        # subscript (``b[a[3]]``) or an array member not named ``c`` stayed
        # miscompiled (constant-index read after a run-time loop returned 0).
        snippet = textwrap.dedent(
            """
            import ctypes
            import numpy as np
            from warp._src.metal_dispatch import get_dispatcher

            @wp.kernel(module="unique", enable_backward=False)
            def k(g: wp.array[float], n: int, out: wp.array[float]):
                b = wp.zeros(shape=8, dtype=wp.mat33)
                for i in range(n):
                    b[i] = wp.mat33(g[i], -g[i], 2.0 * g[i], 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
                t = float(0.0)
                for i in range(n):
                    t += b[i][0, 0]
                out[0] = t
                out[1] = b[3][0, 1]
                out[2] = b[7][0, 2]

            res = {}
            for dev in ("cpu", "metal:0"):
                out = wp.zeros(3, dtype=float, device=dev)
                wp.launch(k, dim=1, inputs=[wp.array(np.arange(1, 9, dtype=np.float32), device=dev), 8, out],
                          device=dev)
                res[dev] = out.numpy()
            np.testing.assert_array_equal(res["metal:0"], res["cpu"])

            SRC = '''#include <metal_stdlib>
            using namespace metal;
            struct Q { float d[NN]; };
            [[kernel]] void k(const device float* g [[buffer(0)]], device float* x [[buffer(1)]]) {
              int n = int(g[0]) + NN - 1;
              int a[NN]; float b[NN]; Q q;
              for (int i = 0; i < n; ++i) { a[i] = n - 1 - i; b[i] = g[i]; q.d[i] = -g[i]; }
              float t = 0; for (int i = 0; i < n; ++i) t += b[a[i]] + q.d[i];
              x[0] = b[a[3]]; x[1] = q.d[3]; x[2] = t;
            }'''
            disp = get_dispatcher()
            for nn in (33, 40, 64):
                pso = disp.compile(SRC.replace("NN", str(nn)), "k")
                gin = np.arange(1, nn + 1, dtype=np.float32)
                bg, ag = disp.alloc(4 * nn)
                ctypes.memmove(ag, gin.ctypes.data, 4 * nn)
                bx, ax = disp.alloc(12)
                ctypes.memset(ax, 0, 12)
                disp.dispatch(pso, [bg, bx], (1, 1, 1), (1, 1, 1))
                disp.sync()
                x = np.ctypeslib.as_array((ctypes.c_float * 3).from_address(ax)).copy()
                np.testing.assert_array_equal(x, [gin[nn - 4], -gin[3], 0.0], err_msg=str(nn))
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_oversized_threadgroup_raises(self):
        # Apple GPUs skip a dispatch whose threadgroup exceeds the pipeline's
        # maxTotalThreadsPerThreadgroup: no thread runs and the command
        # buffer still completes without an error. The dispatcher refuses it.
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.metal_dispatch import MetalDispatchError, get_dispatcher

            SRC = '''#include <metal_stdlib>
            using namespace metal;
            [[kernel, max_total_threads_per_threadgroup(64)]] void k(device float* x [[buffer(0)]],
                                                                     uint t [[thread_position_in_grid]]) {
              x[t] = float(t + 1);
            }'''
            disp = get_dispatcher()
            pso = disp.compile(SRC, "k")
            assert int(pso.maxTotalThreadsPerThreadgroup()) == 64
            buf, addr = disp.alloc(4 * 256)
            disp.dispatch(pso, [buf], (256, 1, 1), (64, 1, 1))
            disp.sync()
            x = np.ctypeslib.as_array((ctypes.c_float * 256).from_address(addr))
            np.testing.assert_array_equal(x, np.arange(1, 257, dtype=np.float32))
            try:
                disp.dispatch(pso, [buf], (256, 1, 1), (128, 1, 1))
            except MetalDispatchError as e:
                assert "allows at most 64" in str(e), e
            else:
                raise AssertionError("expected MetalDispatchError")
            disp.sync()
            """
        )
        _run_with_metal_native(self, "import ctypes\n" + snippet, timeout=120)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalTransposeOfViews(unittest.TestCase):
    def test_transpose_of_reshape_views_match_cpu(self):
        # r15 Newton review: (1) tile_lower_solve_inplace into a tile_transpose
        # of a tile_reshape view (Kamino ldl_sparse._factor_level) was lost when
        # the view was refreshed from its parent; (2) a tile_reshape of
        # transpose(transpose(t)) was refreshed from the dropped transpose local
        # (zeros); (3) element writes through such a transpose never reached the
        # reshape's parent.
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique")
            def k_solve(v: wp.array3d[float], Lm: wp.array2d[float], dd: wp.array2d[float], o: wp.array3d[float]):
                i = wp.tid()
                block = wp.tile_reshape(wp.tile_load(v, shape=(1, 6, 6), offset=(i, 0, 0)), (6, 6))
                lower = wp.tile_load(Lm, shape=(6, 6))
                d = wp.tile_load(dd, shape=(1, 6))
                block += wp.tile_ones(shape=(6, 6), dtype=float)
                transposed = wp.tile_transpose(block)
                wp.tile_lower_solve_inplace(lower, transposed)
                off = wp.tile_map(wp.div, wp.tile_transpose(transposed), wp.tile_broadcast(d, shape=(6, 6)))
                wp.tile_store(o, wp.tile_reshape(off, (1, 6, 6)), offset=(i, 0, 0))

            @wp.kernel(module="unique")
            def k_tt(b: wp.array2d[float], o: wp.array3d[float]):
                i = wp.tid()
                x = wp.tile_transpose(wp.tile_load(b, shape=(6, 6)))
                wp.tile_store(o, wp.tile_reshape(wp.tile_transpose(x), (1, 6, 6)), offset=(i, 0, 0))

            @wp.kernel(module="unique")
            def k_assign(v: wp.array3d[float], o: wp.array3d[float]):
                i = wp.tid()
                x = wp.tile_reshape(wp.tile_load(v, shape=(1, 6, 6), offset=(i, 0, 0)), (6, 6))
                t = wp.tile_transpose(x)
                t[0, 1] = 100.0
                t[2, 4] = t[2, 4] * 3.0
                wp.tile_store(o, wp.tile_reshape(x, (1, 6, 6)), offset=(i, 0, 0))

            rng = np.random.default_rng(0)
            V = rng.standard_normal((3, 6, 6)).astype(np.float32)
            L = np.tril(rng.standard_normal((6, 6)).astype(np.float32)) + 4 * np.eye(6, dtype=np.float32)
            D = (rng.random((1, 6)) + 1).astype(np.float32)
            B = np.arange(36, dtype=np.float32).reshape(6, 6)
            cases = [("solve", k_solve, lambda dev: [wp.array(V, device=dev), wp.array(L, device=dev), wp.array(D, device=dev)], (3, 6, 6), 3),
                     ("tt", k_tt, lambda dev: [wp.array(B, device=dev)], (2, 6, 6), 2),
                     ("assign", k_assign, lambda dev: [wp.array(V, device=dev)], (3, 6, 6), 3)]
            for name, k, ins, oshape, n in cases:
                for bd in (1, 32):
                    res = {}
                    for dev in ("cpu", "metal:0"):
                        o = wp.zeros(oshape, dtype=float, device=dev)
                        try:
                            wp.launch_tiled(k, dim=n, inputs=ins(dev) + [o], block_dim=bd, device=dev)
                            res[dev] = o.numpy()
                        except Exception as e:
                            res[dev] = "ERR " + str(e).splitlines()[0][:100]
                    assert isinstance(res["metal:0"], np.ndarray), (name, bd, res["metal:0"])
                    np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-5, atol=1e-5, err_msg=f"{name} bd={bd}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
