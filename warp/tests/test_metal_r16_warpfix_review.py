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


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalTilesReview(unittest.TestCase):
    def test_checked_loads_compile_for_every_shape(self):
        # 256 elements and less also kept the compiler busy: one 4x64 load,
        # two 4x24 loads, twenty-four 4x4 loads. The timeout is the test.
        snippet = textwrap.dedent(
            """
            import numpy as np

            def make(R, C, K):
                @wp.kernel(module="unique", enable_backward=False)
                def k(x: wp.array3d[float], o: wp.array2d[float]):
                    a, b = wp.tid()
                    t = wp.tile_zeros(shape=(R, C), dtype=float)
                    for i in range(wp.static(K)):
                        t += wp.tile_load(x[i], shape=(R, C), offset=(a * R, b * C))
                    wp.tile_store(o, t, offset=(a * R, b * C))
                return k

            for R, C, K in ((4, 64, 1), (4, 24, 2), (8, 32, 2), (4, 4, 24)):
                x = np.random.default_rng(0).normal(size=(K, R + 3, C + 2)).astype(np.float32)
                res = {}
                k = make(R, C, K)
                for dev in ("cpu", "metal:0"):
                    o = wp.zeros((R + 3, C + 2), dtype=float, device=dev)
                    wp.launch_tiled(k, dim=[2, 2], inputs=[wp.array(x, device=dev), o], block_dim=32, device=dev)
                    res[dev] = o.numpy()
                np.testing.assert_allclose(res["metal:0"], res["cpu"], atol=1e-5, err_msg=str((R, C, K)))
            """
        )
        _run_with_metal_native(self, snippet, timeout=120)

    def test_tile_used_after_runtime_loop(self):
        # Apple's compiler reads a private object as zeros when it is copied or
        # passed by value after a loop with a run-time trip count has read it.
        snippet = textwrap.dedent(
            """
            import numpy as np

            A = wp.array(dtype=float)

            def make(N):
                @wp.kernel(module="unique", enable_backward=False)
                def load_store(g: A, n: int, o: A, y: A):
                    t = wp.tile_load(g, shape=N)
                    s = float(0.0)
                    for i in range(n):
                        s += t[i]
                    o[0] = s
                    wp.tile_store(y, t, offset=1)

                @wp.kernel(module="unique", enable_backward=False)
                def map_store(g: A, n: int, o: A, y: A):
                    t = wp.tile_load(g, shape=N)
                    s = float(0.0)
                    for i in range(n):
                        s += t[i]
                    u = wp.tile_map(wp.neg, t)
                    r = float(0.0)
                    for i in range(n):
                        r += u[i] * float(i)
                    o[0] = s
                    o[1] = r
                    wp.tile_store(y, u, offset=1)

                @wp.kernel(module="unique", enable_backward=False)
                def fill_store(g: A, n: int, o: A, y: A):
                    t = wp.tile_zeros(shape=N, dtype=float)
                    s = float(0.0)
                    for i in range(n):
                        t[i] = g[i]
                    for i in range(n):
                        s += t[i]
                    o[0] = s
                    wp.tile_store(y, t, offset=1)

                return load_store, map_store, fill_store

            # u is not indexed itself: tiles of 17 to 31 elements went stale only this way
            @wp.kernel(module="unique", enable_backward=False)
            def other_store(g: wp.array2d[float], n: int, o: A, y: wp.array2d[float]):
                t = wp.tile_load(g, shape=(5, 5), offset=(0, 0))
                u = wp.tile_load(g, shape=(5, 5), offset=(1, 1))
                o[0] = wp.tile_sum(t)[0]
                u += t * 0.5
                o[1] = wp.tile_max(t)[0]
                u += t * 0.5
                s = float(0.0)
                for i in range(n):
                    s += t[i // 5, i % 5] * float(i % 7)
                o[2] = s
                wp.tile_store(y, u, offset=(0, 0))
                o[3] = wp.tile_max(t)[0]

            res = {}
            for dev in ("cpu", "metal:0"):
                g = wp.array(np.random.default_rng(1).integers(-9, 9, (8, 8)).astype(np.float32), device=dev)
                o, y = wp.zeros(4, dtype=float, device=dev), wp.zeros((5, 5), dtype=float, device=dev)
                wp.launch_tiled(other_store, dim=[1], inputs=[g, 25, o, y], block_dim=8, device=dev)
                res[dev] = np.r_[o.numpy(), y.numpy().ravel()]
            np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-5)

            for N in (16, 25, 32, 33, 48, 128, 256):
                for k in make(N):
                    res = {}
                    for dev in ("cpu", "metal:0"):
                        g = wp.array(np.arange(1, N + 1, dtype=np.float32), device=dev)
                        o, y = wp.zeros(2, dtype=float, device=dev), wp.zeros(N + 2, dtype=float, device=dev)
                        wp.launch_tiled(k, dim=[1], inputs=[g, N, o, y], block_dim=8, device=dev)
                        res[dev] = np.r_[o.numpy(), y.numpy()]
                    np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-5, err_msg=f"{k.key} {N}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalGuardReview(unittest.TestCase):
    """Ways to a stale load that the private-array guard neither followed nor refused."""

    def test_struct_copies_types_and_spellings(self):
        snippet = textwrap.dedent(
            """
            import ctypes
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError
            from warp._src.metal_dispatch import get_dispatcher

            HEAD = "#include <metal_stdlib>\\nusing namespace metal;\\n"
            SIG = ("[[kernel]] void k(const device float* g [[buffer(0)]], device float* x [[buffer(1)]]) {"
                   "int n = int(g[0]) + NN - 1;")

            def fill(a):
                return ("for (int i = 0; i < n; ++i) %s[i] = g[i]; float t = 0; "
                        "for (int i = 0; i < n; ++i) t += %s[i]; x[1] = t; " % (a, a))

            Q = "struct Q { float d[NN]; }; "
            U = Q + "struct U { float y; Q q; }; "
            MK = Q + "inline Q mk(const device float* g, int n, device float* x) { Q q; " + fill("q.d") + "return q; }"
            SUM = "float s = 0; for (int i = 0; i < n; ++i) s += float(r.d[i] != g[i]); x[0] = s + 4;"
            BODY = "Q q; " + fill("q.d")
            # name: (declarations before the kernel, body, may raise)
            cases = {
                "copy": (Q, BODY + "Q r = q; " + SUM, False),
                "nested copy": (U, "U u; " + fill("u.q.d") + "Q r = u.q; " + SUM, False),
                "matrix copy": ("struct wp_mat9x9_float { float d[NN]; };",
                                "wp_mat9x9_float q; " + fill("q.d") + "wp_mat9x9_float r = q; " + SUM, False),
                "by value": (Q + "inline float at(Q q) { return q.d[3]; }", BODY + "x[0] = at(q);", False),
                "by value loop": (Q + "inline float f(Q r, int n, const device float* g) { float s = 0; "
                                  "for (int i = 0; i < n; ++i) s += float(r.d[i] != g[i]); return s; }",
                                  BODY + "x[0] = f(q, n, g) + 4;", False),
                "returned": (MK, "Q r; r = mk(g, n, x); " + SUM, False),
                "returned member": (MK, "x[0] = mk(g, n, x).d[3];", False),
                "stored whole": (Q, BODY + "*((device Q*)x) = q; x[1] = t; x[0] += 3;", False),
                "vector cast": ("", "float b[NN]; " + fill("b") + "x[0] = ((thread float4*)b)[0].w;", False),
                "vector cast unrolled": ("", "float b[NN];\\n#pragma unroll\\nfor (int i = 0; i < NN; ++i) b[i] = 0;\\n"
                                         + fill("b") + "x[0] = ((thread float4*)b)[0].w;", False),
                "template reference": (Q + "template <typename T> inline float at(const thread T& q) { return q.d[3]; }",
                                       BODY + "x[0] = at(q);", False),
                "template pointer": (Q + "template <typename T> inline float at(T q) { return q->d[3]; }",
                                     BODY + "x[0] = at(&q);", False),
                "auto reference": (U, "U u; " + fill("u.q.d") + "thread auto& r = u.q; x[0] = r.d[3];", False),
                "auto pointer": (Q, BODY + "auto p = &q; x[0] = p->d[3];", False),
                "parentheses": (Q, BODY + "x[0] = (q).d[3];", False),
                "postfix qualifier": (Q + "inline float at(Q thread& q) { return q.d[3]; }", BODY + "x[0] = at(q);", False),
                "static member": (Q + "struct H { static float at(thread Q& q) { return q.d[3]; } };",
                                  BODY + "x[0] = H::at(q);", False),
                "namespace": (Q + "namespace a { inline float at(thread Q& q) { return q.d[3]; } }",
                              BODY + "x[0] = a::at(q);", False),
                "typedef struct": (Q + "typedef Q R;", "R q; " + fill("q.d") + "x[0] = q.d[3];", False),
                "using array": ("using Arr = float[NN];", "Arr b; " + fill("b") + "x[0] = b[3];", False),
                "class": ("class Q { public: float d[NN]; };", BODY + "x[0] = q.d[3];", False),
                "union": ("union Q { float d[NN]; int e; };", BODY + "x[0] = q.d[3];", False),
                "anonymous struct": ("", "struct { float d[NN]; } q; " + fill("q.d") + "x[0] = q.d[3];", False),
                "template struct": ("template <typename T, int N> struct Q { T d[N]; };",
                                    "Q<float, NN> q; " + fill("q.d") + "x[0] = q.d[3];", False),
                "unsigned int": ("", "unsigned int b[NN]; " + fill("b") + "x[0] = b[3];", False),
                "after a label": ("", "switch (n > 0) { default: float b[NN]; " + fill("b") + "x[0] = b[3]; }", False),
                "macro argument": (Q + "\\n#define AT(a) a.d[3]\\n", BODY + "x[0] = AT(q);", False),
                "macro declares": ("\\n#define DECL(b) float b[NN]\\n", "DECL(b); " + fill("b") + "x[0] = b[3];", True),
                "macro names a struct": (Q + "\\n#define IDX q.d[3]\\n", BODY + "x[0] = IDX;", True),
            }
            disp = get_dispatcher()
            for name, (pre, body, raises) in cases.items():
                for n in (16, 24, 32, 33, 64):
                    src = (HEAD + pre + SIG + body + "}").replace("NN", str(n))
                    try:
                        pso = disp.compile(src, "k")
                    except MetalCodegenError as e:
                        assert raises and n > 32, (name, n, str(e))
                        continue
                    assert not raises or n <= 32, (name, n)
                    gin = np.arange(1, n + 1, dtype=np.float32)
                    bg, ag = disp.alloc(4 * n)
                    ctypes.memmove(ag, gin.ctypes.data, 4 * n)
                    bx, ax = disp.alloc(4 * n)
                    ctypes.memset(ax, 0, 4 * n)
                    disp.dispatch(pso, [bg, bx], (1, 1, 1), (1, 1, 1))
                    disp.sync()
                    x = np.ctypeslib.as_array((ctypes.c_float * 2).from_address(ax)).copy()
                    np.testing.assert_array_equal(x, [gin[3], gin.sum()], err_msg=f"{name} {n}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
