# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal round-16 fixes.

``wp.block_dim()`` with an explicit lane dim, bounds-checked loads of large tiles
(endless compiles) and the private-array guard for hand-written MSL.
"""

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

            @case(True)
            def lane_zero_component(x: A, o: A):
                b, l = wp.tid()
                v = wp.vec3(1.0, 2.0, 3.0)
                if l == 0:
                    v[1] = 9.0
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = v[1]

            @case(True)
            def partial_sum(x: A, o: A):
                b, l = wp.tid()
                s = float(0.0)
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    s += x[i]
                o[b] = s

            # lane 0 computes, scatters by mask, the lanes share the tile
            # (mujoco_warp's _JTDACJ_sparse)
            @wp.kernel(module="unique")
            def scatter_from_lane_zero(x: A, o: A):
                b, l = wp.tid()
                v = wp.vec3()
                if l == 0:
                    v = wp.vec3(x[b], x[b + 1], x[b + 2])
                t = wp.tile_zeros(shape=(3,), dtype=float, storage="shared")
                for k in range(3):
                    wp.tile_scatter_masked(t, k, v[k], l == 0)
                for i in range(b * 8 + l, (b + 1) * 8, wp.block_dim()):
                    o[i] = x[i] * t[i % 3]

            def run(k, dev, tiled):
                x = wp.array(np.arange(N, dtype=np.float32) + 1, device=dev)
                o = wp.full(N, -1.0, dtype=float, device=dev)
                if tiled:
                    wp.launch_tiled(k, dim=[D], inputs=[x, o], block_dim=B, device=dev)
                else:
                    wp.launch(k, dim=(D, B), inputs=[x, o], block_dim=B, device=dev)
                return o.numpy()

            # one lane per block (launch_tiled) computes what the real lanes do
            k = scatter_from_lane_zero
            np.testing.assert_array_equal(run(k, "metal:0", False), run(k, "cpu", True))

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


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalLargeCheckedLoads(unittest.TestCase):
    """Apple's compiler unrolled the branches of a bounds-checked load.

    One 16x64 ``wp.tile_load`` kept it busy for hours (warp-nn's element-wise
    ops, GRU and LSTM cells). The timeout is the test.
    """

    def test_large_tile_loads_compile_and_match_cpu(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            def make_map(R, C):
                @wp.kernel(module="unique", enable_backward=False)
                def k_map(x: wp.array2d[float], o: wp.array2d[float]):
                    i, j = wp.tid()
                    t = wp.tile_map(wp.tanh, wp.tile_load(x, shape=(R, C), offset=(i * R, j * C)))
                    wp.tile_store(o, t, offset=(i * R, j * C))
                return k_map

            R, C, K = 16, 64, 16

            @wp.kernel(module="unique", enable_backward=False)
            def k_cell(w: wp.array3d[float], x: wp.array2d[float], o: wp.array2d[float]):
                # the shape of a GRU / LSTM cell: several gemms in run-time loops
                i, j = wp.tid()
                out = wp.tile_load(o, shape=(R, C), offset=(i * R, j * C))
                for g in range(w.shape[0]):
                    acc = wp.tile_zeros(shape=(C, R), dtype=float)
                    for k in range((x.shape[1] + K - 1) // K):
                        a = wp.tile_load(w[g], shape=(C, K), offset=(j * C, k * K))
                        b = wp.tile_load(x, shape=(R, K), offset=(i * R, k * K))
                        wp.tile_matmul(a, wp.tile_transpose(b), acc)
                    out += wp.tile_transpose(acc)
                wp.tile_store(o, out, offset=(i * R, j * C))

            rng = np.random.default_rng(0)
            B, H, I = 19, 70, 20
            xs = rng.standard_normal((B, H)).astype(np.float32)
            xi = rng.standard_normal((B, I)).astype(np.float32)
            ws = rng.standard_normal((3, H, I)).astype(np.float32)
            for shape in ((16, 64), (32, 32), (8, 64)):
                k = make_map(*shape)
                dim = [-(-B // shape[0]), -(-H // shape[1])]
                res = {}
                for dev in ("cpu", "metal:0"):
                    o = wp.zeros((B, H), dtype=float, device=dev)
                    wp.launch_tiled(k, dim=dim, inputs=[wp.array(xs, device=dev), o], block_dim=256, device=dev)
                    res[dev] = o.numpy()
                np.testing.assert_allclose(res["metal:0"], res["cpu"], atol=1e-6, err_msg=str(shape))
            res = {}
            for dev in ("cpu", "metal:0"):
                o = wp.array(xs, device=dev)
                wp.launch_tiled(k_cell, dim=[2, 2], inputs=[wp.array(ws, device=dev), wp.array(xi, device=dev), o],
                                block_dim=256, device=dev)
                res[dev] = o.numpy()
            np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-5, atol=1e-5)
            """
        )
        _run_with_metal_native(self, snippet, timeout=120)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalGuardIndirectAccess(unittest.TestCase):
    """Constant indices that reach a private array indirectly (r15 review R1-R3)."""

    def test_indirect_constant_indices(self):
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
            # name: (declarations before the kernel, body, may raise)
            cases = {
                "helper pointer": ("inline float at(thread float* p) { return p[3]; }",
                                   "float b[NN]; " + fill("b") + "x[0] = at(b);", False),
                "helper reference": ("template <int K> inline float at(thread float (&p)[K]) { return p[3]; }",
                                     "float b[NN]; " + fill("b") + "x[0] = at(b);", False),
                "pointer arithmetic": ("", "float b[NN]; " + fill("b") + "x[0] = *(b + 3);", False),
                "alias pointer": ("", "float b[NN]; thread float* p = b; " + fill("b") + "x[0] = p[3];", False),
                "two declarators": ("", "float a[4], b[NN]; a[0] = 0; " + fill("b") + "x[0] = b[3] + a[0];", False),
                "macro size": ("\\n#define SZ NN\\n", "float b[SZ]; " + fill("b") + "x[0] = b[3];", False),
                "metal::array": ("", "metal::array<float, NN> b; " + fill("b") + "x[0] = b[3];", False),
                "struct pointer": (Q + "inline float at(thread Q* q) { return q->d[3]; }",
                                   "Q q; " + fill("q.d") + "x[0] = at(&q);", False),
                "nested struct": (Q + "struct U { Q q; float y; };", "U u; " + fill("u.q.d") + "x[0] = u.q.d[3];", False),
                # R2: Warp's vector / matrix structs indexed outside their helpers
                "wp_vec": ("struct wp_vecNN_float { float c[NN]; };",
                           "wp_vecNN_float v; " + fill("v.c") + "x[0] = v.c[3];", False),
                # R3: a function with a hand-written #pragma unroll
                "pragma unroll": ("", "float b[NN];\\n#pragma unroll\\nfor (int i = 0; i < NN; ++i) b[i] = 0;\\n"
                                  + fill("b") + "x[0] = b[3];", False),
                # cannot be rewritten: refused
                "array address": ("", "float b[NN]; " + fill("b") + "x[0] = (*&b)[3];", True),
                "auto reference": ("", "float b[NN]; thread auto& r = b; " + fill("b") + "x[0] = r[3];", True),
                "macro index": ("\\n#define AT(i) b[i]\\n", "float b[NN]; " + fill("b") + "x[0] = AT(3);", True),
                "member function": ("struct Q { float d[NN]; float at(int i) const thread { return d[i]; } };",
                                    "Q q; " + fill("q.d") + "x[0] = q.at(3);", True),
            }
            disp = get_dispatcher()
            for name, (pre, body, raises) in cases.items():
                for n in (32, 33, 64):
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
                    bx, ax = disp.alloc(8)
                    ctypes.memset(ax, 0, 8)
                    disp.dispatch(pso, [bg, bx], (1, 1, 1), (1, 1, 1))
                    disp.sync()
                    x = np.ctypeslib.as_array((ctypes.c_float * 2).from_address(ax)).copy()
                    np.testing.assert_array_equal(x, [gin[3], gin.sum()], err_msg=f"{name} {n}")
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_hand_unrolled_small_arrays_stay_in_registers(self):
        from warp._src.metal_unroll_guard import guard

        src = (
            "#include <metal_stdlib>\nusing namespace metal;\n"
            "[[kernel]] void k(device float* x [[buffer(0)]]) {\n  float r[%d];\n"
            "#pragma unroll\n  for (int i = 0; i < %d; ++i) r[i] = x[i];\n  x[0] = r[3];\n}\n"
        )
        self.assertEqual(guard(src % (32, 32)), src % (32, 32))
        self.assertIn("r[(3) + __wp_oz]", guard(src % (33, 33)))


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalNativeArrayViews(unittest.TestCase):
    """Rows of kernel arrays and of struct fields handed to a native snippet.

    Newton's dense LDL factorization takes the address of ``a[world]`` in a
    ``@wp.func_native`` and builds per-world matrix views over it.
    """

    def test_views_reach_native_snippets(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            @wp.func_native("return (uint64_t)arr.data;")
            def ptr_of(arr: wp.array[float]) -> wp.uint64: ...

            @wp.func_native("return arr.data[i] + 1000.0f * arr.shape[0] + 100.0f * (arr.strides[0] / 4);")
            def peek(arr: wp.array[float], i: int) -> float: ...

            @wp.func
            def offset_ptr(arr: wp.array[float], i: int) -> wp.uint64:
                return ptr_of(arr) + wp.uint64(i) * wp.uint64(4)

            @wp.struct
            class S:
                a: wp.array2d[float]
                n: int

            def kernel(f):
                return wp.kernel(f, module="unique", enable_backward=False)

            @kernel
            def k_rows(a: wp.array2d[float], c: wp.array3d[float], s: S, o: wp.array2d[float]):
                w = wp.tid()
                v = wp.array(ptr=offset_ptr(a[w], 1), shape=(2, 2), dtype=float)
                u = wp.array(ptr=offset_ptr(o[w], 0), shape=(5,), dtype=float)
                u[0] = v[1, 1]
                u[1] = peek(a[w - 3], 1)  # negative index
                u[2] = peek(c[w, 1], 2)
                u[3] = peek(c[w][0], 3)

            @kernel
            def k_struct(a: wp.array2d[float], c: wp.array3d[float], s: S, o: wp.array2d[float]):
                w = wp.tid()
                t = float(0.0)
                for i in range(s.n):
                    t = t * 3.0 + peek(s.a[i], w)
                o[w, 0] = t
                v = wp.array(ptr=offset_ptr(s.a[w], 0), shape=(5,), dtype=float)
                v[4] = -float(w) - 1.0

            @kernel
            def k_tiles(a: wp.array2d[float], c: wp.array3d[float], s: S, o: wp.array2d[float]):
                w = wp.tid()
                v = wp.array(ptr=offset_ptr(a[w], 0), shape=(2, 2), dtype=float)
                u = wp.array(ptr=offset_ptr(o[w], 0), shape=(2, 2), dtype=float)
                t = wp.tile_load(v, shape=(2, 2))
                wp.tile_store(u, t + t)

            @kernel
            def k_either(a: wp.array2d[float], c: wp.array3d[float], s: S, o: wp.array2d[float]):
                w = wp.tid()
                r = a[w]
                if w == 1:
                    r = s.a[0]
                o[w, 0] = peek(r, 1)

            A = np.arange(1, 16, dtype=np.float32).reshape(3, 5)
            C = np.arange(24, dtype=np.float32).reshape(3, 2, 4)

            def run(k, dev):
                s = S()
                s.a = wp.array(A * 2, device=dev)
                s.n = 3
                o = wp.zeros((3, 5), dtype=float, device=dev)
                wp.launch(k, dim=3, inputs=[wp.array(A, device=dev), wp.array(C, device=dev), s, o], device=dev)
                return np.concatenate([o.numpy(), s.a.numpy()])

            for k in (k_rows, k_struct, k_tiles):
                np.testing.assert_array_equal(run(k, "metal:0"), run(k, "cpu"), err_msg=k.key)
            # a view chosen at run time has no single base array: refused
            try:
                run(k_either, "metal:0")
                raise SystemExit("k_either did not raise")
            except MetalCodegenError:
                pass
            """
        )
        _run_with_metal_native(self, snippet, timeout=120)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalStructArrayFields(unittest.TestCase):
    """Array fields of struct locals, and negative indices through array fields.

    ``s.items[i].f`` raised for a struct local (Newton's mesh recovery data).
    A negative index was not wrapped in ``s.a[-1]`` when the kernel had
    assigned ``s.a``, nor in ``s.items[-1].f`` of a struct argument: silent
    out-of-bounds reads and writes.
    """

    def test_array_fields_match_cpu(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.struct
            class Item:
                th: float
                v: wp.vec3
                k: int

            @wp.struct
            class Rec:
                keys: wp.array[int]
                items: wp.array[Item]

            @wp.struct
            class Outer:
                rec: Rec
                n: int

            @wp.struct
            class Plain:
                k: wp.array[float]
                m: wp.array2d[float]

            @wp.func
            def found(r: Rec, i: int) -> bool:
                s = r.keys[i]
                return s >= 0 and r.items[s].th > 2.0

            def kernel(f):
                return wp.kernel(f, module="unique", enable_backward=False)

            @kernel
            def k_local(d: Outer, items: wp.array[Item], a: wp.array[float], b: wp.array2d[float], o: wp.array[float]):
                i = wp.tid()
                r = d.rec
                if found(r, i):
                    o[i] = r.items[r.keys[i]].v[1] + float(r.items[i].k)

            @kernel
            def k_neg_items(d: Outer, items: wp.array[Item], a: wp.array[float], b: wp.array2d[float], o: wp.array[float]):
                i = wp.tid()
                r = d.rec
                q = Rec()
                q.items = items
                o[i] = d.rec.items[i - 4].th + 10.0 * r.items[i - 4].v[2] + 1000.0 * q.items[i - 4].th

            @kernel
            def k_neg_read(d: Outer, items: wp.array[Item], a: wp.array[float], b: wp.array2d[float], o: wp.array[float]):
                i = wp.tid()
                p = Plain(a, b)
                q = Plain()
                q.k = b[i - 4]
                o[i] = p.k[i - 4] + 10.0 * p.m[i - 4, -1] + 100.0 * p.m[i - 4][i % 2 - 2] + 1000.0 * q.k[-1]

            @kernel
            def k_neg_write(d: Outer, items: wp.array[Item], a: wp.array[float], b: wp.array2d[float], o: wp.array[float]):
                i = wp.tid()
                p = Plain()
                p.k = o
                p.k[i - 4] = float(i + 1)
                wp.atomic_add(p.k, i - 4, 2.0)

            def run(k, dev):
                data = np.zeros(4, dtype=Item.numpy_dtype())
                data["th"] = np.arange(1, 5)
                data["v"] = np.arange(12).reshape(4, 3)
                data["k"] = np.arange(4) + 7
                items = wp.array(data, dtype=Item, device=dev)
                d = Outer()
                d.rec = Rec()
                d.rec.keys = wp.array([3, -1, 2, 0], dtype=int, device=dev)
                d.rec.items = items
                a = wp.array(np.arange(1, 5, dtype=np.float32), device=dev)
                b = wp.array(np.arange(1, 9, dtype=np.float32).reshape(4, 2), device=dev)
                o = wp.zeros(4, dtype=float, device=dev)
                wp.launch(k, dim=4, inputs=[d, items, a, b, o], device=dev)
                return o.numpy()

            for k in (k_local, k_neg_items, k_neg_read, k_neg_write):
                np.testing.assert_array_equal(run(k, "metal:0"), run(k, "cpu"), err_msg=k.key)
            """
        )
        _run_with_metal_native(self, snippet, timeout=120)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalBsrCompress(unittest.TestCase):
    """``bsr_compress`` had no Metal path (Newton particle surfaces, implicit MPM, wp.fem)."""

    def test_matches_cpu_and_replays(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            import warp.sparse as sp

            rng = np.random.default_rng(0)
            modes = [
                {"inplace": inplace, "topology": topology, "structure_only": structure}
                for inplace, structure in ((True, False), (False, False), (False, True))
                for topology in ("compact", "padded")
            ]

            def make(dev, nrow, ncol, blk, off, cnt, cols, vals):
                block_type = float if blk == (1, 1) else wp.types.matrix(shape=blk, dtype=float)
                m = sp.bsr_zeros(nrow, ncol, block_type, device=dev)
                m.nnz = len(cols)
                m.offsets = wp.array(off, dtype=int, device=dev)
                m.columns = wp.array(cols, dtype=int, device=dev)
                m.values = wp.array(vals.reshape(-1) if blk == (1, 1) else vals, dtype=block_type, device=dev)
                if cnt is not None:
                    m.row_counts = wp.array(cnt, dtype=int, device=dev)
                return m

            def rows(m, with_values):
                off = m.offsets.numpy()
                cnt = np.diff(off) if m.row_counts is None else m.row_counts.numpy()
                active = np.concatenate([np.arange(o, o + c) for o, c in zip(off, cnt)]).astype(int)
                out = [off, cnt, m.columns.numpy()[active]]
                return out + ([m.values.numpy()[active]] if with_values else [])

            for case in range(12):
                nrow, ncol = int(rng.integers(1, 40)), [3, 40, 2_000_000_000][case % 3]
                blk = [(1, 1), (2, 3)][case % 2]
                sizes = rng.integers(0, 12, nrow) * (rng.random(nrow) < 0.7)
                sizes[0] = 100
                off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
                n = int(off[-1])
                cols = rng.integers(0, min(ncol, 20), n).astype(np.int32)
                bad = rng.random(n) < 0.15
                cols[bad] = rng.choice([-1, ncol, 2**31 - 1], bad.sum())
                vals = rng.normal(size=(n, *blk)).astype(np.float32)
                vals[rng.random(n) < 0.2] = 0
                cnt = np.array([rng.integers(0, s + 1) for s in sizes], dtype=np.int32) if case % 4 > 1 else None
                for mode in modes:
                    for prune in (True, False):
                        res = []
                        for dev in ("cpu", "metal:0"):
                            m = make(dev, nrow, ncol, blk, off, cnt, cols, vals)
                            sp.bsr_compress(m, prune_numerical_zeros=prune, **mode)
                            res.append(rows(m, not mode["structure_only"]))
                        for a, b in zip(*res):
                            np.testing.assert_array_equal(a, b, err_msg=f"{case} {mode} prune={prune}")

            # recorded, not run at capture time; replays on the current data
            m = make("metal:0", 2, 4, (1, 1), [0, 3, 6], None, [2, 0, 2, 1, 1, 3], np.arange(1, 7, dtype=np.float32))
            with wp.ScopedDevice("metal:0"):
                with wp.ScopedCapture() as capture:
                    sp.bsr_compress(m, inplace=True)
            np.testing.assert_array_equal(m.offsets.numpy(), [0, 3, 6])
            m.offsets.assign(np.array([0, 4, 6], dtype=np.int32))
            m.columns.assign(np.array([3, 1, 3, 7, 0, 2], dtype=np.int32))
            m.values.assign(np.array([1, 2, 3, 9, 5, 0], dtype=np.float32))
            wp.capture_launch(capture.graph)
            np.testing.assert_array_equal(m.offsets.numpy(), [0, 2, 3])
            np.testing.assert_array_equal(m.columns.numpy()[:3], [1, 3, 0])
            np.testing.assert_array_equal(m.values.numpy()[:3], [2, 4, 5])
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
