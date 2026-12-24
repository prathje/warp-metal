# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: ``@wp.func_native`` snippets that compute in ``double``, and ``wp.eig3`` on ``mat33d``.

MSL has no ``double``. A snippet's double-precision locals are lowered to
exact emulated binary64 (``wp_native_f64`` in ``codegen_metal.py``), so the
result is bit-identical to the CPU branch of the snippet. Whatever cannot be
evaluated exactly (``sin``, ``pow``, ...) raises instead of dropping to float.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import (
    _has_mlx,
    _is_apple_silicon,
    _run_with_metal_enabled,
    _run_with_metal_native,
)

# Newton's ``_quat_rotate_exact`` (newton/_src/solvers/mujoco/kernels.py),
# with the CUDA branch cut to a line that must not reach the Metal compiler.
_QUAT_ROTATE = '''
import numpy as np

@wp.func_native("""
auto rotate_f64 = [](float x, float y, float z, float w, float a, float b, float c) -> wp::vec3 {
    double ux = x, uy = y, uz = z, uw = w, va = a, vb = b, vc = c;
    double n = ux * ux + uy * uy + uz * uz + uw * uw;
    if (n == 0.0) return wp::vec3(a, b, c);  // no rotation instead of NaN
    double cx = uy * vc - uz * vb, cy = uz * va - ux * vc, cz = ux * vb - uy * va;
    double tx = uw * cx + (uy * cz - uz * cy), ty = uw * cy + (uz * cx - ux * cz), tz = uw * cz + (ux * cy - uy * cx);
    double s = 2.0 / n;
    return wp::vec3((float)(va + s * tx), (float)(vb + s * ty), (float)(vc + s * tz));
};
#if !defined(__CUDACC__)
return rotate_f64(x, y, z, w, a, b, c);
#else
float m = __fmul_rn(x, y);
return wp::vec3(m, sin(1.0), pow(2.0, 0.5));
#endif
""")
def rotate(x: float, y: float, z: float, w: float, a: float, b: float, c: float) -> wp.vec3: ...
'''


class TestMetalNativeDoubleRules(unittest.TestCase):
    """Pure-Python checks of the lowering (no GPU needed)."""

    def test_active_code(self):
        from warp._src.codegen_metal import _native_active_code  # noqa: PLC0415

        body = textwrap.dedent(
            """\
            #if defined(__CUDACC__) && defined(__CUDA_ARCH__)
            cuda
            #if FOO
            nested
            #endif
            #elif !defined __CUDA_ARCH__
            host // comment
            #else
            other
            #endif
            #ifndef __CUDACC__
            host2 /* a
            b */ tail
            #endif
            #ifdef __CUDA_ARCH__
            cuda2
            #endif
            #if FOO > 1
            maybe
            #else
            maybe2
            #endif
            end"""
        )
        got = [ln.strip() for ln in _native_active_code(body).split("\n") if ln.strip()]
        self.assertEqual(got, ["host", "host2   tail", "#if FOO > 1", "maybe", "#else", "maybe2", "#endif", "end"])

    def test_untouched_without_active_double(self):
        from warp._src.codegen_metal import _native_lower_double  # noqa: PLC0415

        for body in (
            "return x * 0.5;",
            "// computed in double on CUDA\nreturn x * 0.5;",
            "#if defined(__CUDA_ARCH__)\ndouble y = x; return y;\n#else\nreturn x * 0.5f;\n#endif",
        ):
            self.assertEqual(_native_lower_double(body, "f"), body)

    def test_inexact_literal_is_double(self):
        from warp._src.codegen_metal import _native_lower_double  # noqa: PLC0415

        for body in ("return x * 0.1;", "float k = 1e-6; return x > k;", "return x < 1e300;"):
            self.assertIn("wp_native_f64_lit(", _native_lower_double(body, "f"))
        for body in (
            "return x * 0.1f + 0.5 - 2.;",
            "// 0.1\nreturn x;",
            "#ifdef __CUDACC__\nreturn 0.1;\n#endif\nreturn x;",
        ):
            self.assertEqual(_native_lower_double(body, "f"), body)

    def test_literals(self):
        from warp._src.codegen_metal import _native_lower_double  # noqa: PLC0415

        out = _native_lower_double("double y = 0.1 + 1.f + 2.5e-3f + 1e3 + 0x10 + v.x0 + 0x1p-1;", "f")
        self.assertIn("wp_native_f64_lit(0x3fb999999999999aUL) + 1.f + 2.5e-3f", out)
        self.assertIn("wp_native_f64_lit(0x408f400000000000UL) + 0x10 + v.x0", out)
        self.assertIn("wp_native_f64_lit(0x3fe0000000000000UL);", out)

    def test_inexact_functions_raise(self):
        from warp._src.codegen_metal import MetalCodegenError, _native_lower_double  # noqa: PLC0415

        for call in ("sin(y)", "::pow(y, 2.0)", "exp(y)", "fmod(y, 2.0)", "atan2(y, y)"):
            with self.assertRaisesRegex(MetalCodegenError, "computes in 'double'"):
                _native_lower_double(f"double y = x; return (float){call};", "f")
        with self.assertRaisesRegex(MetalCodegenError, "long double"):
            _native_lower_double("long double y = x; return (float)y;", "f")
        # No space before the call, a local function hiding the library's, and Warp's vector functions.
        for body in (
            "double y = 1; return y>sin(x) ? 1.0f : 2.0f;",
            "double y = 1; return i>0?y:exp(x);",
            "double y = length(v); return (float)y;",
        ):
            with self.assertRaisesRegex(MetalCodegenError, "computes in 'double'"):
                _native_lower_double(body, "f")
        with self.assertRaisesRegex(MetalCodegenError, "local name"):
            _native_lower_double("auto floor = [](double v) { return v * 2; }; return (float)floor(x);", "f")

    def test_continued_line_comment(self):
        from warp._src.codegen_metal import _native_active_code  # noqa: PLC0415

        got = _native_active_code("double a = x; // note \\\n a = 7.0;\n return a;")
        self.assertEqual(got.split(), "double a = x; return a;".split())
        got = _native_active_code("#if defined(__CUDACC__) || \\\n defined(__CUDA_ARCH__)\nc\n#else\nh\n#endif")
        self.assertEqual(got, "h")

    def test_vector_functions_are_warps(self):
        from warp._src.codegen_metal import _native_lower_double  # noqa: PLC0415

        self.assertIn("= wp::dot(a, b)", _native_lower_double("double y = dot(a, b);", "f"))
        body = "auto dot = [](float p, float q) { return p; }; double y = dot(a, b);"
        self.assertIn("= dot(a, b)", _native_lower_double(body, "f"))

    def test_softfloat_source_salts_artifact_cache(self):
        import builtins  # noqa: PLC0415
        from unittest import mock  # noqa: PLC0415

        from warp._src import codegen_metal  # noqa: PLC0415

        opened = []
        real_open = builtins.open

        def spy(path, *args, **kwargs):
            opened.append(str(path))
            return real_open(path, *args, **kwargs)

        with mock.patch.object(codegen_metal, "_codegen_source_hash_cached", None), mock.patch("builtins.open", spy):
            codegen_metal._codegen_source_hash()
        self.assertTrue(any(p.endswith("softfloat64.metal") for p in opened), opened)


@unittest.skipUnless(_is_apple_silicon() and _has_mlx(), "Requires Apple Silicon and mlx")
class TestMetalNativeDouble(unittest.TestCase):
    def test_quat_rotate_matches_cpu_bitwise(self):
        body = _QUAT_ROTATE + textwrap.dedent(
            """
            @wp.kernel
            def k(q: wp.array[wp.quat], v: wp.array[wp.vec3], o: wp.array[wp.vec3]):
                i = wp.tid()
                a, b = q[i], v[i]
                o[i] = rotate(a[0], a[1], a[2], a[3], b[0], b[1], b[2])

            n = 20000
            rng = np.random.default_rng(0)
            q = rng.normal(size=(n, 4))
            q /= np.linalg.norm(q, axis=1)[:, None]
            q[: n // 4] *= rng.uniform(0.1, 3.0, size=(n // 4, 1))
            q[:4] = [(0, 0, 0, 0), (0, 0, 0, 2), (1e-20, 0, 0, 1e-22), (1e18, 1e18, 0, 1e18)]
            v = rng.normal(size=(n, 3)) * 10.0 ** rng.uniform(-6, 4, size=(n, 1))
            res = {}
            for d in ("cpu", "metal:0"):
                o = wp.zeros(n, dtype=wp.vec3, device=d)
                args = [wp.array(q, dtype=wp.quat, device=d), wp.array(v, dtype=wp.vec3, device=d)]
                wp.launch(k, dim=n, inputs=args, outputs=[o], device=d)
                res[d] = o.numpy()
            np.testing.assert_array_equal(res["cpu"].view(np.uint32), res["metal:0"].view(np.uint32))
            # float32 arithmetic would not give this: the length is kept to the final rounding
            assert np.abs(np.linalg.norm(res["cpu"], axis=1) / np.linalg.norm(v, axis=1) - 1.0).max() < 2e-7
            """
        )
        _run_with_metal_native(self, body)
        _run_with_metal_enabled(self, body)

    def test_usual_arithmetic_conversions_match_cpu(self):
        # No ``wp::`` name in the snippet, mixed operand types, compound
        # assignment to both double and float, casts, arrays, math functions,
        # an unsuffixed literal that is inexact in float, a [&] lambda.
        body = textwrap.dedent(
            '''
            import numpy as np

            @wp.func_native("""
            constexpr double tenth = 0.1;
            double acc[3] = {x, y, 1.0};
            int count = 0;
            auto push = [&](double v) { acc[count % 3] += v; ++count; };
            for (int j = 0; j < n; ++j) {
                push(x * tenth);
                push(j * y - 1e-3);
                push(-acc[0] / (3 + j));
            }
            float f = 0.25f;
            f += acc[1] * 1e-8;
            f *= 1.0 / 3.0;
            double r = sqrt(fabs(acc[0])) + floor(acc[1]) - ceil(acc[2]) + trunc(x * 7.3) + fma(acc[0], acc[1], -acc[2]);
            if (r > 0.5 && !(r == y) && 2 < r) r -= x; else r = r * 2;
            int whole = (int)(r * 16);
            r += static_cast<double>(whole) / 1024 + double(x) * y;
            return (float)r + f;
            """)
            def mixed(x: float, y: float, n: int) -> float: ...

            @wp.kernel
            def k(x: wp.array[float], y: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                o[i] = mixed(x[i], y[i], i % 5)

            n = 4096
            rng = np.random.default_rng(1)
            x, y = (rng.normal(size=(2, n)) * 30.0).astype(np.float32)
            res = {}
            for d in ("cpu", "metal:0"):
                o = wp.zeros(n, dtype=float, device=d)
                args = [wp.array(x, dtype=float, device=d), wp.array(y, dtype=float, device=d)]
                wp.launch(k, dim=n, inputs=args, outputs=[o], device=d)
                res[d] = o.numpy()
            assert np.isfinite(res["cpu"]).all()
            np.testing.assert_array_equal(res["cpu"].view(np.uint32), res["metal:0"].view(np.uint32))
            '''
        )
        _run_with_metal_native(self, body)

    def test_float_function_of_a_double_never_narrows_silently(self):
        # ``sqrtf(double)`` converts on CPU; here the overload is ambiguous
        # and the MSL compiler rejects it, unless the snippet casts.
        body = textwrap.dedent(
            '''
            import numpy as np

            def make(expr):
                @wp.func_native(f"double y = x; y = y * y; return {expr};")
                def f(x: float) -> float: ...

                @wp.kernel(module="unique")
                def k(x: wp.array[float], o: wp.array[float]):
                    o[wp.tid()] = f(x[wp.tid()])

                return k

            def run(expr, d):
                x = wp.array([1.1, 2.3, 7.7], dtype=float, device=d)
                o = wp.zeros(3, dtype=float, device=d)
                wp.launch(make(expr), dim=3, inputs=[x], outputs=[o], device=d)
                return o.numpy()

            for expr in ("sqrtf((float)y)", "(float)sqrt(x)", "sqrt(y)"):
                np.testing.assert_array_equal(run(expr, "cpu"), run(expr, "metal:0"))
            for expr in ("sqrtf(y)", "(float)sin(y)"):
                try:
                    run(expr, "metal:0")
                except Exception:
                    continue
                raise AssertionError(expr + " compiled on Metal")
            '''
        )
        _run_with_metal_native(self, body)

    def test_float64_parameters(self):
        # ``float64`` parameters are data: rejected by default, exact under
        # ``metal_fp64 = "emulate"`` (Newton's ``_edge_volume_sign``).
        body = textwrap.dedent(
            '''
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            @wp.func_native("""
            double acc = 0.0;
            auto product = [&](double xy, double z) {
                double hi = xy * z;
                acc += hi + ::fma(xy, z, -hi);
            };
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3, k = (i + 2) % 3;
                product(a[j] * b[k], c[i]);
                product(a[k] * b[j], -c[i]);
            }
            return i0 ? acc : 0.0;
            """)
            def triple(a: wp.vec3d, b: wp.vec3d, c: wp.vec3d, i0: int) -> wp.float64: ...

            @wp.kernel
            def k(p: wp.array2d[wp.vec3], o: wp.array[float]):
                i = wp.tid()
                o[i] = float(triple(wp.vec3d(p[i, 0]), wp.vec3d(p[i, 1]), wp.vec3d(p[i, 2]), i))

            p = np.random.default_rng(2).normal(size=(500, 3, 3)).astype(np.float32)

            def run(d):
                o = wp.zeros(500, dtype=float, device=d)
                wp.launch(k, dim=500, inputs=[wp.array(p, dtype=wp.vec3, device=d)], outputs=[o], device=d)
                return o.numpy()

            ref = run("cpu")
            try:
                run("metal:0")
                raise AssertionError("expected MetalCodegenError")
            except MetalCodegenError:
                pass
            wp.config.metal_fp64 = "emulate"
            np.testing.assert_array_equal(ref.view(np.uint32), run("metal:0").view(np.uint32))
            assert np.abs(ref[1:]).min() > 0.0
            '''
        )
        _run_with_metal_native(self, body)

    def test_conversion_edges_match_cpu(self):
        # double -> float just above half the smallest subnormal, and
        # double -> uint64 from 2^63 up.
        body = textwrap.dedent(
            '''
            import numpy as np

            @wp.func_native("double y = x; y = y * scale; y = y * 1e-30; return (float)y;")
            def tiny(x: float, scale: float) -> float: ...

            @wp.func_native("""
            double y = x; y = y * 4294967296.0 * 4294967296.0;
            unsigned long long a = y;
            uint64_t b = (uint64_t)y;
            return a == b ? a : 0;
            """)
            def big(x: float) -> wp.uint64: ...

            @wp.kernel
            def k(x: wp.array[float], o: wp.array[float], u: wp.array[wp.uint64]):
                i = wp.tid()
                o[i] = tiny(x[i], 1.4e-15)
                u[i] = big(x[i])

            x = np.linspace(0.0, 0.9999, 4096, dtype=np.float32)
            res = {}
            for d in ("cpu", "metal:0"):
                o, u = wp.zeros(4096, dtype=float, device=d), wp.zeros(4096, dtype=wp.uint64, device=d)
                wp.launch(k, dim=4096, inputs=[wp.array(x, dtype=float, device=d)], outputs=[o, u], device=d)
                res[d] = (o.numpy().view(np.uint32), u.numpy())
            np.testing.assert_array_equal(res["cpu"][0], res["metal:0"][0])
            np.testing.assert_array_equal(res["cpu"][1], res["metal:0"][1])
            assert (res["cpu"][0] == 1).any() and (res["cpu"][0] == 0).any()
            assert (res["cpu"][1] >= 2**63).any()
            '''
        )
        _run_with_metal_native(self, body)

    def test_float64_signature_without_double_local(self):
        # ``float64`` parameters make a snippet double even if it never says so.
        body = textwrap.dedent(
            '''
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            wp.config.metal_fp64 = "emulate"

            @wp.func_native("float f = a; return i > 0 ? a * 0.1 + b / 3 - f : 0.1;")
            def mix(a: wp.float64, b: wp.float64, i: int) -> wp.float64: ...

            @wp.func_native("return sin(a);")
            def sine(a: wp.float64) -> wp.float64: ...

            @wp.kernel(module="unique")
            def k(x: wp.array[float], o: wp.array[wp.float64]):
                i = wp.tid()
                o[i] = mix(wp.float64(x[i]) / wp.float64(7.0), wp.float64(x[i]), i)

            @wp.kernel(module="unique")
            def ks(x: wp.array[float], o: wp.array[wp.float64]):
                o[wp.tid()] = sine(wp.float64(x[wp.tid()]))

            x = np.random.default_rng(5).normal(size=1024).astype(np.float32)

            def run(kernel, d):
                o = wp.zeros(1024, dtype=wp.float64, device=d)
                wp.launch(kernel, dim=1024, inputs=[wp.array(x, dtype=float, device=d)], outputs=[o], device=d)
                return o.numpy().view(np.uint64)

            np.testing.assert_array_equal(run(k, "cpu"), run(k, "metal:0"))
            try:
                run(ks, "metal:0")
                raise AssertionError("fp32 sin of a double")
            except MetalCodegenError:
                pass
            '''
        )
        _run_with_metal_native(self, body)

    def test_inexact_literal_matches_cpu(self):
        # ``x * 0.1`` is a double product even if the snippet never says ``double``.
        body = textwrap.dedent(
            '''
            import numpy as np

            @wp.func_native("constexpr float k = 0.7; return x > 0.1 ? x * 0.1 + k : x / 3e-7;")
            def f(x: float) -> float: ...

            @wp.kernel
            def k(x: wp.array[float], o: wp.array[float]):
                o[wp.tid()] = f(x[wp.tid()])

            x = np.random.default_rng(6).normal(size=4096).astype(np.float32)
            x[0] = 0.1  # above the double 0.1, equal to 0.1f
            res = []
            for d in ("cpu", "metal:0"):
                o = wp.zeros(4096, dtype=float, device=d)
                wp.launch(k, dim=4096, inputs=[wp.array(x, dtype=float, device=d)], outputs=[o], device=d)
                res.append(o.numpy().view(np.uint32))
            np.testing.assert_array_equal(*res)
            '''
        )
        _run_with_metal_native(self, body)

    def test_bit_scan_builtins_match_cpu(self):
        # mujoco_warp's ``ctz64`` / ``clz64`` (sparse tile Cholesky) and
        # Kamino's bit sets: ``long long`` and ``__builtin_*ll``.
        body = textwrap.dedent(
            '''
            import numpy as np

            @wp.func_native("""
            #if defined(__CUDA_ARCH__)
            return __ffsll((long long)x) - 1;
            #else
            return __builtin_ctzll((unsigned long long)x);
            #endif
            """)
            def ctz64(x: wp.uint64) -> int: ...

            @wp.func_native("return __builtin_clzll((unsigned long long)x);")
            def clz64(x: wp.uint64) -> int: ...

            @wp.func_native("""
            long long s = (long long)x;
            unsigned int lo = (unsigned int)x | 1u;
            int n = __builtin_popcountll((unsigned long long)x) * 1000 + __builtin_ffsll(s >> 3);
            return n * 100 + __builtin_clz(lo) + __builtin_ctz(lo) + __builtin_popcount(lo) + __builtin_ffs((int)lo);
            """)
            def mix(x: wp.uint64) -> int: ...

            @wp.kernel
            def k(x: wp.array[wp.uint64], o: wp.array2d[int]):
                i = wp.tid()
                o[i, 0] = ctz64(x[i])
                o[i, 1] = clz64(x[i])
                o[i, 2] = mix(x[i])

            x = np.random.default_rng(4).integers(1, 2**63, size=1024, dtype=np.uint64)
            x[:64] = np.uint64(1) << np.arange(64, dtype=np.uint64)
            x[64:128] = x[64:128] >> np.arange(64, dtype=np.uint64) | np.uint64(1)
            res = {}
            for d in ("cpu", "metal:0"):
                o = wp.zeros((1024, 3), dtype=int, device=d)
                wp.launch(k, dim=1024, inputs=[wp.array(x, dtype=wp.uint64, device=d)], outputs=[o], device=d)
                res[d] = o.numpy()
            np.testing.assert_array_equal(res["cpu"], res["metal:0"])
            np.testing.assert_array_equal(res["cpu"][:64, 0], np.arange(64))
            '''
        )
        _run_with_metal_native(self, body)

    def test_eig3_float64_matches_cpu_bitwise(self):
        # Newton's ``_eig_inertia``: normalize, decompose in float64, scale
        # back. The double config runs 8 Jacobi sweeps instead of 4.
        body = textwrap.dedent(
            """
            import numpy as np

            wp.config.metal_fp64 = "emulate"

            @wp.kernel
            def k(a: wp.array[wp.mat33], d: wp.array[wp.vec3], q: wp.array[wp.mat33], dd: wp.array[wp.vec3d]):
                i = wp.tid()
                scale = wp.float64(wp.max(wp.abs(a[i][0, 0]), wp.abs(a[i][1, 1])))
                vectors, values = wp.eig3(wp.mat33d(a[i]) / scale)
                d[i] = wp.vec3(values * scale)
                q[i] = wp.mat33(vectors)
                dd[i] = values

            n = 4096
            rng = np.random.default_rng(3)
            a = rng.normal(size=(n, 3, 3)) * 10.0 ** rng.uniform(-3, 2, size=(n, 1, 1))
            a = a @ a.transpose(0, 2, 1)
            a[0], a[1] = np.eye(3), np.diag([1.0, 2.0, 3.0])
            a = a.astype(np.float32)
            a = np.tril(a) + np.tril(a, -1).transpose(0, 2, 1)
            res = {}
            for dev in ("cpu", "metal:0"):
                out = [wp.zeros(n, dtype=t, device=dev) for t in (wp.vec3, wp.mat33, wp.vec3d)]
                wp.launch(k, dim=n, inputs=[wp.array(a, dtype=wp.mat33, device=dev)], outputs=out, device=dev)
                res[dev] = [o.numpy() for o in out]
            for c, m in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(c.tobytes(), m.tobytes())
            ref = np.sort(np.linalg.eigvalsh(a.astype(np.float64)), axis=1)
            assert (np.abs(np.sort(res["cpu"][0], axis=1) - ref).max(axis=1) <= 2e-7 * ref[:, 2]).all()
            """
        )
        _run_with_metal_native(self, body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
