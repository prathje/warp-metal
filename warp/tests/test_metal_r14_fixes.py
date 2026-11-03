# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal r14 fixes: ``reversed(range(...))`` inside ``@wp.func`` and MSL determinism.

* ``reversed(range(...))`` in a ``@wp.func`` raised ``MetalCodegenError``
  ("remaining Warp intrinsic wp::range") because only the kernel's own body
  had its ``wp::iter_reverse`` lowered. The tests compare forward results and
  gradients bit for bit against the CPU.
* The generated MSL (and with it the Metal artifact / PSO cache keys) depended
  on ``PYTHONHASHSEED``: the loop-carried copies of unrolled-loop iterator
  constants came out in set order. The test generates MSL in subprocesses with
  different seeds and requires byte-identical source and equal cache keys.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native

_REV_FUNC_COMMON = """
import numpy as np

N = 23

@wp.func
def widx(i: int):
    return ((i % N) + N) % N

@wp.func
def rev_rt(x: wp.array[float], t: int, a: int, b: int, s: int):
    acc = float(0.0)
    for i in reversed(range(a, b, s)):
        acc = acc * 0.5 + x[t * N + widx(i)] * float(widx(i) + 1)
    return acc

@wp.func
def rev_static3(x: wp.array[float], t: int, a: int, b: int, s: int):
    acc = float(0.0)
    for i in reversed(range(a, b, -3)):
        acc = acc * 0.5 + x[t * N + widx(i)] * float(widx(i) + 1)
    for i in reversed(range(a, b, 2)):
        acc = acc * 0.25 + x[t * N + widx(i + 7)]
    for i in reversed(range(b)):
        acc = acc * 0.75 + x[t * N + widx(i + 3)]
    return acc

@wp.func
def rev_nested(x: wp.array[float], t: int, a: int, b: int, s: int):
    acc = float(0.0)
    last = int(0)
    for j in range(0, 3):
        for i in reversed(range(a, b + j, s)):
            acc = acc * 0.75 + x[t * N + widx(i * 3 + j)]
            last = i
    return acc + float(last)

@wp.func
def calls_rev(x: wp.array[float], t: int, a: int, b: int, s: int):
    acc = float(0.0)
    for j in range(2):
        acc += rev_rt(x, t, a + j, b, s) * float(j + 1)
    return acc
"""


def _rev_func_snippet(kernels_src, steps):
    return (
        _REV_FUNC_COMMON
        + textwrap.dedent(kernels_src)
        + textwrap.dedent(
            f"""
            cases = [(a, b, s) for a in range(-6, 7) for b in range(-6, 7) for s in {steps!r}]
            n = len(cases)
            for kern in KERNELS:
                for backward in (False, True):
                    out = {{}}
                    for dev in ("cpu", "metal:0"):
                        rng = np.random.default_rng(3)
                        A, B, S = (wp.array([c[j] for c in cases], dtype=int, device=dev) for j in range(3))
                        x = wp.array(rng.integers(1, 9, N * n).astype(np.float32), device=dev, requires_grad=True)
                        y = wp.zeros(n, dtype=float, device=dev, requires_grad=True)
                        tape = wp.Tape()
                        with tape:
                            wp.launch(kern, dim=n, inputs=[A, B, S, x, y], device=dev)
                        if backward:
                            tape.backward(grads={{y: wp.array(rng.integers(1, 4, n).astype(np.float32), device=dev)}})
                        out[dev] = (y.numpy().view(np.uint32), x.grad.numpy().view(np.uint32))
                    msg = f"{{kern.key}} backward={{backward}}"
                    np.testing.assert_array_equal(out["metal:0"][0], out["cpu"][0], err_msg=msg)
                    np.testing.assert_array_equal(out["metal:0"][1], out["cpu"][1], err_msg=msg)
                    assert np.count_nonzero(out["cpu"][0]) > n // 4, msg
            """
        )
    )


# Several unrolled static loops leave iterator constants behind that a later
# dynamic loop reassigns (the pattern of Newton Kamino's narrow phase); Warp's
# IR copies each of them before the loop.
_DETERMINISM_SCRIPT = """
import hashlib, json, sys
import warp as wp
wp.config.enable_metal = True
wp.config.quiet = True
wp.init()
from warp._src import codegen_metal as cm

@wp.func
def carried(n: int, x: wp.array[float]):
    acc = float(0.0)
    for a in range(2):
        acc += x[a]
    for b in range(2):
        acc += x[b]
    for c in range(2):
        acc += x[c]
    for d in range(2):
        acc += x[d]
    for e in range(2):
        acc += x[e]
    for k in range(n):
        a = a + 1
        b = b + 2
        c = c + 3
        d = d + 4
        e = e + 5
        acc += float(a * b - c + d * e)
    return acc

@wp.kernel(module="unique")
def k_carried_func(n: int, x: wp.array[float], y: wp.array[float]):
    y[wp.tid()] = carried(n, x)

@wp.kernel(module="unique")
def k_carried_inline(n: int, x: wp.array[float], y: wp.array[float]):
    acc = float(0.0)
    for p in range(3):
        acc += x[p]
    for q in range(3):
        acc += x[q]
    for r in range(3):
        acc += x[r]
    for k in range(n):
        p = p * 2
        q = q + p
        r = r - q
        acc += float(p + q + r)
    y[wp.tid()] = acc

@wp.func
def rev_in_func(x: wp.array[float], a: int, b: int, s: int):
    acc = float(0.0)
    for i in reversed(range(a, b, s)):
        acc = acc * 0.5 + x[i]
    return acc

@wp.kernel(module="unique")
def k_mixed(n: int, x: wp.array[float], y: wp.array[float]):
    t = wp.tid()
    v = wp.vec3(x[0], x[1], x[2])
    acc = carried(n, x) + rev_in_func(x, 0, n, 1)
    for i in range(n):
        v = v * 0.5 + wp.vec3(x[i], 0.0, 1.0)
    y[t] = acc + wp.length(v)

out = {}
for k in (k_carried_func, k_carried_inline, k_mixed):
    for adjoint in (False, True):
        art = cm.generate_msl_kernel(k, adjoint=adjoint, grad_args=("x", "y") if adjoint else ())
        src = (art.header or "") + "\\n" + (art.source or "")
        out[f"{k.key}.{adjoint}"] = [hashlib.sha256(src.encode()).hexdigest(), cm._artifact_cache_key(k, k.adj)]
print("RESULT " + json.dumps(out, sort_keys=True))
"""


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR14Fixes(unittest.TestCase):
    def test_reversed_range_in_func_runtime_step_matches_cpu(self):
        kernels = """
        @wp.kernel(module="unique")
        def k_rt(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            y[t] = rev_rt(x, t, A[t], B[t], S[t])

        @wp.kernel(module="unique")
        def k_nested(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            y[t] = rev_nested(x, t, A[t], B[t], S[t])

        # the same functions again, from a second kernel, called inside loops
        @wp.kernel(module="unique")
        def k_loops(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            acc = float(0.0)
            for q in reversed(range(3)):
                acc = acc * 0.5 + rev_rt(x, t, A[t] + q, B[t], S[t])
            for q in range(S[t] + 2, 2, -1):
                acc += calls_rev(x, t, A[t], B[t] - q, S[t])
            y[t] = acc + rev_nested(x, t, B[t], A[t], -S[t])

        KERNELS = (k_rt, k_nested, k_loops)
        """
        snippet = _rev_func_snippet(kernels, (-5, -3, -2, -1, 0, 1, 2, 3, 5))
        _run_with_metal_native(self, snippet, timeout=900)

    def test_reversed_range_in_func_static_step_matches_cpu(self):
        kernels = """
        @wp.kernel(module="unique")
        def k_static(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            y[t] = rev_static3(x, t, A[t], B[t], S[t])

        @wp.kernel(module="unique")
        def k_static_twice(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            y[t] = rev_static3(x, t, A[t], B[t], S[t]) + 2.0 * rev_static3(x, t, B[t], A[t], S[t])

        KERNELS = (k_static, k_static_twice)
        """
        snippet = _rev_func_snippet(kernels, (0,))
        _run_with_metal_native(self, snippet, timeout=600)

    def test_reversed_range_in_func_overloads_generics_custom_grad_match_cpu(self):
        # Function shapes the lowering must resolve against the callee's own
        # constants: closure-captured steps, a func-local constant step while
        # the caller has a same-named constant, overloads of one name, a
        # generic func instantiated for float and vec3, and a @wp.func_grad
        # whose custom adjoint iterates reversed ranges inside a kernel loop.
        kernels = """
        from typing import Any

        def make_rev(step):
            @wp.func
            def f(x: wp.array[float], t: int, a: int, b: int):
                acc = float(0.0)
                for i in reversed(range(a, b, step)):
                    acc = acc * 0.5 + x[t * N + widx(i)] * float(widx(i) + 1)
                return acc
            return f

        rev_p2 = make_rev(2)
        rev_m3 = make_rev(-3)

        @wp.func
        def rev_local(x: wp.array[float], t: int, a: int, b: int):
            s = 3
            acc = float(0.0)
            for i in reversed(range(a, b, s)):
                acc = acc * 0.5 + x[t * N + widx(i)]
            return acc

        @wp.func
        def rev_ov(x: wp.array[float], t: int, a: int, b: int):
            acc = float(0.0)
            for i in reversed(range(a, b, -2)):
                acc = acc * 0.5 + x[t * N + widx(i)]
            return acc

        @wp.func
        def rev_ov(x: wp.array[float], t: int, a: int, b: int, s: int):
            acc = float(0.0)
            for i in reversed(range(a, b, s)):
                acc = acc * 0.25 + x[t * N + widx(i + 1)]
            return acc

        @wp.func
        def rev_gen(v: Any, x: wp.array[float], t: int, a: int, b: int, s: int):
            acc = v * 0.0
            for i in reversed(range(a, b, s)):
                acc = acc * 0.5 + v * x[t * N + widx(i)]
            return acc

        @wp.func
        def cg(v: float, a: int, b: int, s: int):
            acc = float(0.0)
            for i in range(a, b, s):
                acc += v * float(widx(i) + 1)
            return acc

        @wp.func_grad(cg)
        def adj_cg(v: float, a: int, b: int, s: int, adj_ret: float):
            c = float(1.0)
            for i in reversed(range(a, b, s)):
                wp.adjoint[v] += adj_ret * c * float(widx(i) + 1)
                c = c * 0.5
            for i in reversed(range(a, b, -2)):
                wp.adjoint[v] += adj_ret * 0.25 * float(i)

        @wp.kernel(module="unique")
        def k_shapes(A: wp.array[int], B: wp.array[int], S: wp.array[int], x: wp.array[float], y: wp.array[float]):
            t = wp.tid()
            s = -1
            acc = rev_p2(x, t, A[t], B[t]) + 3.0 * rev_m3(x, t, B[t], A[t]) + rev_local(x, t, A[t], B[t])
            for i in reversed(range(A[t], B[t], s)):
                acc += x[t * N + widx(i)] * 0.125
            acc += rev_ov(x, t, A[t], B[t]) + rev_ov(x, t, B[t], A[t], S[t])
            v = rev_gen(wp.vec3(1.0, 2.0, 3.0), x, t, B[t], A[t], S[t])
            acc += rev_gen(1.5, x, t, A[t], B[t], S[t]) + v[0] + v[1] + v[2]
            for j in range(3):
                acc += cg(x[t * N + j], A[t], B[t], S[t]) + 2.0 * cg(x[t * N + j + 5], B[t], A[t], S[t])
            y[t] = acc

        KERNELS = (k_shapes,)
        """
        snippet = _rev_func_snippet(kernels, (-3, -1, 0, 2))
        _run_with_metal_native(self, snippet, timeout=600)

    def test_msl_and_cache_keys_independent_of_hash_seed(self):
        with tempfile.TemporaryDirectory(prefix="warp_metal_r14_det_") as tmp:
            path = os.path.join(tmp, "det.py")
            with open(path, "w") as f:
                f.write(_DETERMINISM_SCRIPT)
            results = {}
            for seed in ("0", "1", "12345"):
                env = dict(os.environ)
                env["PYTHONHASHSEED"] = seed
                env["WARP_CACHE_PATH"] = os.path.join(tmp, f"kcache_{seed}")
                env["WARP_METAL_PSO_ARCHIVE"] = "0"
                proc = subprocess.run(
                    [sys.executable, path], check=False, capture_output=True, text=True, timeout=600, env=env
                )
                self.assertEqual(proc.returncode, 0, f"seed {seed}\n{proc.stdout}\n{proc.stderr}")
                line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
                self.assertEqual(len(line), 1, proc.stdout)
                results[seed] = json.loads(line[0][len("RESULT ") :])
            ref = results["0"]
            self.assertEqual(len(ref), 6)
            for key, (_src_hash, cache_key) in ref.items():
                self.assertIsNotNone(cache_key, key)
            for seed, res in results.items():
                self.assertEqual(res, ref, f"MSL or cache key differs between PYTHONHASHSEED=0 and {seed}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
