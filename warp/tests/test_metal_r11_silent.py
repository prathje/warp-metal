# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Two silent wrong results on Metal, CPU vs Metal.

- Composite atomics (``old = wp.atomic_add(vec3_array, i, v)``, mat arrays,
  sub / min / max / bitwise) returned zeros or garbage: the per-component
  atomics discarded their results.
- Tile kernels launched with an explicit lane dim
  (``wp.launch(k, dim=(n, 32), block_dim=32)``) folded the lane away, so scalar
  code saw ``lane == 0`` only and ran once per block, while CPU (and CUDA)
  run it on every lane.
"""

import os
import subprocess
import sys
import tempfile
import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon


def _run_metal(test_case, snippet: str, native: bool, timeout: int = 600):
    """Run a snippet in a fresh process with native dispatch on or off (MLX path)."""
    code = (
        "import warp as wp\n"
        "wp.config.enable_metal = True\n"
        f"wp.config.metal_native_dispatch = {native}\n"
        "wp.init()\n" + snippet
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, prefix="warp_metal_r11s_") as f:
        f.write(code)
        path = f.name
    try:
        result = subprocess.run([sys.executable, path], check=False, capture_output=True, text=True, timeout=timeout)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    test_case.assertEqual(
        result.returncode,
        0,
        f"native={native}: subprocess exited with {result.returncode}\n--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}",
    )


_COMMON = textwrap.dedent(
    """
    import numpy as np

    TAG = int(wp.config.metal_native_dispatch)

    def spd(rng, n):
        b = rng.standard_normal((n, n)) * 0.3
        return (b @ b.T + n * np.eye(n)).astype(np.float32)

    def compare(launch, atol=1e-5):
        ref = launch("cpu")
        got = launch("metal:0")
        for i, (g, r) in enumerate(zip(got, ref)):
            np.testing.assert_allclose(g, r, atol=atol, rtol=1e-5, err_msg=f"output {i}")
    """
)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR11Silent(unittest.TestCase):
    def test_composite_atomics_return_previous_value(self):
        snippet = _COMMON + textwrap.dedent(
            """
            mat23 = wp.types.matrix(shape=(2, 3), dtype=wp.float32)

            def make(dtype, op, val):
                @wp.func
                def fn(a: wp.array(dtype=dtype), i: int, v: dtype):
                    if wp.static(op == "add"):
                        return wp.atomic_add(a, i, v)
                    elif wp.static(op == "sub"):
                        return wp.atomic_sub(a, i, v)
                    elif wp.static(op == "min"):
                        return wp.atomic_min(a, i, v)
                    elif wp.static(op == "max"):
                        return wp.atomic_max(a, i, v)
                    elif wp.static(op == "or"):
                        return wp.atomic_or(a, i, v)
                    elif wp.static(op == "and"):
                        return wp.atomic_and(a, i, v)
                    else:
                        return wp.atomic_xor(a, i, v)

                @wp.func
                def fn2(b: wp.array2d(dtype=dtype), i: int, v: dtype):
                    if wp.static(op == "add"):
                        return wp.atomic_add(b, i, 1, v)
                    elif wp.static(op == "sub"):
                        return wp.atomic_sub(b, i, 1, v)
                    elif wp.static(op == "min"):
                        return wp.atomic_min(b, i, 1, v)
                    elif wp.static(op == "max"):
                        return wp.atomic_max(b, i, 1, v)
                    elif wp.static(op == "or"):
                        return wp.atomic_or(b, i, 1, v)
                    elif wp.static(op == "and"):
                        return wp.atomic_and(b, i, 1, v)
                    else:
                        return wp.atomic_xor(b, i, 1, v)

                @wp.kernel(module=f"r11s_ret_{dtype.__name__}_{op}_{TAG}", enable_backward=False)
                def k(a: wp.array(dtype=dtype), b: wp.array2d(dtype=dtype), o: wp.array(dtype=dtype)):
                    i = wp.tid()
                    o[2 * i] = fn(a, i, val(i))
                    o[2 * i + 1] = fn2(b, i, val(i))

                return k

            @wp.func
            def v_vec3(i: int):
                return wp.vec3(float(i) + 1.0, 2.0 * float(i) - 3.0, -float(i))

            @wp.func
            def v_vec3i(i: int):
                return wp.vec3i(i + 1, 7 - i, i * 3)

            @wp.func
            def v_mat22(i: int):
                return wp.mat22(float(i), 1.0, -float(i), 2.0)

            @wp.func
            def v_mat33(i: int):
                return wp.mat33(float(i), 1.0, 2.0, 3.0, -float(i), 5.0, 6.0, 7.0, 2.0 * float(i))

            @wp.func
            def v_mat23(i: int):
                return mat23(float(i), 1.0, 2.0, 3.0, -float(i), 5.0)

            @wp.func
            def v_spatial(i: int):
                return wp.spatial_vector(float(i), 1.0, 2.0, 3.0, -float(i), 5.0)

            cases = [
                (wp.vec3, "add sub min max", v_vec3),
                (wp.vec3i, "add sub min max or and xor", v_vec3i),
                (wp.mat22, "add sub min max", v_mat22),
                (wp.mat33, "add max", v_mat33),
                (mat23, "add min", v_mat23),
                (wp.spatial_vector, "add sub", v_spatial),
            ]
            n = 4
            for dtype, ops, val in cases:
                np_t = np.int32 if dtype._wp_scalar_type_ is wp.int32 else np.float32
                init = (np.arange(n * dtype._length_).reshape((n,) + dtype._shape_) % 7 + 1).astype(np_t)
                for op in ops.split():
                    k = make(dtype, op, val)

                    def launch(dev):
                        a = wp.array(init, dtype=dtype, device=dev)
                        b = wp.array(np.stack([init * 2, init * 3], axis=1), dtype=dtype, device=dev)
                        o = wp.zeros(2 * n, dtype=dtype, device=dev)
                        wp.launch(k, dim=n, inputs=[a, b, o], device=dev)
                        return [a.numpy(), b.numpy(), o.numpy()]

                    compare(launch)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_composite_atomic_return_under_contention(self):
        # Componentwise atomics: every component's previous values are a
        # permutation of the running sums.
        snippet = _COMMON + textwrap.dedent(
            """
            @wp.kernel(module=f"r11s_contend_{TAG}", enable_backward=False)
            def k(a: wp.array(dtype=wp.vec3), o: wp.array(dtype=wp.vec3)):
                i = wp.tid()
                o[i] = wp.atomic_add(a, 0, wp.vec3(1.0, 2.0, 3.0))

            n = 1000
            a = wp.zeros(1, dtype=wp.vec3, device="metal:0")
            o = wp.zeros(n, dtype=wp.vec3, device="metal:0")
            wp.launch(k, dim=n, inputs=[a, o], device="metal:0")
            np.testing.assert_allclose(np.sort(o.numpy(), axis=0), np.arange(n)[:, None] * np.array([1.0, 2.0, 3.0]))
            np.testing.assert_allclose(a.numpy(), [[n, 2.0 * n, 3.0 * n]])
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_composite_atomic_return_in_func_view_and_struct(self):
        snippet = _COMMON + textwrap.dedent(
            """
            @wp.struct
            class S:
                a: wp.array(dtype=wp.vec3)

            @wp.func
            def f(a: wp.array(dtype=wp.vec3), i: int, v: wp.vec3):
                return wp.atomic_add(a, i, v)

            @wp.kernel(module=f"r11s_view_{TAG}", enable_backward=False)
            def k(a: wp.array2d(dtype=wp.vec3), s: S, o: wp.array(dtype=wp.vec3)):
                row = a[1]
                o[0] = wp.atomic_add(row, 1, wp.vec3(1.0, 1.0, 1.0))
                o[1] = wp.atomic_max(s.a, 0, wp.vec3(10.0, 0.0, 10.0))
                o[2] = f(s.a, 1, wp.vec3(5.0, 5.0, 5.0))

            def launch(dev):
                a = wp.array(np.arange(12, dtype=np.float32).reshape(2, 2, 3), dtype=wp.vec3, device=dev)
                s = S()
                s.a = wp.array(np.arange(6, dtype=np.float32).reshape(2, 3), dtype=wp.vec3, device=dev)
                o = wp.zeros(3, dtype=wp.vec3, device=dev)
                wp.launch(k, dim=1, inputs=[a, s, o], device=dev)
                return [a.numpy(), s.a.numpy(), o.numpy()]

            compare(launch)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_composite_atomic_return_adjoint(self):
        # The previous value has no gradient path (adj_atomic_add ignores
        # adj_ret on CPU/CUDA); the value operand gets the array's gradient.
        snippet = _COMMON + textwrap.dedent(
            """
            @wp.kernel(module=f"r11s_grad_{TAG}")
            def k(x: wp.array(dtype=float), a: wp.array(dtype=wp.vec3), y: wp.array(dtype=float)):
                i = wp.tid()
                old = wp.atomic_add(a, i, wp.vec3(x[i], 2.0 * x[i], 3.0 * x[i]))
                y[i] = wp.dot(old, wp.vec3(1.0, 1.0, 1.0)) * x[i] + x[i] * x[i]

            def launch(dev):
                x = wp.array([1.0, 2.0, 3.0], dtype=float, requires_grad=True, device=dev)
                a = wp.array(np.arange(9, dtype=np.float32).reshape(3, 3), dtype=wp.vec3, requires_grad=True,
                             device=dev)
                y = wp.zeros(3, dtype=float, requires_grad=True, device=dev)
                tape = wp.Tape()
                with tape:
                    wp.launch(k, dim=3, inputs=[x, a], outputs=[y], device=dev)
                a.grad = wp.array(np.arange(9, dtype=np.float32).reshape(3, 3), dtype=wp.vec3, device=dev)
                tape.backward(grads={y: wp.ones(3, dtype=float, device=dev)})
                return [y.numpy(), a.numpy(), x.grad.numpy()]

            compare(launch)
            """
        )
        _run_metal(self, snippet, True)  # adjoint launches need native dispatch

    def test_explicit_lane_dim_runs_every_lane(self):
        # Serial-model tile kernel (8x8 Cholesky) with lane-dependent scalar
        # code and lane-independent scalar atomics.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 8
            NW = 3

            @wp.kernel(module=f"r11s_lane_{TAG}", enable_backward=False)
            def k(M: wp.array3d[float], af: wp.array[float], bits: wp.array[int], cnt: wp.array[int],
                  o: wp.array2d[float]):
                w, lane = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N), storage="shared"))
                if lane == 5:
                    wp.atomic_add(af, w, L[0, 0])
                if lane < 16:
                    wp.atomic_or(bits, w, 1 << lane)
                for e in range(lane, 70, 32):
                    wp.atomic_add(cnt, w, 1)
                wp.atomic_add(cnt, NW + w, 1)
                o[w, lane] = L[1, 1] + float(lane)

            @wp.kernel(module=f"r11s_lane_atomic_{TAG}", enable_backward=False)
            def k_atomic(M: wp.array3d[float], cnt: wp.array[float]):
                # Does not read the lane, but every lane runs the atomic.
                w, _ = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                wp.atomic_add(cnt, w, L[0, 0])

            rng = np.random.default_rng(0)
            Mn = np.stack([spd(rng, N) for _ in range(NW)])

            def launch(dev):
                M = wp.array(Mn, device=dev)
                outs = [wp.zeros(NW, device=dev), wp.zeros(NW, dtype=int, device=dev),
                        wp.zeros(2 * NW, dtype=int, device=dev), wp.zeros((NW, 32), device=dev)]
                wp.launch(k, dim=(NW, 32), inputs=[M], outputs=outs, block_dim=32, device=dev)
                c = wp.zeros(NW, device=dev)
                wp.launch(k_atomic, dim=(NW, 32), inputs=[M], outputs=[c], block_dim=32, device=dev)
                return [x.numpy() for x in outs] + [c.numpy()]

            compare(launch, atol=1e-4)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_explicit_lane_dim_adjoint_runs_every_lane(self):
        snippet = _COMMON + textwrap.dedent(
            """
            N = 8

            @wp.kernel(module=f"r11s_lane_grad_{TAG}")
            def k(C: wp.array3d[float], s: wp.array2d[float], x: wp.array[float], o: wp.array2d[float]):
                w, lane = wp.tid()
                t = wp.tile_load(C[w], shape=(N, N))
                o[w, lane] = s[w, lane] * s[w, lane] * float(lane) + x[w] * C[w, 0, 0]

            rng = np.random.default_rng(1)
            Cn = rng.standard_normal((2, N, N)).astype(np.float32)
            sn = rng.standard_normal((2, 32)).astype(np.float32)

            def launch(dev):
                C = wp.array(Cn, device=dev)
                s = wp.array(sn, requires_grad=True, device=dev)
                x = wp.array([1.5, -2.0], dtype=float, requires_grad=True, device=dev)
                o = wp.zeros((2, 32), requires_grad=True, device=dev)
                tape = wp.Tape()
                with tape:
                    wp.launch(k, dim=(2, 32), inputs=[C, s, x], outputs=[o], block_dim=32, device=dev)
                tape.backward(grads={o: wp.ones((2, 32), device=dev)})
                return [o.numpy(), s.grad.numpy(), x.grad.numpy()]

            compare(launch, atol=1e-4)
            """
        )
        _run_metal(self, snippet, True)  # adjoint launches need native dispatch

    def test_explicit_lane_dim_adjoint_with_tile_store_raises(self):
        # CPU and CUDA consume the stored tile's gradient once per block;
        # Metal's per-lane blocks would each consume it.
        snippet = _COMMON + textwrap.dedent(
            """
            from warp._src.codegen_metal import MetalCodegenError

            N = 8

            @wp.kernel(module=f"r11s_lane_store_grad_{TAG}")
            def k(M: wp.array3d[float], s: wp.array2d[float], o: wp.array2d[float], T: wp.array3d[float]):
                w, lane = wp.tid()
                t = wp.tile_load(M[w], shape=(N, N))
                wp.tile_store(T[w], t * 2.0)
                o[w, lane] = s[w, lane] * float(lane)

            dev = "metal:0"
            M = wp.array(np.ones((2, N, N), dtype=np.float32), requires_grad=True, device=dev)
            s = wp.array(np.ones((2, 32), dtype=np.float32), requires_grad=True, device=dev)
            o = wp.zeros((2, 32), requires_grad=True, device=dev)
            T = wp.zeros((2, N, N), requires_grad=True, device=dev)
            tape = wp.Tape()
            with tape:
                wp.launch(k, dim=(2, 32), inputs=[M, s], outputs=[o, T], block_dim=32, device=dev)
            np.testing.assert_allclose(o.numpy(), np.tile(np.arange(32.0), (2, 1)))
            try:
                tape.backward(grads={o: wp.ones((2, 32), device=dev), T: wp.ones((2, N, N), device=dev)})
                wp.synchronize()
            except MetalCodegenError as e:
                assert "explicit lane dim" in str(e), e
            else:
                raise AssertionError("expected MetalCodegenError")
            """
        )
        _run_metal(self, snippet, True)

    def test_launch_tiled_lane_reads_zero_as_on_cpu(self):
        # ``wp.launch_tiled`` resolves block_dim to 1 on CPU, so the lane
        # reads 0 and scalar code runs once per block; Metal keeps folding.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 8

            @wp.kernel(module=f"r11s_tiled_{TAG}")
            def k(M: wp.array3d[float], cnt: wp.array[float], o: wp.array2d[float], T: wp.array3d[float]):
                w, lane = wp.tid()
                t = wp.tile_load(M[w], shape=(N, N))
                wp.atomic_add(cnt, w, 1.0)
                wp.tile_store(T[w], t * 2.0)
                o[w, lane] = M[w, 0, 0] + float(lane)

            Mn = np.random.default_rng(2).standard_normal((2, N, N)).astype(np.float32)

            def launch(dev):
                M = wp.array(Mn, requires_grad=True, device=dev)
                cnt = wp.zeros(2, device=dev)
                o = wp.zeros((2, 32), requires_grad=True, device=dev)
                T = wp.zeros((2, N, N), requires_grad=True, device=dev)
                tape = wp.Tape()
                with tape:
                    wp.launch_tiled(k, dim=2, inputs=[M], outputs=[cnt, o, T], block_dim=32, device=dev)
                tape.backward(grads={o: wp.ones((2, 32), device=dev), T: wp.ones((2, N, N), device=dev)})
                return [cnt.numpy(), o.numpy(), T.numpy(), M.grad.numpy()]

            compare(launch, atol=1e-4)
            """
        )
        _run_metal(self, snippet, True)

    def test_explicit_lane_dim_unfaithful_raises(self):
        # Cooperative tile_cholesky (N=27) has no per-lane model, and a tile
        # atomic is once per block on CUDA but once per lane on CPU.
        snippet = _COMMON + textwrap.dedent(
            """
            from warp._src.codegen_metal import MetalCodegenError

            @wp.kernel(module=f"r11s_coop_{TAG}", enable_backward=False)
            def k_coop(M: wp.array3d[float], bits: wp.array[int]):
                w, lane = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(27, 27)))
                if lane < 16:
                    wp.atomic_or(bits, w, 1 << lane)

            @wp.kernel(module=f"r11s_tatom_{TAG}", enable_backward=False)
            def k_tatom(M: wp.array3d[float], out: wp.array2d[float], bits: wp.array[int]):
                w, lane = wp.tid()
                wp.tile_atomic_add(out[w], wp.tile_load(M[w, 0], shape=(8,)))
                if lane < 16:
                    wp.atomic_or(bits, w, 1 << lane)

            def expect_error(k, M, out):
                try:
                    wp.launch(k, dim=(1, 32), inputs=[M], outputs=out, block_dim=32, device="metal:0")
                    wp.synchronize()
                except MetalCodegenError as e:
                    assert "explicit lane dim" in str(e), e
                else:
                    raise AssertionError(f"{k.key}: expected MetalCodegenError")

            M = wp.array(np.stack([spd(np.random.default_rng(3), 27)]), device="metal:0")
            expect_error(k_coop, M, [wp.zeros(1, dtype=int, device="metal:0")])
            expect_error(k_tatom, M, [wp.zeros((1, 8), device="metal:0"), wp.zeros(1, dtype=int, device="metal:0")])
            # The same kernels through wp.launch_tiled keep folding.
            bits = wp.zeros(1, dtype=int, device="metal:0")
            wp.launch_tiled(k_coop, dim=1, inputs=[M], outputs=[bits], block_dim=32, device="metal:0")
            assert bits.numpy()[0] == 1, bits.numpy()
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_cooperative_composite_atomic_return_values(self):
        # A cooperative tile_cholesky kernel (N=27) runs its atomics on lane 0;
        # each component of a vector / matrix atomic's previous value must
        # reach every lane (they were left uninitialized on lanes 1..31).
        snippet = _COMMON + textwrap.dedent(
            """
            mat23 = wp.types.matrix(shape=(2, 3), dtype=wp.float32)
            N = 27

            @wp.func
            def fsub(a: wp.array(dtype=wp.vec3), i: int, v: wp.vec3):
                o = wp.atomic_sub(a, i, v)
                return o

            @wp.kernel(module=f"r11s_coop_vec_{TAG}", enable_backward=False)
            def k(M: wp.array3d[float], av: wp.array[wp.vec3], am: wp.array[wp.mat22], am23: wp.array[mat23],
                  ai: wp.array[wp.vec4i], asv: wp.array[wp.spatial_vector], a2: wp.array2d[wp.vec3],
                  ov: wp.array2d[wp.vec3], om: wp.array[wp.mat22], om23: wp.array[mat23], oi: wp.array2d[wp.vec4i],
                  osv: wp.array[wp.spatial_vector], out: wp.array3d[float]):
                w = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                ov[w, 0] = wp.atomic_add(av, 0, wp.vec3(1.0, 2.0, 3.0))
                ov[w, 1] = wp.atomic_max(av, 1, wp.vec3(float(w), 0.0, 0.0))
                ov[w, 2] = fsub(av, 2, wp.vec3(1.0, 1.0, 1.0))
                ov[w, 3] = wp.atomic_add(a2, 1, 1, wp.vec3(1.0, 1.0, 1.0))
                om[w] = wp.atomic_add(am, 0, wp.mat22(1.0, 1.0, 1.0, 1.0))
                om23[w] = wp.atomic_add(am23, 0, mat23(1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
                oi[w, 0] = wp.atomic_or(ai, 0, wp.vec4i(1, 2, 4, 8))
                oi[w, 1] = wp.atomic_add(ai, 1, wp.vec4i(1, 1, 1, 1))
                osv[w] = wp.atomic_add(asv, 0, wp.spatial_vector(1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
                wp.tile_store(out[w], L)

            nw = 3
            Mn = np.stack([spd(np.random.default_rng(i), N) for i in range(nw)])

            def launch(dev):
                ins = [wp.array(Mn, dtype=float, device=dev),
                       wp.array(np.arange(9, dtype=np.float32).reshape(3, 3), dtype=wp.vec3, device=dev),
                       wp.array(np.full((1, 2, 2), 5.0, np.float32), dtype=wp.mat22, device=dev),
                       wp.array(np.full((1, 2, 3), 2.0, np.float32), dtype=mat23, device=dev),
                       wp.array(np.arange(8, dtype=np.int32).reshape(2, 4) * 16, dtype=wp.vec4i, device=dev),
                       wp.array(np.ones((1, 6), np.float32), dtype=wp.spatial_vector, device=dev),
                       wp.array(np.ones((2, 2, 3), np.float32), dtype=wp.vec3, device=dev)]
                outs = [wp.zeros((nw, 4), dtype=wp.vec3, device=dev), wp.zeros(nw, dtype=wp.mat22, device=dev),
                        wp.zeros(nw, dtype=mat23, device=dev), wp.zeros((nw, 2), dtype=wp.vec4i, device=dev),
                        wp.zeros(nw, dtype=wp.spatial_vector, device=dev), wp.zeros((nw, N, N), device=dev)]
                wp.launch_tiled(k, dim=nw, inputs=ins, outputs=outs, block_dim=32, device=dev)
                # Componentwise previous values are a permutation across worlds.
                return [x.numpy() for x in ins[1:]] + [np.sort(x.numpy(), axis=0) for x in outs]

            compare(launch, atol=1e-4)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_cooperative_wide_scalar_atomics_run_once(self):
        # float16 / int64 atomics lower to ``wp_a16_*`` / ``wp_a64_*`` helpers,
        # which the lane-0 guard of cooperative kernels did not recognise:
        # every one of the 32 lanes applied them.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 27

            @wp.kernel(module=f"r11s_coop_wide_{TAG}", enable_backward=False)
            def k(M: wp.array3d[float], ah: wp.array[wp.float16], al: wp.array[wp.int64], au: wp.array[wp.uint64],
                  o: wp.array[wp.int64], out: wp.array3d[float]):
                w = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                wp.atomic_add(ah, 0, wp.float16(1.0))
                wp.atomic_add(al, 0, wp.int64(1))
                wp.atomic_max(au, 0, wp.uint64(w))
                o[w] = wp.atomic_add(al, 1, wp.int64(1))
                wp.tile_store(out[w], L)

            nw = 3
            Mn = np.stack([spd(np.random.default_rng(i), N) for i in range(nw)])

            def launch(dev):
                ins = [wp.array(Mn, device=dev), wp.zeros(1, dtype=wp.float16, device=dev),
                       wp.zeros(2, dtype=wp.int64, device=dev), wp.zeros(1, dtype=wp.uint64, device=dev)]
                outs = [wp.zeros(nw, dtype=wp.int64, device=dev), wp.zeros((nw, N, N), device=dev)]
                wp.launch_tiled(k, dim=nw, inputs=ins, outputs=outs, block_dim=32, device=dev)
                return [x.numpy() for x in ins[1:]] + [np.sort(outs[0].numpy()), outs[1].numpy()]

            compare(launch, atol=1e-4)
            """
        )
        _run_metal(self, snippet, True)

    def test_explicit_lane_dim_lane_from_second_tid_call(self):
        # The lane is read through a second ``wp.tid()`` unpacking.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 4

            @wp.kernel(module=f"r11s_two_tid_{TAG}", enable_backward=False)
            def k(x: wp.array2d[float], o: wp.array2d[float]):
                w, _u = wp.tid()
                t = wp.tile_load(x[w], shape=(N,))
                _v, lane = wp.tid()
                o[w, lane] = float(lane) + x[w, 0]

            def launch(dev):
                x = wp.array(np.arange(2 * N, dtype=np.float32).reshape(2, N) + 1.0, device=dev)
                o = wp.zeros((2, 32), device=dev)
                wp.launch(k, dim=(2, 32), inputs=[x], outputs=[o], block_dim=32, device=dev)
                return [o.numpy()]

            compare(launch)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)


if __name__ == "__main__":
    unittest.main(verbosity=2)
