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

"""Cooperative (32-lane) tile kernels on multi-dimensional launches, CPU vs Metal.

mujoco_warp's block Cholesky (``smooth.factor_solve_i``) launches one tile
per ``(world, block)``. Kernels with a partial ``tile_store`` were given the
init-barrier threadgroup ``(1, grid_y, grid_z)``, which split each item's 32
cooperative lanes across threadgroups: NaN / unwritten results for every
``nblock > 1``.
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
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, prefix="warp_metal_r11_") as f:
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

    def spd(rng, n):
        b = rng.standard_normal((n, n)) * 0.3
        return (b @ b.T + n * np.eye(n)).astype(np.float32)

    def run_variants(make, launch):
        # cpu and metal with threadgroup tiles on / off, one module per
        # variant so each gets its own artifact.
        res = {}
        for name, dev, tg in (("cpu", "cpu", True), ("tg", "metal:0", True), ("priv", "metal:0", False)):
            wp.config.metal_threadgroup_tiles = tg
            res[name] = launch(make(name), dev)
        wp.config.metal_threadgroup_tiles = True
        return res
    """
)


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR11MultiBlock(unittest.TestCase):
    def test_block_factor_solve_multi_block_matches_cpu(self):
        # smooth.factor_solve_i: CSR gather, in-place upper factor, factor and
        # solution stored at per-block offsets, dim=(nworld, nblock).
        snippet = _COMMON + textwrap.dedent(
            """
            N = 27
            A = N * N
            NB = 3
            NW = 4

            def make(tag):
                @wp.kernel(module=f"r11_mblock_fs_{tag}_{int(wp.config.metal_native_dispatch)}", enable_backward=False)
                def k(adr: wp.array[int], M_in: wp.array2d[float], elemid: wp.array[int], bdof: wp.array[int],
                      y: wp.array2d[float], x: wp.array2d[float], L_out: wp.array2d[float]):
                    w, blk = wp.tid()
                    start = bdof[blk]
                    idx = wp.tile_load(elemid, shape=(A,), offset=(blk * A,), storage="shared")
                    block = wp.tile_load_indexed(M_in[w], idx, shape=(A,), storage="shared")
                    L = wp.tile_reshape(block, (N, N))
                    wp.tile_cholesky_inplace(L, fill_mode="upper")
                    wp.tile_store(L_out[w], wp.tile_reshape(L, (A,)), offset=(adr[start],))
                    rhs = wp.tile_load(y[w], shape=(N,), offset=(start,))
                    sol = wp.tile_cholesky_solve(L, rhs, fill_mode="upper")
                    wp.tile_store(x[w], sol, offset=(start,))
                return k

            rng = np.random.default_rng(0)
            Mn = np.stack([np.concatenate([spd(rng, N).ravel() for _ in range(NB)]) for _ in range(NW)])
            # Blocks gathered in reverse order so block b reads slot NB-1-b.
            elemid = np.concatenate([np.arange(A, dtype=np.int32) + (NB - 1 - b) * A for b in range(NB)])
            adr = np.zeros(NB * N, np.int32)
            for b in range(NB):
                adr[b * N] = b * A
            bdof = (np.arange(NB) * N).astype(np.int32)
            yn = rng.standard_normal((NW, NB * N)).astype(np.float32)

            def launch(k, dev):
                x = wp.full((NW, NB * N), 7.0, dtype=float, device=dev)
                L = wp.full((NW, NB * A), 7.0, dtype=float, device=dev)
                wp.launch_tiled(k, dim=(NW, NB), inputs=[wp.array(adr, device=dev), wp.array(Mn, device=dev),
                                wp.array(elemid, device=dev), wp.array(bdof, device=dev), wp.array(yn, device=dev)],
                                outputs=[x, L], block_dim=32, device=dev)
                return x.numpy(), L.numpy()

            r = run_variants(make, launch)
            for name in ("tg", "priv"):
                for i in range(2):
                    np.testing.assert_allclose(r[name][i], r["cpu"][i], atol=1e-5, rtol=1e-5, err_msg=name)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_lower_factor_solve_3d_launch_matches_cpu(self):
        # Lower fill, dim=(nworld, 2, 2): items on both the y and z grid axes.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 24
            NW = 2

            def make(tag):
                @wp.kernel(module=f"r11_mblock_3d_{tag}_{int(wp.config.metal_native_dispatch)}", enable_backward=False)
                def k(Ain: wp.array4d[float], y: wp.array3d[float], x: wp.array3d[float]):
                    w, i, j = wp.tid()
                    a = wp.tile_load(Ain[w, i], shape=(N, N), offset=(j * N, 0))
                    L = wp.tile_cholesky(a)
                    rhs = wp.tile_load(y[w, i], shape=(N,), offset=(j * N,))
                    wp.tile_store(x[w, i], wp.tile_cholesky_solve(L, rhs), offset=(j * N,))
                return k

            rng = np.random.default_rng(1)
            An = np.stack([[np.concatenate([spd(rng, N) for _ in range(2)]) for _ in range(2)] for _ in range(NW)])
            yn = rng.standard_normal((NW, 2, 2 * N)).astype(np.float32)

            def launch(k, dev):
                x = wp.full((NW, 2, 2 * N), 7.0, dtype=float, device=dev)
                wp.launch_tiled(k, dim=(NW, 2, 2), inputs=[wp.array(An, device=dev), wp.array(yn, device=dev)],
                                outputs=[x], block_dim=32, device=dev)
                return x.numpy()

            r = run_variants(make, launch)
            for name in ("tg", "priv"):
                np.testing.assert_allclose(r[name], r["cpu"], atol=1e-5, rtol=1e-5, err_msg=name)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_atomics_in_cooperative_kernel_apply_once(self):
        # Every lane of a cooperative kernel runs the scalar body: atomics
        # (scalar, vector, ``+=``, inlined func, cas, tile_atomic_add) and the
        # MLX init seed landed 32 times. Outputs longer than the launch check
        # the seed's grid stride; the atomic counter checks the broadcast of
        # the returned value.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 27
            NW = 3

            @wp.func
            def f_add(a: wp.array[float], i: int, v: float):
                wp.atomic_add(a, i, v)

            def make(tag):
                @wp.kernel(module=f"r11_mblock_atomic_{tag}_{int(wp.config.metal_native_dispatch)}",
                           enable_backward=False)
                def k(M: wp.array3d[float], y: wp.array2d[float], af: wp.array[float], av: wp.array[wp.vec3],
                      ai: wp.array[int], am: wp.array[float], a2: wp.array2d[float], slots: wp.array[float],
                      ac: wp.array[int], at: wp.array2d[float]):
                    w = wp.tid()
                    L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                    d = L[0, 0]
                    wp.atomic_add(af, w, d)
                    wp.atomic_sub(af, w, 0.5)
                    wp.atomic_add(av, w, wp.vec3(d, 1.0, 2.0))
                    slot = wp.atomic_add(ai, 0, 1)
                    wp.atomic_max(am, w, d)
                    a2[w, 0] += d
                    f_add(af, w, 1.0)
                    old = wp.atomic_cas(ac, w, 0, slot + 1)
                    slots[w] = float(slot) + 10.0 * float(old)
                    x = wp.tile_cholesky_solve(L, wp.tile_load(y[w], shape=(N,)))
                    wp.tile_atomic_add(at[w], x)
                return k

            rng = np.random.default_rng(2)
            Mn = np.stack([spd(rng, N) for _ in range(NW)])
            yn = rng.standard_normal((NW, N)).astype(np.float32)

            def launch(k, dev):
                outs = [wp.full(NW + 5, 1.0, dtype=float, device=dev), wp.zeros(NW, dtype=wp.vec3, device=dev),
                        wp.zeros(1, dtype=int, device=dev), wp.zeros(NW, dtype=float, device=dev),
                        wp.full((NW + 5, 1), 2.0, dtype=float, device=dev), wp.zeros(NW, dtype=float, device=dev),
                        wp.zeros(NW, dtype=int, device=dev), wp.full((NW, N), 1.0, dtype=float, device=dev)]
                wp.launch_tiled(k, dim=NW, inputs=[wp.array(Mn, device=dev), wp.array(yn, device=dev)], outputs=outs,
                                block_dim=32, device=dev)
                return [o.numpy() for o in outs]

            r = run_variants(make, launch)
            for name in ("tg", "priv"):
                for i, (got, ref) in enumerate(zip(r[name], r["cpu"])):
                    if i in (5, 6):
                        # Slots are handed out in launch order: compare as a set,
                        # and each world's cas must see 0 and write its slot + 1.
                        np.testing.assert_array_equal(np.sort(got.ravel()), np.sort(ref.ravel()), err_msg=f"{name} {i}")
                    else:
                        np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5, err_msg=f"{name} {i}")
                np.testing.assert_array_equal(r[name][6], r[name][5].astype(np.int32) + 1)
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)


    def test_cooperative_atomic_return_values_reach_every_lane(self):
        # The lanes that skip the atomic need its previous value from lane 0:
        # an inlined ``@wp.func`` local (declared with an initializer) and the
        # previous-value tile of ``tile_atomic_add`` were left unbroadcast, so
        # lanes 1..31 stored stale / uninitialized values.
        snippet = _COMMON + textwrap.dedent(
            """
            N = 27
            NW = 3

            @wp.func
            def f_add_ret(a: wp.array[float], i: int, v: float) -> float:
                o = wp.atomic_add(a, i, v)
                return o + v

            def make(tag):
                @wp.kernel(module=f"r11_mblock_ret_{tag}_{int(wp.config.metal_native_dispatch)}",
                           enable_backward=False)
                def k(M: wp.array3d[float], y: wp.array2d[float], af: wp.array[float], o: wp.array[float],
                      at: wp.array2d[float], ot: wp.array2d[float]):
                    w = wp.tid()
                    L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                    o[w] = f_add_ret(af, w, L[0, 0])
                    x = wp.tile_cholesky_solve(L, wp.tile_load(y[w], shape=(N,)))
                    old = wp.tile_atomic_add(at[w], x)
                    wp.tile_store(ot[w], old)
                return k

            rng = np.random.default_rng(3)
            Mn = np.stack([spd(rng, N) for _ in range(NW)])
            yn = rng.standard_normal((NW, N)).astype(np.float32)

            def launch(k, dev):
                outs = [wp.full(NW, 2.0, dtype=float, device=dev), wp.zeros(NW, dtype=float, device=dev),
                        wp.full((NW, N), 3.0, dtype=float, device=dev), wp.zeros((NW, N), dtype=float, device=dev)]
                wp.launch_tiled(k, dim=NW, inputs=[wp.array(Mn, device=dev), wp.array(yn, device=dev)], outputs=outs,
                                block_dim=32, device=dev)
                return [o.numpy() for o in outs]

            r = run_variants(make, launch)
            for name in ("tg", "priv"):
                for i, (got, ref) in enumerate(zip(r[name], r["cpu"])):
                    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5, err_msg=f"{name} {i}")
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)

    def test_native_snippet_atomic_in_cooperative_kernel_raises(self):
        # A ``func_native`` helper is opaque to the lane-0 rewrite: raise
        # instead of applying its atomic 32 times.
        snippet = _COMMON + textwrap.dedent(
            """
            from warp._src.codegen_metal import MetalCodegenError

            N = 27

            @wp.func_native("wp::atomic_add(&a.data[i], v);")
            def nat_add(a: wp.array[float], i: int, v: float): ...

            @wp.kernel(module=f"r11_mblock_native_{int(wp.config.metal_native_dispatch)}", enable_backward=False)
            def k(M: wp.array3d[float], af: wp.array[float]):
                w = wp.tid()
                L = wp.tile_cholesky(wp.tile_load(M[w], shape=(N, N)))
                nat_add(af, w, L[0, 0])

            M = wp.array(np.stack([spd(np.random.default_rng(4), N)]), device="metal:0")
            af = wp.zeros(1, dtype=float, device="metal:0")
            try:
                wp.launch_tiled(k, dim=1, inputs=[M], outputs=[af], block_dim=32, device="metal:0")
                wp.synchronize()
            except MetalCodegenError as e:
                assert "native snippet" in str(e), e
            else:
                raise AssertionError("expected MetalCodegenError")
            """
        )
        for native in (True, False):
            _run_metal(self, snippet, native)


if __name__ == "__main__":
    unittest.main(verbosity=2)
