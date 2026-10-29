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


if __name__ == "__main__":
    unittest.main(verbosity=2)
