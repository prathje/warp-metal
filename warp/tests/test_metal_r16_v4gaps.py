# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: Warp constructs first used by mujoco_warp v4.1 (CPU vs Metal).

- array fields of a struct local that are never assigned (empty arrays), next
  to array fields of the same struct that are assigned (``Geom.vert`` of a
  mesh geom vs. a flex element);
- ``wp.cast`` (bit reinterpretation);
- ``wp.tile_load_indexed`` of vec elements;
- ``wp.tile_reduce(fn, wp.tile(struct))`` in a block that runs as one thread;
- one-element ``wp.tile_load`` / ``wp.tile_store`` of vec elements.
"""

import textwrap
import unittest

from warp.tests.test_metal_launch import _has_mlx, _is_apple_silicon, _run_with_metal_native


@unittest.skipUnless(_is_apple_silicon(), "Metal backend requires macOS / Apple Silicon")
@unittest.skipUnless(_has_mlx(), "MLX is not installed (required for Metal backend)")
class TestMetalR16V4Gaps(unittest.TestCase):
    def test_struct_local_partly_assigned_array_fields(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.struct
            class Geom:
                pos: wp.vec3
                kind: int
                vertnum: int
                vert: wp.array[wp.vec3]
                graph: wp.array[int]
                index: int

            @wp.func
            def support(geom: Geom, d: wp.vec3) -> wp.vec3:
                # reads of ``vert`` / ``graph`` sit behind runtime guards, as
                # in mujoco_warp's support functions
                if geom.kind == 0:
                    return geom.pos + d
                best = float(-1.0e30)
                p = wp.vec3()
                for i in range(geom.vertnum):
                    v = geom.vert[i]
                    s = wp.dot(v, d)
                    if s > best:
                        best = s
                        p = v
                if geom.kind == 2 and geom.graph.shape[0] > 0:
                    p = p + float(geom.graph[geom.index]) * d
                return geom.pos + p

            @wp.func
            def shrink(geom: Geom, d: wp.vec3) -> wp.vec3:
                # mutates its by-value param: the inliner copies the struct
                geom.pos = geom.pos * 0.5
                return support(geom, d)

            @wp.kernel(module="unique")
            def k_none(pos: wp.array[wp.vec3], d: wp.array[wp.vec3], out: wp.array[wp.vec3]):
                # no array field is ever assigned (flex element)
                i = wp.tid()
                g = Geom()
                g.pos = pos[i]
                g.kind = 0
                g.index = -1
                out[i] = shrink(g, d[i]) + support(g, d[i])

            @wp.kernel(module="unique")
            def k_some(pos: wp.array[wp.vec3], d: wp.array[wp.vec3], verts: wp.array[wp.vec3],
                       out: wp.array[wp.vec3]):
                # ``vert`` assigned, ``graph`` never (mesh geom without graph)
                i = wp.tid()
                g = Geom()
                g.pos = pos[i]
                g.kind = 1 + (i % 2)
                g.vertnum = verts.shape[0]
                g.vert = verts
                g.index = 0
                out[i] = shrink(g, d[i]) + support(g, d[i])

            @wp.kernel(module="unique")
            def k_copy(pos: wp.array[wp.vec3], d: wp.array[wp.vec3], verts: wp.array[wp.vec3],
                       out: wp.array[wp.vec3]):
                # the copy is assigned, the original stays empty
                i = wp.tid()
                a = Geom()
                a.pos = pos[i]
                a.kind = 0
                b = a
                b.kind = 1
                b.vertnum = verts.shape[0]
                b.vert = verts
                out[i] = support(a, d[i]) + shrink(b, d[i])

            rng = np.random.default_rng(0)
            n = 37
            pos = rng.normal(size=(n, 3)).astype(np.float32)
            dirs = rng.normal(size=(n, 3)).astype(np.float32)
            verts = rng.normal(size=(41, 3)).astype(np.float32)
            for kern, with_verts in ((k_none, False), (k_some, True), (k_copy, True)):
                res = {}
                for dev in ("cpu", "metal:0"):
                    ins = [wp.array(pos, dtype=wp.vec3, device=dev), wp.array(dirs, dtype=wp.vec3, device=dev)]
                    if with_verts:
                        ins.append(wp.array(verts, dtype=wp.vec3, device=dev))
                    out = wp.zeros(n, dtype=wp.vec3, device=dev)
                    wp.launch(kern, dim=n, inputs=ins, outputs=[out], device=dev)
                    res[dev] = out.numpy()
                assert np.abs(res["cpu"]).max() > 0.1
                np.testing.assert_allclose(res["metal:0"], res["cpu"], rtol=1e-6, atol=1e-6, err_msg=kern.key)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_cast_reinterprets_bits(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError
            from warp._src.metal_dispatch import MetalDispatchError

            @wp.func
            def float_key(bits: wp.uint32) -> wp.uint32:
                # mujoco_warp sort.float_key
                mask = wp.where((bits >> wp.uint32(31)) != wp.uint32(0), ~wp.uint32(0), wp.uint32(0x80000000))
                return bits ^ mask

            @wp.kernel(module="unique")
            def k(x: wp.array[float], i32: wp.array[wp.int32], h: wp.array[wp.float16],
                  key: wp.array[wp.uint32], back: wp.array[float], si: wp.array[wp.int32],
                  hu: wp.array[wp.uint16], packed: wp.array[wp.uint64], rt: wp.array[float]):
                i = wp.tid()
                u = wp.cast(x[i], wp.uint32)
                key[i] = float_key(u)
                back[i] = wp.cast(i32[i], wp.float32)
                rt[i] = wp.cast(wp.cast(x[i], wp.int32) ^ 1, float)
                si[i] = wp.cast(x[i], wp.int32)
                hu[i] = wp.cast(h[i], wp.uint16)
                packed[i] = (wp.uint64(float_key(wp.cast(x[i], wp.uint32))) << wp.uint64(32)) | wp.uint64(i)

            rng = np.random.default_rng(1)
            n = 300
            xs = np.concatenate([[0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, 1e-40, -1e-40, 3.4e38],
                                 rng.normal(size=n - 9) * 10.0 ** rng.integers(-20, 20, n - 9)]).astype(np.float32)
            ints = rng.integers(-2**31, 2**31 - 1, n).astype(np.int32)
            ints[:4] = [0x40000000, 0, -1, 0x3F800000]
            hs = rng.normal(size=n).astype(np.float16)
            res = {}
            for dev in ("cpu", "metal:0"):
                outs = [wp.zeros(n, dtype=t, device=dev) for t in (wp.uint32, float, wp.int32, wp.uint16, wp.uint64, float)]
                wp.launch(k, dim=n, inputs=[wp.array(xs, device=dev), wp.array(ints, device=dev),
                                            wp.array(hs, dtype=wp.float16, device=dev)], outputs=outs, device=dev)
                res[dev] = [o.numpy() for o in outs]
            np.testing.assert_array_equal(res["cpu"][2], xs.view(np.int32))
            for c, m in zip(res["cpu"], res["metal:0"]):
                if c.dtype == np.float32:
                    np.testing.assert_array_equal(m.view(np.uint32), c.view(np.uint32))
                else:
                    np.testing.assert_array_equal(m, c)

            # a size mismatch is a compile error natively; it must not run on Metal either
            @wp.kernel(module="unique")
            def bad(x: wp.array[float], y: wp.array[wp.uint16]):
                i = wp.tid()
                y[i] = wp.cast(x[i], wp.uint16)

            try:
                wp.launch(bad, dim=4, inputs=[wp.array(xs[:4], device="metal:0")],
                          outputs=[wp.zeros(4, dtype=wp.uint16, device="metal:0")], device="metal:0")
                wp.synchronize()
            except (MetalCodegenError, MetalDispatchError):
                pass
            else:
                raise AssertionError("wp.cast between sizes ran on Metal")
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_tile_load_indexed_vec_elements(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            N = 48  # > 32 scalars per tile: covered by the private-array guard
            BLOCK = 32

            @wp.kernel(module="unique")
            def k1(ids: wp.array[int], com: wp.array2d[wp.vec3], mass: wp.array2d[float],
                   q: wp.array[wp.quat], out: wp.array[wp.vec3], outq: wp.array[wp.quat]):
                w, lane = wp.tid()
                acc = wp.vec3()
                accq = wp.quat()
                n = ids.shape[0]
                for start in range(0, n, N):
                    idx = wp.tile_load(ids, shape=(N,), offset=(start,), storage="shared")
                    c = wp.tile_load_indexed(com[w], idx, shape=(N,), storage="shared")
                    m = wp.tile_load_indexed(mass[w], idx, shape=(N,), storage="shared")
                    qq = wp.tile_load_indexed(q, idx, shape=(N,), offset=(w,))
                    if lane == 0:
                        for i in range(wp.min(N, n - start)):
                            acc += c[i] * m[i]
                            accq += qq[i] * m[i]
                if lane == 0:
                    out[w] = acc
                    outq[w] = accq

            @wp.kernel(module="unique")
            def k2(ids: wp.array[int], grid: wp.array3d[wp.vec3], out: wp.array2d[wp.vec3]):
                # 2-D gather along axis 1 of a view, with a runtime offset
                w = wp.tid()
                idx = wp.tile_load(ids, shape=(6,))
                t = wp.tile_load_indexed(grid[w], idx, shape=(5, 6), offset=(w, 1), axis=1)
                u = wp.tile_load_indexed(grid[w], wp.tile_load(ids, shape=(5,), offset=(2,)), shape=(5, 6), axis=0)
                for i in range(5):
                    s = wp.vec3()
                    for j in range(6):
                        s += t[i, j] * float(j + 1) + u[i, j]
                    out[w, i] = s

            rng = np.random.default_rng(2)
            nw, nb, nid = 5, 90, 100
            ids = rng.integers(0, nb, nid).astype(np.int32)
            ids[7] = nb + 3  # out of range: reads a zero element
            ids[11] = -2
            com = rng.normal(size=(nw, nb, 3)).astype(np.float32)
            mass = rng.uniform(0.5, 2.0, size=(nw, nb)).astype(np.float32)
            qs = rng.normal(size=(nb, 4)).astype(np.float32)
            grid = rng.normal(size=(nw, 12, 20, 3)).astype(np.float32)
            ids2 = rng.integers(0, 12, 8).astype(np.int32)
            ids2[3] = 25  # out of range along axis 1 after the offset
            res = {}
            for dev in ("cpu", "metal:0"):
                out = wp.zeros(nw, dtype=wp.vec3, device=dev)
                outq = wp.zeros(nw, dtype=wp.quat, device=dev)
                wp.launch_tiled(k1, dim=nw, inputs=[wp.array(ids, device=dev), wp.array(com, dtype=wp.vec3, device=dev),
                                wp.array(mass, device=dev), wp.array(qs, dtype=wp.quat, device=dev)],
                                outputs=[out, outq], block_dim=BLOCK, device=dev)
                out2 = wp.zeros((nw, 5), dtype=wp.vec3, device=dev)
                wp.launch_tiled(k2, dim=nw, inputs=[wp.array(ids2, device=dev), wp.array(grid, dtype=wp.vec3, device=dev)],
                                outputs=[out2], block_dim=1, device=dev)
                res[dev] = (out.numpy(), outq.numpy(), out2.numpy())
            # NumPy reference for the 1-D gather
            ref = np.zeros((nw, 3), np.float32)
            for w in range(nw):
                for j in ids:
                    if 0 <= j < nb:
                        ref[w] += com[w, j] * mass[w, j]
            np.testing.assert_allclose(res["cpu"][0], ref, rtol=1e-4, atol=1e-4)
            for c, m in zip(res["cpu"], res["metal:0"]):
                assert np.abs(c).max() > 0.1
                np.testing.assert_allclose(m, c, rtol=1e-5, atol=1e-5)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_tile_reduce_of_struct_values(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.struct
            class Pick:
                dist: float
                cidx: int
                elem: wp.vec2i

            @wp.func
            def pick_max(a: Pick, b: Pick) -> Pick:
                if b.cidx < 0:
                    return a
                if a.cidx < 0:
                    return b
                if a.dist > b.dist:
                    return a
                if b.dist > a.dist:
                    return b
                if a.elem[0] != b.elem[0]:
                    if a.elem[0] < b.elem[0]:
                        return a
                    return b
                if a.cidx < b.cidx:
                    return a
                return b

            @wp.func
            def mk(d: float, c: int, elem: wp.array[wp.vec2i]) -> Pick:
                p = Pick()
                p.dist = d
                p.cidx = c
                if c >= 0:
                    p.elem = elem[c]
                return p

            @wp.kernel(module="unique", enable_backward=False)
            def k(dist: wp.array[float], elem: wp.array[wp.vec2i], start: wp.array[int], out: wp.array[int], outd: wp.array[float], cnt: wp.array[int]):
                g, tid = wp.tid()
                nthread = wp.block_dim()
                best = int(-1)
                bd = float(-1.0e10)
                n = int(0)
                for si in range(start[g] + tid, start[g + 1], nthread):
                    n += 1
                    if dist[si] > bd:
                        bd = dist[si]
                        best = si
                total = wp.tile_sum(wp.tile(n))[0]
                pick = wp.tile_reduce(pick_max, wp.tile(mk(bd, best, elem)))[0]
                sel = wp.tile_reduce(pick_max, wp.tile(mk(-bd, best, elem)))[0].cidx
                if tid == 0:
                    out[g] = pick.cidx + sel * 1000
                    outd[g] = pick.dist
                    cnt[g] = total

            rng = np.random.default_rng(0)
            ng = 7
            sizes = rng.integers(0, 90, ng); sizes[2] = 0
            start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
            N = int(start[-1])
            dist = rng.integers(0, 6, N).astype(np.float32)  # many ties
            elem = rng.integers(0, 3, (N, 2)).astype(np.int32)
            res = {}
            for dev in ("cpu", "metal:0"):
                for bd in (64,):
                    out = wp.zeros(ng, dtype=int, device=dev); outd = wp.zeros(ng, dtype=float, device=dev); cnt = wp.zeros(ng, dtype=int, device=dev)
                    wp.launch_tiled(k, dim=ng, inputs=[wp.array(dist, device=dev), wp.array(elem, dtype=wp.vec2i, device=dev), wp.array(start, device=dev)], outputs=[out, outd, cnt], block_dim=bd, device=dev)
                    res[dev] = (out.numpy(), outd.numpy(), cnt.numpy())
            for c, m in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(c, m)
            assert (res["cpu"][2] == sizes).all()

            # explicit lane dims run every lane as its own block on Metal: a cross-lane
            # reduce must raise there instead of reducing one lane
            from warp._src.codegen_metal import MetalCodegenError
            try:
                out = wp.zeros(ng, dtype=int, device="metal:0"); outd = wp.zeros(ng, dtype=float, device="metal:0")
                cnt = wp.zeros(ng, dtype=int, device="metal:0")
                wp.launch(k, dim=(ng, 64), inputs=[wp.array(dist, device="metal:0"), wp.array(elem, dtype=wp.vec2i, device="metal:0"),
                          wp.array(start, device="metal:0")], outputs=[out, outd, cnt], block_dim=64, device="metal:0")
                wp.synchronize()
            except MetalCodegenError:
                pass
            else:
                np.testing.assert_array_equal(out.numpy(), res["cpu"][0])
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_single_element_vec_tile_load_store(self):
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.kernel(module="unique", enable_backward=False)
            def k(a3: wp.array2d[wp.vec3], a6: wp.array2d[wp.spatial_vector],
                  o3: wp.array[wp.vec3], o6: wp.array[wp.spatial_vector], p3: wp.array[wp.vec3],
                  s3: wp.array2d[wp.vec3], s6: wp.array[wp.spatial_vector]):
                w = wp.tid()
                t3 = wp.tile_load(a3[w], shape=1, offset=w, bounds_check=True)  # out of range for w >= 3
                t6 = wp.tile_load(a6[w], shape=1, offset=w, bounds_check=True)
                u3 = wp.tile_load(a3[w], shape=1, offset=1)
                o3[w] = t3[0] * 2.0
                o6[w] = t6[0] * 2.0
                p3[w] = u3[0]
                wp.tile_store(s3[w], u3 * 3.0, offset=2)
                wp.tile_store(s6, t6, offset=w)

            rng = np.random.default_rng(0)
            n = 5
            a3 = rng.normal(size=(n, 3, 3)).astype(np.float32)
            a6 = rng.normal(size=(n, 3, 6)).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                outs = [wp.zeros(n, dtype=wp.vec3, device=dev), wp.zeros(n, dtype=wp.spatial_vector, device=dev),
                        wp.zeros(n, dtype=wp.vec3, device=dev), wp.zeros((n, 3), dtype=wp.vec3, device=dev),
                        wp.zeros(n, dtype=wp.spatial_vector, device=dev)]
                wp.launch_tiled(k, dim=n, inputs=[wp.array(a3, dtype=wp.vec3, device=dev),
                                wp.array(a6, dtype=wp.spatial_vector, device=dev)],
                                outputs=outs, block_dim=1, device=dev)
                res[dev] = [o.numpy() for o in outs]
            np.testing.assert_allclose(res["cpu"][2], a3[:, 1], rtol=1e-6)
            np.testing.assert_allclose(res["cpu"][0][:3], 2.0 * a3[np.arange(3), np.arange(3)], rtol=1e-6)
            assert not res["cpu"][0][3:].any()
            for c, m in zip(res["cpu"], res["metal:0"]):
                assert np.abs(c).max() > 0.1
                np.testing.assert_allclose(m, c, rtol=1e-6, atol=1e-6)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)


if __name__ == "__main__":
    unittest.main(verbosity=2)
