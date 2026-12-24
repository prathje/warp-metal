# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Metal: Warp constructs first used by mujoco_warp v4.1 (CPU vs Metal).

- array fields of a struct local that are never assigned (empty arrays), next
  to array fields of the same struct that are assigned (``Geom.vert`` of a
  mesh geom vs. a flex element), and fields assigned only on some paths;
- ``wp.cast`` (bit reinterpretation);
- ``wp.tile_load_indexed`` of vec elements;
- ``wp.tile_reduce(fn, wp.tile(struct))`` in a block that runs as one thread;
- one-element ``wp.tile_load`` / ``wp.tile_store`` of vec elements;
- array locals bound in both branches of an ``if`` (array phis);
- row views whose index local is advanced later;
- ``wp.tile_empty``;
- ``wp.tile_cholesky_inplace(..., zero_opposite=False)``;
- deterministic-mode kernels with atomics (refused).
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

    def test_struct_array_field_read_before_assignment(self):
        # A field that is unassigned on some path is empty there on CPU; Metal
        # binds it to one array for the whole kernel. Uses that can tell must
        # raise; uses that cannot must match CPU.
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError

            @wp.struct
            class G:
                k: int
                v: wp.array[float]
                w: wp.array[float]

            @wp.func
            def size(g: G) -> float:
                return float(g.v.shape[0]) + 1000.0 * float(g.w.shape[0])

            @wp.func
            def partial(c: int, a: wp.array[float]) -> G:
                g = G()
                if c == 1:
                    return g
                g.v = a
                return g

            def one_branch(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                if s[i] == 1:
                    g.v = a
                o[i] = size(g)

            def after_use(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                x = float(g.v.shape[0])
                g.v = a
                o[i] = x + 100.0 * float(g.v.shape[0])

            def in_loop(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                x = float(0.0)
                for _j in range(s[i] + 2):
                    x = x * 10.0 + float(g.v.shape[0])
                    g.v = a
                o[i] = x

            def early_return(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                o[i] = size(partial(s[i], a))

            def truth(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                if s[i] == 1:
                    g.v = a
                if g.v:
                    o[i] = 1.0

            def phi(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                h = G()
                if s[i] == 1:
                    g.v = a
                h.v = a
                if i % 3 == 0:
                    q = g.v
                else:
                    q = h.v
                o[i] = float(q.shape[0])

            def from_empty(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                q = G()
                g.v = a
                if s[i] == 1:
                    g.v = q.v
                o[i] = float(g.v.shape[0])

            def ok_every_path(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                if s[i] == 1:
                    g.v = a
                    g.k = 1
                elif i % 3 == 0:
                    g.v = a
                    g.k = 2
                else:
                    g.v = a
                o[i] = size(g) + g.v[i] + float(g.k)

            def ok_guarded(s: wp.array[int], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = G()
                if s[i] == 1:
                    g.v = a
                    g.k = 1
                if g.k == 1:
                    o[i] = g.v[i]

            n = 12
            sel = (np.arange(n) % 2).astype(np.int32)
            a = np.random.default_rng(0).normal(size=n).astype(np.float32)

            def run(k, dev):
                o = wp.zeros(n, dtype=float, device=dev)
                wp.launch(k, dim=n, inputs=[wp.array(sel, device=dev), wp.array(a, device=dev)], outputs=[o], device=dev)
                return o.numpy()

            for f in (one_branch, after_use, in_loop, early_return, truth, phi, from_empty):
                k = wp.kernel(module="unique", enable_backward=False)(f)
                run(k, "cpu")
                try:
                    run(k, "metal:0")
                except MetalCodegenError as e:
                    assert "before it is assigned" in str(e), (f.__name__, e)
                else:
                    raise AssertionError(f"{f.__name__}: ran on Metal")
            for f in (ok_every_path, ok_guarded):
                k = wp.kernel(module="unique", enable_backward=False)(f)
                np.testing.assert_array_equal(run(k, "metal:0"), run(k, "cpu"), err_msg=f.__name__)

            # a struct loaded from an array keeps the element's array on the other path
            @wp.kernel(module="unique", enable_backward=False)
            def loaded(gs: wp.array[G], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = gs[i % 2]
                if i % 3 == 0:
                    g.v = a
                o[i] = g.v[i]

            @wp.kernel(module="unique", enable_backward=False)
            def loaded_ok(gs: wp.array[G], a: wp.array[float], o: wp.array[float]):
                i = wp.tid()
                g = gs[i % 2]
                g.k = 3
                o[i] = g.v[i] + float(g.k)

            def run_loaded(k, dev):
                els = []
                for scale in (10.0, 20.0):
                    e = G()
                    e.v = wp.array(scale * a, dtype=float, device=dev)
                    els.append(e)
                o = wp.zeros(n, dtype=float, device=dev)
                wp.launch(k, dim=n, inputs=[wp.array(els, dtype=G, device=dev), wp.array(a, device=dev)], outputs=[o],
                          device=dev)
                return o.numpy()

            run_loaded(loaded, "cpu")
            try:
                run_loaded(loaded, "metal:0")
            except MetalCodegenError as e:
                assert "before it is assigned" in str(e), e
            else:
                raise AssertionError("loaded: ran on Metal")
            np.testing.assert_array_equal(run_loaded(loaded_ok, "metal:0"), run_loaded(loaded_ok, "cpu"))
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

    def test_array_local_bound_in_both_branches(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError
            from warp._src.metal_dispatch import MetalDispatchError

            @wp.struct
            class Geom:
                kind: int
                vertnum: int
                vert: wp.array[wp.vec3]
                idx: wp.array[int]

            @wp.func
            def far_vert(g1: Geom, g2: Geom, d: wp.vec3) -> wp.vec3:
                # ``vert`` / ``idx`` are phis of two struct fields
                n = int(0)
                if g1.kind == 1:
                    vert = g1.vert
                    idx = g1.idx
                    n = g1.vertnum
                elif g2.kind == 1:
                    vert = g2.vert
                    idx = g2.idx
                    n = g2.vertnum
                best = float(-1.0e30)
                p = wp.vec3()
                for i in range(n):
                    v = vert[idx[i]]
                    if wp.dot(v, d) > best:
                        best = wp.dot(v, d)
                        p = v
                return p

            @wp.kernel(module="unique")
            def k(kind1: wp.array[int], kind2: wp.array[int], d: wp.array[wp.vec3], verts: wp.array[wp.vec3],
                  order: wp.array[int], out: wp.array[wp.vec3]):
                i = wp.tid()
                g1 = Geom()
                g1.kind = kind1[i]
                if kind1[i] == 1:
                    g1.vert = verts
                    g1.idx = order
                    g1.vertnum = verts.shape[0] - i
                g2 = Geom()
                g2.kind = kind2[i]
                if kind2[i] == 1:
                    g2.vert = verts
                    g2.idx = order
                    g2.vertnum = 5 + i
                out[i] = far_vert(g1, g2, d[i])

            @wp.kernel(module="unique")
            def k_two(sel: wp.array[int], a: wp.array[float], b: wp.array[float], m2: wp.array2d[float],
                      out: wp.array[float], o2: wp.array[float]):
                # two different arrays: a runtime choice (mujoco_warp's
                # render kernel picks one of two BVH id arrays this way)
                i = wp.tid()
                if sel[i] == 1:
                    arr = a
                else:
                    arr = b
                out[i] = arr[i] * 2.0 + float(arr.shape[0])
                # a row view on one side, a whole array on the other, and a
                # phi of a phi
                if sel[i] == 1:
                    row = m2[i % 2]
                else:
                    row = arr
                if i % 3 == 0:
                    pick = row
                else:
                    pick = a
                o2[i] = pick[i] + 10.0 * float(pick.shape[0])
                if sel[i] == 0:
                    arr[i] = -1.0  # writes b

            rng = np.random.default_rng(3)
            n = 24
            kind1 = rng.integers(0, 2, n).astype(np.int32)
            kind2 = rng.integers(0, 2, n).astype(np.int32)
            dirs = rng.normal(size=(n, 3)).astype(np.float32)
            verts = rng.normal(size=(40, 3)).astype(np.float32)
            order = rng.permutation(40).astype(np.int32)
            res = {}
            for dev in ("cpu", "metal:0"):
                out = wp.zeros(n, dtype=wp.vec3, device=dev)
                wp.launch(k, dim=n, inputs=[wp.array(kind1, device=dev), wp.array(kind2, device=dev),
                          wp.array(dirs, dtype=wp.vec3, device=dev), wp.array(verts, dtype=wp.vec3, device=dev),
                          wp.array(order, device=dev)], outputs=[out], device=dev)
                res[dev] = out.numpy()
            assert np.abs(res["cpu"]).max() > 0.1
            assert not res["cpu"][(kind1 != 1) & (kind2 != 1)].any()
            np.testing.assert_array_equal(res["metal:0"], res["cpu"])

            sel = rng.integers(0, 2, n).astype(np.int32)
            a = rng.normal(size=n).astype(np.float32)
            b = rng.normal(size=n + 3).astype(np.float32)
            m2 = rng.normal(size=(2, n + 7)).astype(np.float32)
            ii = np.arange(n)
            ref = (np.where(sel == 1, a, b[:n]) * np.float32(2.0) + np.where(sel == 1, n, n + 3)).astype(np.float32)
            row_v = np.where(sel == 1, m2[ii % 2, ii], b[:n])
            row_n = np.where(sel == 1, n + 7, n + 3)
            ref2 = (np.where(ii % 3 == 0, row_v, a) + np.float32(10.0) * np.where(ii % 3 == 0, row_n, n)).astype(np.float32)
            for dev in ("cpu", "metal:0"):
                out = wp.zeros(n, dtype=float, device=dev)
                o2 = wp.zeros(n, dtype=float, device=dev)
                bd = wp.array(b, device=dev)
                wp.launch(k_two, dim=n, inputs=[wp.array(sel, device=dev), wp.array(a, device=dev), bd,
                          wp.array(m2, device=dev)], outputs=[out, o2], device=dev)
                np.testing.assert_array_equal(out.numpy(), ref, err_msg=dev)
                np.testing.assert_array_equal(o2.numpy(), ref2, err_msg=dev)
                np.testing.assert_array_equal(bd.numpy()[:n], np.where(sel == 1, b[:n], -1.0).astype(np.float32), err_msg=dev)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_row_view_keeps_its_index(self):
        # ``r = m[k]`` refers to the row at the time of the view, also after a
        # dynamic loop advanced ``k`` (forward and reverse mode).
        snippet = textwrap.dedent(
            """
            import numpy as np

            @wp.struct
            class S:
                m: wp.array2d[float]

            @wp.kernel(module="unique")
            def k(s: wp.array[int], m: wp.array2d[float], t: wp.array3d[float], o: wp.array[float]):
                i = wp.tid()
                a = int(0)
                b = int(2)
                r = m[a]
                q = t[a + 1][b]
                p = t[b]
                for _j in range(s[i] + 2):
                    a += 1
                    b -= 1
                o[i] = r[i] * r[i] + 10.0 * q[i] + 100.0 * p[1, i] + float(a)

            @wp.kernel(module="unique", enable_backward=False)
            def k_struct(s: wp.array[int], g: S, m: wp.array2d[float], o: wp.array[float]):
                i = wp.tid()
                h = S()
                h.m = m
                a = wp.uint32(1)
                r = g.m[a]
                q = h.m[a]
                x = float(0.0)
                while a < wp.uint32(5 + s[i]):
                    a += wp.uint32(2)
                    x += r[i] - 2.0 * q[i]
                o[i] = x

            n = 16
            rng = np.random.default_rng(4)
            sel = (np.arange(n) % 2).astype(np.int32)
            m = rng.normal(size=(8, n)).astype(np.float32)
            t = rng.normal(size=(8, 4, n)).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                s = wp.array(sel, device=dev)
                wm = wp.array(m, device=dev, requires_grad=True)
                wt = wp.array(t, device=dev, requires_grad=True)
                o = wp.zeros(n, dtype=float, device=dev, requires_grad=True)
                tape = wp.Tape()
                with tape:
                    wp.launch(k, dim=n, inputs=[s, wm, wt], outputs=[o], device=dev)
                tape.backward(grads={o: wp.ones(n, dtype=float, device=dev)})
                g = S()
                g.m = wp.array(3.0 * m, device=dev)
                o2 = wp.zeros(n, dtype=float, device=dev)
                wp.launch(k_struct, dim=n, inputs=[s, g, wm], outputs=[o2], device=dev)
                res[dev] = (o.numpy(), wm.grad.numpy(), wt.grad.numpy(), o2.numpy())
            ref = m[0] ** 2 + 10.0 * t[1, 2] + 100.0 * t[2, 1] + sel + 2
            np.testing.assert_allclose(res["metal:0"][0], ref, rtol=1e-5, atol=1e-4)
            for c, x in zip(res["cpu"], res["metal:0"]):
                assert np.abs(c).max() > 0.1
                np.testing.assert_allclose(x, c, rtol=1e-5, atol=1e-5)
            """
        )
        _run_with_metal_native(self, snippet, timeout=240)

    def test_tile_empty(self):
        snippet = textwrap.dedent(
            """
            import numpy as np
            N = 16
            @wp.kernel(module="unique", enable_backward=False)
            def k(a: wp.array2d[float], out: wp.array2d[float], o2: wp.array3d[float]):
                w, lane = wp.tid()
                d = wp.tile_empty(shape=N, dtype=float, storage="shared")
                r = wp.tile_empty(shape=(4, 4), dtype=float)
                src = wp.tile_load(a[w], shape=N)
                for i in range(N):
                    d[i] = src[i] * 2.0
                for i in range(4):
                    for j in range(4):
                        r[i, j] = src[i * 4 + j] + float(i)
                wp.tile_store(out[w], d)
                wp.tile_store(o2[w], r)

            rng = np.random.default_rng(0)
            a = rng.normal(size=(6, N)).astype(np.float32)
            res = {}
            for dev in ("cpu", "metal:0"):
                out = wp.zeros((6, N), dtype=float, device=dev); o2 = wp.zeros((6, 4, 4), dtype=float, device=dev)
                wp.launch_tiled(k, dim=6, inputs=[wp.array(a, device=dev)], outputs=[out, o2], block_dim=32, device=dev)
                res[dev] = (out.numpy(), o2.numpy())
            np.testing.assert_allclose(res["cpu"][0], a * 2, rtol=1e-6)
            for c, m in zip(res["cpu"], res["metal:0"]):
                np.testing.assert_array_equal(c, m)
            """
        )
        _run_with_metal_native(self, snippet, timeout=300)

    def test_cholesky_inplace_keeps_opposite_triangle(self):
        # mujoco_warp v4.2 passes zero_opposite=False at every tile Cholesky.
        snippet = textwrap.dedent(
            """
            import numpy as np

            def make(N, upper):
                @wp.kernel(module="unique", enable_backward=False)
                def k(a: wp.array3d[float], b: wp.array2d[float], fac: wp.array3d[float], x: wp.array2d[float],
                      x2: wp.array2d[float]):
                    w = wp.tid()
                    t = wp.tile_load(a[w], shape=(N, N), storage="shared")
                    rhs = wp.tile_load(b[w], shape=N, storage="shared")
                    if wp.static(upper):
                        wp.tile_cholesky_inplace(t, fill_mode="upper", zero_opposite=False)
                        wp.tile_store(fac[w], t)
                        sol = wp.tile_cholesky_solve(t, rhs, fill_mode="upper")
                        wp.tile_store(x[w], sol)
                        wp.tile_cholesky_solve_inplace(t, rhs, fill_mode="upper")
                    else:
                        wp.tile_cholesky_inplace(t, fill_mode="lower", zero_opposite=False)
                        wp.tile_store(fac[w], t)
                        sol = wp.tile_cholesky_solve(t, rhs, fill_mode="lower")
                        wp.tile_store(x[w], sol)
                        wp.tile_cholesky_solve_inplace(t, rhs, fill_mode="lower")
                    wp.tile_store(x2[w], rhs)

                @wp.kernel(module="unique", enable_backward=False)
                def k_reg(a: wp.array3d[float], b: wp.array3d[float], fac: wp.array3d[float], x: wp.array3d[float]):
                    w = wp.tid()
                    t = wp.tile_load(a[w], shape=(N, N))
                    y = wp.tile_load(b[w], shape=(N, 1))
                    if wp.static(upper):
                        wp.tile_cholesky_inplace(t, fill_mode="upper", zero_opposite=False)
                        wp.tile_store(fac[w], t)
                        wp.tile_lower_solve_inplace(wp.tile_transpose(t), y)
                        wp.tile_upper_solve_inplace(t, y)
                    else:
                        wp.tile_cholesky_inplace(t, fill_mode="lower", zero_opposite=False)
                        wp.tile_store(fac[w], t)
                        wp.tile_lower_solve_inplace(t, y)
                        wp.tile_upper_solve_inplace(wp.tile_transpose(t), y)
                    wp.tile_store(x[w], y)

                return k, k_reg

            rng = np.random.default_rng(5)
            nw = 3
            for N in (1, 3, 8, 26, 40):
                A = rng.normal(size=(nw, N, N)).astype(np.float32)
                spd = (A @ A.transpose(0, 2, 1) + N * np.eye(N, dtype=np.float32)).astype(np.float32)
                # different junk in the two triangles: only fill_mode's may be read
                junk = rng.normal(size=(nw, N, N)).astype(np.float32) * 7.0
                rhs = rng.normal(size=(nw, N)).astype(np.float32)
                ref = np.linalg.solve(spd.astype(np.float64), rhs.astype(np.float64)[..., None])[..., 0]
                for upper in (False, True):
                    a_in = np.where(np.triu(np.ones((N, N), bool)) if upper else np.tril(np.ones((N, N), bool)), spd, junk)
                    opp = ~(np.triu(np.ones((N, N), bool)) if upper else np.tril(np.ones((N, N), bool)))
                    k, k_reg = make(N, upper)
                    # 1x1 triangular solves have no Metal lowering (loud MSL compile error)
                    for kern, bd in ((k, 32), (k, 1), (k_reg, 1))[: 3 if N > 1 else 2]:
                        res = {}
                        for dev in ("cpu", "metal:0"):
                            fac = wp.zeros((nw, N, N), dtype=float, device=dev)
                            if kern is k:
                                b_in = rhs
                                outs = [fac] + [wp.zeros((nw, N), dtype=float, device=dev) for _ in range(2)]
                            else:
                                b_in = rhs[:, :, None]
                                outs = [fac, wp.zeros((nw, N, 1), dtype=float, device=dev)]
                            wp.launch_tiled(kern, dim=nw, inputs=[wp.array(a_in, device=dev), wp.array(b_in, device=dev)],
                                            outputs=outs, block_dim=bd, device=dev)
                            res[dev] = [o.numpy().reshape(nw, -1) if o is not fac else o.numpy() for o in outs]
                        tag = f"N={N} upper={upper} {kern.key} block_dim={bd}"
                        # the opposite triangle keeps its input values, bit for bit
                        np.testing.assert_array_equal(res["metal:0"][0][:, opp], a_in[:, opp], err_msg=tag)
                        np.testing.assert_array_equal(res["cpu"][0][:, opp], a_in[:, opp], err_msg=tag)
                        for c, m in zip(res["cpu"], res["metal:0"]):
                            np.testing.assert_allclose(m, c, rtol=2e-4, atol=2e-5, err_msg=tag)
                        for xs in res["metal:0"][1:]:
                            np.testing.assert_allclose(xs, ref, rtol=5e-3, atol=5e-4, err_msg=tag)
            """
        )
        _run_with_metal_native(self, snippet, timeout=900)

    def test_deterministic_atomics_raise(self):
        # Deterministic atomics have no Metal lowering: the launch raises and
        # writes nothing, for scalar and tile kernels, live and while recording.
        snippet = textwrap.dedent(
            """
            import numpy as np
            from warp._src.codegen_metal import MetalCodegenError
            from warp._src.metal_dispatch import get_dispatcher

            OPT = {"enable_backward": False, "deterministic": wp.DeterministicMode.RUN_TO_RUN}

            @wp.kernel(module="unique", module_options=OPT)
            def k_atomic(x: wp.array(dtype=float), out: wp.array(dtype=float)):
                wp.atomic_add(out, wp.tid() % 7, x[wp.tid()])

            @wp.kernel(module="unique", module_options=OPT)
            def k_tiled(x: wp.array2d(dtype=float), out: wp.array(dtype=float)):
                i = wp.tid()
                t = wp.tile_load(x, shape=(1, 8), offset=(i, 0))
                wp.atomic_add(out, i % 7, wp.tile_sum(t)[0])

            @wp.kernel(module="unique", module_options=OPT)
            def k_plain(x: wp.array(dtype=float), out: wp.array(dtype=float)):
                out[wp.tid()] = 2.0 * x[wp.tid()]

            dev = "metal:0"
            x = wp.ones(50, dtype=float, device=dev)
            x2 = wp.ones((50, 8), dtype=float, device=dev)
            out = wp.zeros(7, dtype=float, device=dev)

            def refused(launch):
                try:
                    launch()
                except MetalCodegenError as e:
                    assert "deterministic" in str(e), e
                    return True
                return False

            scalar = lambda: wp.launch(k_atomic, dim=50, inputs=[x], outputs=[out], device=dev)
            assert refused(scalar)
            assert refused(scalar)  # a cached failure stays a failure
            assert refused(lambda: wp.launch_tiled(k_tiled, dim=50, inputs=[x2], outputs=[out], block_dim=32, device=dev))
            with wp.ScopedCapture(device=dev):
                assert refused(scalar)
            disp = get_dispatcher()
            wp.synchronize_device(dev)
            disp.begin_record(max_commands=16, signature="r16_det")
            try:
                assert refused(scalar)
            finally:
                disp.end_record()
            wp.synchronize_device(dev)
            assert not out.numpy().any()

            y = wp.zeros(50, dtype=float, device=dev)
            wp.launch(k_plain, dim=50, inputs=[x], outputs=[y], device=dev)
            np.testing.assert_array_equal(y.numpy(), 2.0)
            """
        )
        _run_with_metal_native(self, snippet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
