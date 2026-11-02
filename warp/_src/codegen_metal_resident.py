# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Threadgroup-resident tiles for gemm-shaped cooperative forward kernels (Metal only).

A cooperative (32-lane) tile kernel keeps every tile as a private struct that
each lane holds a full copy of, and every serial tile op (``tile_matmul``,
``tile_diag_add``, ...) is replayed by all 32 lanes. Newton's Featherstone
``eval_dense_gemm_and_cholesky_tile`` is such a kernel: ``H = sum_b J_b^T
(M_b J_b)`` by ``tile_matmul`` into a ``tile_zeros`` accumulator, then
``tile_store(H)`` and ``tile_cholesky(tile_diag_add(H, armature))``. The
matmuls dominate its time.

:func:`plan` picks tiles that can instead live once in threadgroup memory, in
the arena that ``codegen_metal._plan_smem_tiles`` uses, so the ops on them run
lane-parallel: element ``e`` of a result is computed by lane ``e % 32`` with
the arithmetic of the serial helper for that element (same ``fma`` chain, same
order), so results are bitwise those of the replicated model. A tile is
promoted only when every statement naming it is one of:

- ``var_T = wp::tile_zeros/ones<...>()``, a 2-D or 1-D ``float32``
  ``tile_load``, or a declaration;
- ``tile_matmul`` / ``tile_matmul_acc`` with ``T`` as accumulator ``C``
  (operands private or resident, either may be a folded transpose view of a
  resident tile) or ``T`` as an operand of a resident ``C``;
- ``tile_store`` source;
- ``var_D = var_T`` (both resident);
- ``tile_diag_add(T, d)`` (``T`` and the result ``D`` each private or
  resident; a private ``D`` from a resident ``T`` is read back by every lane);
- lower ``tile_cholesky`` input / output in the cooperative range, factored in
  place (both in one slot).

Everything else keeps the private representation. Once every factorization
is resident the kernel needs no by-value Cholesky scratch, which is what lets a
factor above N = 64 (two N x N buffers would exceed the 32 KB threadgroup
budget) be resident at all. Labels joined by a copy,
``tile_diag_add`` or ``tile_cholesky`` share a slot when the source is dead
afterwards, the destination is not named before, and the statement is outside
every loop (so textual order is execution order); a Cholesky that cannot be
done in place keeps both tiles private.
"""

from __future__ import annotations

import re

_DECL_PAT = re.compile(r"^\s*wp_tile_\w+\s+var_(\w+)\s*;\s*$")
_CONST_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::tile_(zeros|ones)\s*<[^()]*>\s*\(\s*\)\s*;\s*$")
_LOAD_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::tile_load\s*<\s*wp::float32\s*,[^<>()]*>\s*\(([^()]*)\)\s*;\s*$")
_MATMUL_ACC_PAT = re.compile(r"^\s*wp::tile_matmul_acc\s*\(([^()]*)\)\s*;\s*$")
_MATMUL_ASSIGN_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::tile_matmul\s*\(([^()]*)\)\s*;\s*$")
_STORE_PAT = re.compile(r"^\s*wp::tile_store\s*<[^()]*>\s*\(([^()]*)\)\s*;\s*$")
_COPY_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*var_(\w+)\s*;\s*$")
_DIAG_ADD_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::tile_diag_add\s*\(([^()]*)\)\s*;\s*$")
_CHOL_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::tile_cholesky\s*<\s*false\s*>\s*\(([^()]*)\)\s*;\s*$")
_VAR_PAT = re.compile(r"\bvar_(\w+)\b")
_DO_WHILE_ZERO_CLOSE = re.compile(r"^\s*}\s*while\s*\(\s*(?:0|false)\s*\)\s*;\s*$")

# ``var_D = var_S;`` as a whole statement; lowered by ``codegen_metal._translate_tile_intrinsics``
# when both tiles are resident.
COPY_STMT_PAT = _COPY_PAT


def _label(arg: str) -> str:
    arg = arg.strip()
    return arg[len("var_") :] if arg.startswith("var_") else ""


def _loop_regions(lines: list[str]) -> list[tuple[int, int]] | None:
    """``(open, close)`` line ranges of the loops (``for`` / ``while`` / ``do``
    other than ``do { } while (0)``), or ``None`` when the structure is not
    understood (unbalanced braces, ``goto``)."""
    code = [raw.split("//", 1)[0] for raw in lines]
    if any(re.search(r"\bgoto\b", c) for c in code):
        return None
    stack: list[int] = []
    regions: list[tuple[int, int]] = []
    for i, c in enumerate(code):
        for ch in c:
            if ch == "{":
                stack.append(i)
            elif ch == "}":
                if not stack:
                    return None
                regions.append((stack.pop(), i))
    if stack:
        return None
    loops = []
    for op, cl in regions:
        head = code[op].strip()
        if re.match(r"^(for|while)\b", head) or (re.match(r"^do\b", head) and not _DO_WHILE_ZERO_CLOSE.match(code[cl])):
            loops.append((op, cl))
    return loops


class _Stmt:
    """One statement naming a candidate: its kind and tile operands."""

    __slots__ = ("a", "b", "c", "dst", "i", "kind", "src", "vec")

    def __init__(self, i: int, kind: str, **kw):
        self.i = i
        self.kind = kind
        self.dst = kw.get("dst")
        self.src = kw.get("src")
        self.a = kw.get("a")
        self.b = kw.get("b")
        self.c = kw.get("c")
        self.vec = kw.get("vec")


def _find(parent: dict[str, str], x: str) -> str:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def plan(
    lines: list[str],
    tile_var_dims: dict[str, tuple[int, int, str]],
    tile_var_vec_n: dict[str, int],
    transpose_views: dict[str, str],
    exclude: set[str],
    floats_free: int,
    chol_scratch_floats,
    chol_min_n: int,
    chol_max_n: int,
) -> tuple[dict[str, tuple[int, int, int, str]], int]:
    """Return ``(plan, floats)``: ``plan[label] = (offset, rows, cols, "float")``
    with offsets from 0 (labels of one slot share it), and the floats used.

    ``floats_free`` is what the arena may still grow by. ``chol_scratch_floats``
    is called with the set of resident labels and returns the by-value
    Cholesky scratch the kernel still needs (``0`` once every factorization is
    resident); it is charged against ``floats_free``.
    """
    view_src = dict(transpose_views)

    def float_tile(lb: str) -> bool:
        d = tile_var_dims.get(lb)
        return d is not None and d[2] == "float" and d[0] * d[1] > 1 and not tile_var_vec_n.get(lb)

    cands = {lb for lb in tile_var_dims if float_tile(lb) and lb not in exclude and lb not in view_src}
    if not cands:
        return {}, 0

    def base(lb: str | None) -> str | None:
        """The tile a (possibly view) label reads."""
        if lb is None:
            return None
        return view_src.get(lb, lb)

    stmts: list[_Stmt] = []
    bad: set[str] = set()
    occ_lines: dict[str, list[int]] = {}
    for i, raw in enumerate(lines):
        code = raw.split("//", 1)[0]
        names = [base(n) for n in _VAR_PAT.findall(code)]
        named = [n for n in names if n in cands]
        if not named:
            continue
        for n in set(named):
            occ_lines.setdefault(n, []).append(i)
        expected: dict[str, int] = {}

        def acc(lb: str | None, _e=expected) -> None:
            if lb is not None:
                _e[lb] = _e.get(lb, 0) + 1

        st = None
        if (m := _DECL_PAT.match(code)) is not None:
            if base(m.group(1)) in occ_lines:
                occ_lines[base(m.group(1))].remove(i)
            continue
        if (m := _CONST_PAT.match(code)) is not None:
            st = _Stmt(i, "fill", dst=m.group(1))
            acc(m.group(1))
        elif (m := _LOAD_PAT.match(code)) is not None:
            st = _Stmt(i, "load", dst=m.group(1))
            acc(m.group(1))
        elif (m := _MATMUL_ACC_PAT.match(code)) is not None or (m2 := _MATMUL_ASSIGN_PAT.match(code)) is not None:
            if m is not None:
                args = [a.strip() for a in m.group(1).split(",")]
                ok = len(args) == 8
            else:
                args = [a.strip() for a in m2.group(2).split(",")]
                ok = len(args) == 8 and _label(args[5]) == m2.group(1)
            if ok:
                a, b, c = _label(args[3]), _label(args[4]), _label(args[5])
                if c and c not in view_src and a and b:
                    st = _Stmt(i, "matmul", a=a, b=b, c=c)
                    acc(base(a))
                    acc(base(b))
                    acc(c)
                    if m is None:
                        acc(c)
        elif (m := _STORE_PAT.match(code)) is not None:
            args = [a.strip() for a in m.group(1).split(",")]
            src = _label(args[-1]) if args else ""
            if src and src not in view_src:
                st = _Stmt(i, "store", src=src)
                acc(src)
        elif (m := _COPY_PAT.match(code)) is not None:
            if m.group(1) not in view_src and m.group(2) not in view_src:
                st = _Stmt(i, "copy", dst=m.group(1), src=m.group(2))
                acc(m.group(1))
                acc(m.group(2))
        elif (m := _DIAG_ADD_PAT.match(code)) is not None:
            args = [a.strip() for a in m.group(2).split(",")]
            dst = m.group(1)
            if len(args) in (2, 3) and (len(args) == 2 or _label(args[2]) == dst):
                t, v = _label(args[0]), _label(args[1])
                if t and v and t not in view_src and v not in view_src and t != dst:
                    st = _Stmt(i, "diag_add", dst=dst, src=t, vec=v)
                    acc(dst)
                    if len(args) == 3:
                        acc(dst)
                    acc(t)
                    acc(v)
        elif (m := _CHOL_PAT.match(code)) is not None:
            args = [a.strip() for a in m.group(2).split(",")]
            dst = m.group(1)
            if len(args) == 5 and _label(args[4]) == dst:
                src = _label(args[3])
                if src and src not in view_src and src != dst:
                    st = _Stmt(i, "chol", dst=dst, src=src)
                    acc(dst)
                    acc(dst)
                    acc(src)
        counts: dict[str, int] = {}
        for n in named:
            counts[n] = counts.get(n, 0) + 1
        if st is None:
            bad.update(counts)
            continue
        for n, k in counts.items():
            if expected.get(n, 0) != k:
                bad.add(n)
        stmts.append(st)

    loops = _loop_regions(lines)
    if loops is None:
        loops = [(0, len(lines) - 1)]
    in_loop = [False] * len(lines)
    for op, cl in loops:
        for i in range(op, cl + 1):
            in_loop[i] = True

    def span(i: int) -> tuple[int, int]:
        """Lines over which a statement at ``i`` may execute again."""
        lo = hi = i
        for op, cl in loops:
            if op <= i <= cl:
                lo, hi = min(lo, op), max(hi, cl)
        return lo, hi

    def first(lb: str) -> int:
        o = occ_lines.get(lb)
        return min(o) if o else -1

    def last(lb: str) -> int:
        o = occ_lines.get(lb)
        return max(o) if o else -1

    def alias_ok(st: _Stmt) -> bool:
        # The source dies at this statement and the destination is born here.
        return not in_loop[st.i] and last(st.src) == st.i and first(st.dst) == st.i

    res = set(cands) - bad
    # Tiles that no statement produces or names (e.g. only declared) stay private.
    res &= {lb for lb, o in occ_lines.items() if o}
    while True:
        changed = True
        while changed:
            before = set(res)
            for st in stmts:
                if st.kind == "matmul":
                    a, b, c = base(st.a), base(st.b), st.c
                    if c in res:
                        dims = [tile_var_dims.get(x) for x in (st.a, st.b, c)]
                        if any(d is None or d[2] != "float" for d in dims) or c in (a, b):
                            res.discard(c)
                    if c not in res:
                        res.discard(a)
                        res.discard(b)
                elif st.kind == "copy":
                    if (st.dst in res) != (st.src in res) or tile_var_dims[st.dst] != tile_var_dims[st.src]:
                        res.discard(st.dst)
                        res.discard(st.src)
                elif st.kind == "diag_add":
                    res.discard(st.vec)
                    d, t = tile_var_dims.get(st.dst), tile_var_dims.get(st.src)
                    if d is None or t is None or d != t or d[0] != d[1]:
                        res.discard(st.dst)
                        res.discard(st.src)
                elif st.kind == "chol":
                    d, t = tile_var_dims.get(st.dst), tile_var_dims.get(st.src)
                    ok = (
                        st.dst in res
                        and st.src in res
                        and d is not None
                        and d == t
                        and d[0] == d[1]
                        and chol_min_n <= d[0] <= chol_max_n
                        and alias_ok(st)
                    )
                    if not ok:
                        res.discard(st.dst)
                        res.discard(st.src)
            changed = res != before

        # Slots: union the in-place edges.
        parent = {lb: lb for lb in res}
        for st in stmts:
            if st.kind in ("copy", "diag_add", "chol") and st.dst in res and st.src in res and alias_ok(st):
                ra, rb = _find(parent, st.dst), _find(parent, st.src)
                if ra != rb:
                    parent[ra] = rb
        groups: dict[str, list[str]] = {}
        for lb in sorted(res):
            groups.setdefault(_find(parent, lb), []).append(lb)
        chol_groups = {_find(parent, st.dst) for st in stmts if st.kind == "chol" and st.dst in res}

        def size(g: str) -> int:
            r, c, _ = tile_var_dims[g]
            return r * c

        # Live range of a slot: first to last statement naming a member,
        # widened to whole loops. Slots whose ranges are disjoint share
        # arena floats; every resident op starts with a barrier, so a
        # slot's last reader is done before the next owner writes.
        live: dict[str, tuple[int, int]] = {}
        for g, members in groups.items():
            lo = min(span(i)[0] for lb in members for i in occ_lines[lb])
            hi = max(span(i)[1] for lb in members for i in occ_lines[lb])
            live[g] = (lo, hi)
        order = sorted(groups, key=lambda g: (g not in chol_groups, -size(g), g))
        budget = floats_free - chol_scratch_floats(res)
        placed: dict[str, int] = {}
        dropped = None
        for g in order:
            busy = sorted(
                (placed[h], placed[h] + size(h))
                for h in placed
                if not (live[h][1] < live[g][0] or live[g][1] < live[h][0])
            )
            off = 0
            for b0, b1 in busy:
                if off + size(g) <= b0:
                    break
                off = max(off, b1)
            if off + size(g) > budget:
                dropped = g
                break
            placed[g] = off
        if dropped is None:
            break
        res -= set(groups[dropped])

    out: dict[str, tuple[int, int, int, str]] = {}
    floats = 0
    for g, off in placed.items():
        for lb in groups[g]:
            r, c, sc = tile_var_dims[lb]
            out[lb] = (off, r, c, sc)
        floats = max(floats, off + size(g))
    return out, floats


def emit_matmul_helper(name: str) -> str | None:
    """Definition of a resident matmul helper named by :func:`matmul_helper_name`."""
    m = MATMUL_HELPER_PAT.fullmatch(name)
    if m is None:
        return None
    a_kind, b_kind, flags = m.group(1), m.group(2), m.group(3) or ""
    r, k, n, sc = int(m.group(4)), int(m.group(5)), int(m.group(6)), m.group(7)
    trans_a, trans_b = "a" in flags, "b" in flags
    a_shape = (k, r) if trans_a else (r, k)
    b_shape = (n, k) if trans_b else (k, n)

    def param(kind: str, shape: tuple[int, int], pname: str) -> str:
        if kind == "s":
            return f"const threadgroup {sc}* {pname}"
        if shape[0] * shape[1] == 1:
            return f"const {sc} {pname}"
        return f"const thread wp_tile_{shape[0]}x{shape[1]}_{sc}& {pname}"

    def elem(kind: str, shape: tuple[int, int], pname: str, idx: str) -> str:
        if kind == "s":
            return f"{pname}[{idx}]"
        if shape[0] * shape[1] == 1:
            return pname
        return f"{pname}.c[{idx}]"

    a_el = elem(a_kind, a_shape, "A", f"kk*{r} + i" if trans_a else f"i*{k} + kk")
    b_el = elem(b_kind, b_shape, "B", f"j*{k} + kk" if trans_b else f"kk*{n} + j")
    zero = f"({sc})0"
    # Per element: the serial ``_emit_tile_matmul`` helper's arithmetic, in its
    # order (``fma`` chain over ``kk``, then the beta select), so the result is
    # bitwise the same; lane ``e % 32`` owns element ``e``. ``noinline`` like
    # the serial helper, so alpha / beta stay runtime values in both.
    return "\n".join(
        [
            f"__attribute__((noinline)) void {name}({param(a_kind, a_shape, 'A')}, "
            f"{param(b_kind, b_shape, 'B')}, threadgroup {sc}* C, {sc} alpha, {sc} beta, uint lane) {{",
            "    threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
            f"    for (uint e = lane; e < {r * n}u; e += 32u) {{",
            f"        const int i = (int)(e / {n}u);",
            f"        const int j = (int)(e - (uint)i * {n}u);",
            f"        {sc} s = {zero};",
            f"        for (int kk = 0; kk < {k}; ++kk) {{",
            f"            s = metal::fma({a_el}, {b_el}, s);",
            "        }",
            f"        C[e] = (beta != {zero}) ? metal::fma(alpha, s, beta * C[e]) : alpha * s;",
            "    }",
            "    threadgroup_barrier(metal::mem_flags::mem_threadgroup);",
            "}",
        ]
    )


MATMUL_HELPER_PAT = re.compile(r"wp_tile_matmulres_([ps])([ps])(?:_t(ab|a|b))?_(\d+)x(\d+)x(\d+)_(\w+?)\b")


def matmul_helper_name(a_kind: str, b_kind: str, flags: str, r: int, k: int, n: int, sc: str) -> str:
    t = f"_t{flags}" if flags else ""
    return f"wp_tile_matmulres_{a_kind}{b_kind}{t}_{r}x{k}x{n}_{sc}"


def fill(slot: str, n: int, value: str) -> str:
    return (
        "do { threadgroup_barrier(metal::mem_flags::mem_threadgroup); "
        f"for (uint _rf_e = _coop_lane; _rf_e < {n}u; _rf_e += 32u) {slot}[_rf_e] = {value}; "
        "threadgroup_barrier(metal::mem_flags::mem_threadgroup); } while (0)"
    )


def copy(dst_slot: str, src_slot: str, n: int) -> str:
    if dst_slot == src_slot:
        return "do { } while (0)"
    return (
        "do { threadgroup_barrier(metal::mem_flags::mem_threadgroup); "
        f"for (uint _rc_e = _coop_lane; _rc_e < {n}u; _rc_e += 32u) {dst_slot}[_rc_e] = {src_slot}[_rc_e]; "
        "threadgroup_barrier(metal::mem_flags::mem_threadgroup); } while (0)"
    )


def diag_add(dst_slot: str, src_elem, vec_elem, n: int, sc: str) -> str:
    """``D = T + diag(v)`` per element in the private translator's expression form."""
    return (
        "do { threadgroup_barrier(metal::mem_flags::mem_threadgroup); "
        f"for (uint _rd_e = _coop_lane; _rd_e < {n * n}u; _rd_e += 32u) {{ "
        f"const int _da_i = (int)(_rd_e / {n}u); const int _da_j = (int)(_rd_e - (uint)_da_i * {n}u); "
        f"{dst_slot}[_rd_e] = {src_elem('_rd_e')} + ((_da_i == _da_j) ? {vec_elem('_da_i')} : ({sc})0.0f); }} "
        "threadgroup_barrier(metal::mem_flags::mem_threadgroup); } while (0)"
    )
