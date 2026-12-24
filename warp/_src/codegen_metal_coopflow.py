# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lane-flow checks of the distributed-lane (coop-block) Metal lowering after inlining.

``codegen_metal._coop_block_classify`` decides from a kernel's own IR whether it
runs as one 32-lane SIMD group per launch-tiled block, and which of the
kernel's tile locals hold one element per lane. It does not look into the
``@wp.func`` bodies the kernel calls. Those are spliced into the kernel
afterwards, so this module runs on the inlined, structured IR
(``if (c) {``, ``for (...) {``, ``while (true) {``, ``do { ... } while (0);``,
``break;`` / ``continue;`` / ``return;``) and answers three questions:

* :func:`classify_inlined_tiles`: which tile locals of inlined bodies are
  *distributed* (built by ``wp.tile(lane value)`` or derived from such a tile)
  and which are *replicated* (loaded or computed in full by every lane). A use
  of a distributed tile that has no per-lane lowering raises.
* :func:`analyze`: whether every cross-lane collective runs with all lanes of
  the block active. ``simd_sum`` / ``simd_prefix_inclusive_sum`` /
  ``simd_ballot`` only see the lanes that reach them, so one under a
  lane-dependent branch, loop, ``break`` or ``return`` would silently work on
  part of the block. CUDA has a block barrier there, which is undefined in
  divergent code; this raises instead.
* :func:`analyze` also reports the distributed tiles that are indexed under
  lane-dependent control flow (``col_end[owner]`` inside a lane-strided loop).
  ``simd_shuffle`` returns garbage for a source lane that is not executing the
  same code, so those tiles are mirrored in threadgroup memory, which is what
  CUDA does (``tile_extract`` forces shared storage): :func:`apply_mirrors`.

Everything here is conservative: a value is uniform across the lanes of a
block only if it is computed from uniform values in uniform control flow.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

_TOK_PAT = re.compile(r"\b(?:var_\w+|wp_for_it\d+)\b")
_ASSIGN_PAT = re.compile(r"^(?:const\s+)?(?:[\w:<>,\s\*]+?\s+)?(var_\w+)\s*=\s*(?!=)(.*?);?\s*$")
_DECL_ONLY_PAT = re.compile(r"^(?:const\s+)?[\w:<>,\s\*]+?\s+(var_\w+)\s*;\s*$")
_IF_PAT = re.compile(r"^if\s*\((.*)\)\s*\{$")
_IF_BREAK_PAT = re.compile(r"^if\s*\((.*)\)\s*\{\s*(break|continue|return)\s*;\s*\}$")
_FOR_PAT = re.compile(r"^for\s*\((.*)\)\s*\{$")
_WHILE_PAT = re.compile(r"^while\s*\((.*)\)\s*\{$")
_DO_END_PAT = re.compile(r"^\}\s*while\s*\(.*\)\s*;$")
_TILE_OP_PAT = re.compile(r"\bwp::tile_(\w+?)\s*(?:<[^()]*>)?\s*\(")
_TILE_CTOR_PAT = re.compile(r"^wp::tile\s*<[^()]*>\s*\(")
_UNTILE_PAT = re.compile(r"\bwp::untile\s*\(")
# Tile ops that are statements of their own and only read their tile.
_TILE_READ_OPS = frozenset({"store", "store_indexed", "atomic_add", "atomic_sub", "atomic_add_indexed", "extract"})
_INPLACE_PAT = re.compile(r"^wp::\w+\s*\(\s*(var_\w+)\s*,(.*)\)\s*;$")
_TID2D_PAT = re.compile(r"^builtin_tid2d\s*\(\s*(var_\w+)\s*,\s*(var_\w+)\s*\)\s*;$")
_DIV_PAT = re.compile(r"^wp::(?:div|floordiv)\(\s*(var_\w+)\s*,\s*(var_\w+)\s*\)$")
_CAST_PAT = re.compile(r"^wp::(?:int32|int|copy)\(\s*(var_\w+)\s*\)$")

# Ops of a distributed tile that reduce or scan across the lanes of the block.
_COLLECTIVE_OPS = frozenset({"reduce", "sum", "min", "max", "scan_inclusive", "scan_exclusive", "from_thread"})
# Collectives whose result is the same on every lane.
_UNIFORM_RESULT_OPS = frozenset({"reduce", "sum", "min", "max", "from_thread"})
# Ops of an inlined body that may take a distributed tile.
_DISTRIBUTED_USE_OPS = frozenset(
    {"reduce", "sum", "min", "max", "scan_inclusive", "scan_exclusive", "extract", "map", "unary_map", "binary_map"}
)
# In-place ops whose target tile is the first argument.
_ELEMENTWISE_INPLACE_OPS = frozenset({"add_inplace", "sub_inplace", "bit_and_inplace", "bit_or_inplace", "bit_xor_inplace"})
_MAP_OPS = frozenset({"map", "unary_map", "binary_map"})


def _split_args(text: str) -> list[str]:
    """Top-level comma split of a call's argument text."""
    out, depth, cur = [], 0, []
    for ch in text:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        out.append(tail)
    return out


def _call_args(text: str, open_at: int) -> list[str]:
    """Arguments of the call whose ``(`` is at ``open_at``."""
    depth = 0
    for i in range(open_at, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return _split_args(text[open_at + 1 : i])
    return _split_args(text[open_at + 1 :])


def _tile_ops(text: str) -> list[tuple[str, list[str]]]:
    """``(op, args)`` of every ``wp::tile_<op>(...)`` call in ``text``."""
    return [(m.group(1), _call_args(text, m.end() - 1)) for m in _TILE_OP_PAT.finditer(text)]


def _code(line: str) -> str:
    t = line.strip()
    return "" if t.startswith("//") or t.startswith("#") else t


def classify_inlined_tiles(
    lines: list[str],
    inlined_tiles: dict[str, tuple[str, str, int, int]],
    kernel_distributed: set[str],
    block_n: int,
    error: type[Exception],
    kernel_name: str,
) -> set[str]:
    """Labels of the tile locals of inlined ``@wp.func`` bodies that hold one element per lane.

    ``inlined_tiles`` maps a mangled label to its parsed tile ctype
    ``(kind, dtype, rows, cols)``; ``kernel_distributed`` are the kernel's own
    distributed tiles (they reach inlined bodies as arguments). A tile is
    distributed when ``wp.tile(value)`` builds it or a scan / map derives it
    from distributed tiles only. Every other tile (``tile_load``, zeros,
    factorizations, ...) is replicated: each lane computes all of it, as the
    serial model does. A shape cannot tell the two apart (a 1-D ``tile_load``
    of ``block_dim`` elements has the shape of a lane-value tile), so this is
    decided by dataflow.
    """
    dist: set[str] = set()

    def is_dist(tok: str) -> bool:
        lb = tok[4:] if tok.startswith("var_") else tok
        return lb in dist or lb in kernel_distributed

    def fail(what: str, raw: str) -> None:
        raise error(
            f"Kernel {kernel_name!r}: {what} has no per-lane lowering on Metal inside an inlined "
            f"@wp.func of a block kernel (in {raw.strip()!r})"
        )

    changed = True
    rounds = 0
    while changed and rounds < 64:
        changed = False
        rounds += 1
        for raw in lines:
            t = _code(raw)
            m = _ASSIGN_PAT.match(t)
            if m is None:
                continue
            lhs, rhs = m.group(1)[4:], m.group(2).strip()
            if lhs not in inlined_tiles or lhs in dist:
                continue
            _kind, _dtype, rows, cols = inlined_tiles[lhs]
            if _TILE_CTOR_PAT.match(rhs):
                if rows != block_n or cols != 1:
                    fail("wp.tile() of a vector without preserve_type=True (a column per lane)", raw)
                dist.add(lhs)
                changed = True
                continue
            if re.fullmatch(r"var_\w+", rhs):
                if is_dist(rhs):
                    dist.add(lhs)
                    changed = True
                continue
            ops = _tile_ops(rhs)
            if len(ops) != 1:
                continue
            op, args = ops[0]
            if op in ("scan_inclusive", "scan_exclusive") and args and is_dist(args[0]):
                dist.add(lhs)
                changed = True
            elif op in _MAP_OPS:
                tiles = [a for a in args if a.startswith("var_") and (a[4:] in inlined_tiles or is_dist(a))]
                if tiles and all(is_dist(a) for a in tiles):
                    if rows != block_n or cols != 1:
                        fail("a tile_map of lane-value tiles with another shape", raw)
                    dist.add(lhs)
                    changed = True
    # Uses of the distributed tiles of inlined bodies.
    for raw in lines:
        t = _code(raw)
        if not t or "var_" not in t:
            continue
        toks = {tok[4:] for tok in _TOK_PAT.findall(t) if tok.startswith("var_")}
        used = toks & dist
        if not used:
            continue
        m = _ASSIGN_PAT.match(t)
        lhs = m.group(1)[4:] if m else None
        rhs = m.group(2).strip() if m else t
        if _DECL_ONLY_PAT.match(t):
            continue
        if lhs in dist and (_TILE_CTOR_PAT.match(rhs) or re.fullmatch(r"var_\w+", rhs)):
            continue
        if m is not None and re.fullmatch(r"var_\w+", rhs):
            # Copy of a distributed tile into a tile that is not one (a kernel
            # local or a function's return value).
            fail("copying a wp.tile() of a lane value to another tile", raw)
        ops = _tile_ops(t)
        if m is not None and lhs not in inlined_tiles and re.fullmatch(r"wp::untile\s*\(\s*var_\w+\s*\)", rhs):
            # ``wp.untile(t)``: the lane takes back its own element.
            continue
        if _UNTILE_PAT.search(t) or not ops:
            fail("this use of a wp.tile() of a lane value", raw)
        for op, args in ops:
            arg_labels = {a[4:] for a in args if a.startswith("var_")}
            if not (arg_labels & dist):
                continue
            if op not in _DISTRIBUTED_USE_OPS:
                fail(f"wp.tile_{op}() of a wp.tile() of a lane value", raw)
            if op == "extract" and len(args) != 2:
                fail("component indexing of a wp.tile() of a lane value", raw)
            if op in _MAP_OPS:
                tiles = [a for a in args if a.startswith("var_") and (a[4:] in inlined_tiles or is_dist(a))]
                if not all(is_dist(a) for a in tiles) or lhs is None or (lhs not in dist and lhs in inlined_tiles):
                    fail("a tile_map mixing lane-value tiles with other tiles", raw)
    return dist


@dataclass
class FlowResult:
    """Outcome of :func:`analyze`."""

    # Human-readable reasons the kernel cannot run as lanes (empty: fine).
    bad: list[str] = field(default_factory=list)
    # Distributed tiles indexed where not every lane is active.
    mirror: set[str] = field(default_factory=set)
    # Indices of ``tile_store`` lines of replicated tiles (need a block barrier first).
    replicated_stores: list[int] = field(default_factory=list)
    # Replicated tiles used (other than read by ``tile_extract``) under lane-dependent control flow.
    divergent_tiles: set[str] = field(default_factory=set)


@dataclass
class _Scope:
    kind: str  # "if" | "loop" | "do"
    div: bool  # entered under a lane-dependent condition
    jump_div: bool = False  # a lane-dependent break/continue left this loop / do block
    why: str = ""  # the statement that made it lane-dependent


def analyze(
    lines: list[str],
    distributed: set[str],
    singleton: set[str],
    block_n: int,
    replicated_tiles: set[str] = frozenset(),
    array_labels: set[str] = frozenset(),
) -> FlowResult:
    """Lane-dependence analysis of an inlined coop-block kernel body.

    ``distributed`` / ``singleton`` are tile labels (without ``var_``).
    ``replicated_tiles`` are the labels of the other tile locals.
    ``array_labels`` are array-typed arguments and locals: device memory is
    shared by the lanes, so a store of a lane's value does not make what
    another statement reads from the array at a uniform index lane-dependent
    (the kernel orders such accesses with its block barriers, as on CUDA).
    """
    res = FlowResult()
    n = len(lines)
    code = [_code(ln) for ln in lines]

    # Block structure: closing line of every opening line.
    close: dict[int, int] = {}
    stack: list[int] = []
    for i, t in enumerate(code):
        if not t:
            continue
        opens = t.endswith("{")
        closes = t.startswith("}")
        if closes and stack:
            close[stack.pop()] = i
        if opens:
            stack.append(i)
    for i in stack:
        close[i] = n - 1

    # Single-assignment facts for the 1-D ``wp.tid()`` form: ``tid / block_dim``
    # is the block index, the same on every lane of a block.
    assigned: dict[str, list[str]] = {}
    for t in code:
        m = _ASSIGN_PAT.match(t)
        if m:
            assigned.setdefault(m.group(1), []).append(m.group(2).strip())
    tid1d = {v for v, r in assigned.items() if r == ["builtin_tid1d()"]}
    bd = {v for v, r in assigned.items() if r in (["builtin_block_dim()"], [str(block_n)])}
    for _ in range(4):
        for v, r in assigned.items():
            if len(r) == 1:
                mc = _CAST_PAT.match(r[0])
                if mc and mc.group(1) in bd:
                    bd.add(v)

    def block_index(rhs: str) -> bool:
        md = _DIV_PAT.match(rhs)
        return bool(md) and md.group(1) in tid1d and md.group(2) in bd

    dist_toks = {f"var_{lb}" for lb in distributed}
    sing_toks = {f"var_{lb}" for lb in singleton}
    repl_toks = {f"var_{lb}" for lb in replicated_tiles}
    array_toks = {f"var_{lb}" for lb in array_labels}
    taint: set[str] = set(dist_toks)
    scopes: list[_Scope] = []
    state = {"sticky": False, "why": "", "at": ""}
    def_divergent: set[str] = set()

    def tainted(text: str) -> bool:
        return any(tok in taint for tok in _TOK_PAT.findall(text))

    def divergent() -> bool:
        return state["sticky"] or any(s.div or s.jump_div for s in scopes)

    def why() -> str:
        # The statement the lanes part ways at, for the error message.
        if state["sticky"]:
            return state["why"]
        return next((s.why for s in scopes if s.div or s.jump_div), "")

    # ``WARP_METAL_COOPFLOW_TRACE=1``: where each local first became lane-dependent.
    trace = os.environ.get("WARP_METAL_COOPFLOW_TRACE") == "1"
    origin: dict[str, str] = {}

    def set_taint(tok: str, value: bool) -> None:
        if tok in array_toks:
            return
        if value:
            if trace and tok not in taint:
                origin[tok] = f"{state['at']}   [control: {why() if divergent() else '-'}]"
            taint.add(tok)
        elif not scopes and tok not in dist_toks:
            taint.discard(tok)

    def lane_built(t: str) -> None:
        # CUDA has one tile per block. Here every lane holds such a tile in
        # full, which is the same thing only while all lanes' copies agree.
        res.bad.append(
            f"a tile that every lane holds in full is built or updated from a lane's own values (in {t!r})"
        )

    def jump(kind: str) -> None:
        # A lane-dependent break / continue: the lanes part ways until the
        # loop (or the ``do { } while (0)`` of an inlined early return) ends.
        if kind == "return":
            if not state["sticky"]:
                state["why"] = state["at"]
            state["sticky"] = True
            return
        for s in reversed(scopes):
            if s.kind in ("loop", "do"):
                if not s.jump_div:
                    s.why = s.why or state["at"]
                s.jump_div = True
                return
        if not state["sticky"]:
            state["why"] = state["at"]
        state["sticky"] = True

    def statement(i: int, t: str) -> None:
        div = divergent()
        m2 = _TID2D_PAT.match(t)
        if m2:
            set_taint(m2.group(1), div)
            taint.add(m2.group(2))
            return
        ops = _tile_ops(t)
        uniform_result = False
        if div and ops and any(op != "extract" for op, _a in ops):
            for tok in _TOK_PAT.findall(t):
                if tok in repl_toks:
                    res.divergent_tiles.add(tok[4:])
        for op, args in ops:
            first = args[0] if args else ""
            if op == "reduce":
                first = args[1] if len(args) > 1 else ""
            if op in _COLLECTIVE_OPS and (first in dist_toks or op == "from_thread"):
                if div:
                    res.bad.append(
                        f"wp.tile_{op}() over the lanes of a block runs under lane-dependent control flow "
                        f"(in {t!r}, after {why()!r})"
                    )
                if op in _UNIFORM_RESULT_OPS:
                    uniform_result = True
            elif op == "extract" and first in dist_toks:
                if div:
                    res.mirror.add(first[4:])
                elif not any(tainted(a) for a in args[1:]):
                    uniform_result = True
            elif op == "extract" and first in sing_toks:
                uniform_result = not any(tainted(a) for a in args[1:])
            elif op == "scatter_masked" and first in sing_toks:
                if div:
                    res.bad.append(
                        f"wp.tile_scatter_masked() into a one-element tile runs under lane-dependent control flow "
                        f"(in {t!r}, after {why()!r})"
                    )
                return
            elif op == "store" and args and args[-1] in repl_toks:
                if div:
                    res.bad.append(
                        f"wp.tile_store() of a tile that every lane holds in full runs under lane-dependent "
                        f"control flow (in {t!r}, after {why()!r})"
                    )
                elif args[-1] in taint:
                    res.bad.append(f"wp.tile_store() of a tile whose contents differ between lanes (in {t!r})")
                elif i not in res.replicated_stores:
                    res.replicated_stores.append(i)
            elif op in ("atomic_add", "atomic_sub") and args and args[-1] in repl_toks:
                res.bad.append(f"wp.tile_{op}() of a tile that every lane holds in full (in {t!r})")
        m = _ASSIGN_PAT.match(t)
        if m:
            lhs, rhs = m.group(1), m.group(2).strip()
            if lhs in dist_toks and div:
                def_divergent.add(lhs[4:])
            if uniform_result or block_index(rhs):
                value = div
            else:
                # Lane-dependent operands (a lane's own value, or one set where
                # not every lane ran); the place of the assignment alone is not.
                data = tainted(rhs) or "wp::atomic_" in rhs or "builtin_tid1d(" in rhs or "atomic_" in rhs
                value = div or data
                if data and lhs in repl_toks:
                    lane_built(t)
            set_taint(lhs, value)
            return
        if _DECL_ONLY_PAT.match(t):
            return
        mi = _INPLACE_PAT.match(t)
        if mi and (mi.group(1) not in repl_toks or "tile_" not in t):
            if mi.group(1) in repl_toks and (div or tainted(mi.group(2)) or "atomic_" in t):
                # ``t[i, j] = v`` (``wp::assign``): one lane's copy would change.
                lane_built(t)
            if div or tainted(mi.group(2)) or "atomic_" in t:
                set_taint(mi.group(1), True)
                if mi.group(1) in dist_toks and div:
                    def_divergent.add(mi.group(1)[4:])
            return
        # Anything else (out-parameter builtins, component stores, raw
        # statements): what it may write is lane-dependent if anything it
        # reads is, or if it runs under lane-dependent control flow.
        if div or tainted(t) or "atomic_" in t or "builtin_tid" in t:
            # An update in place (scatter, ``tile_add_inplace``) must happen on
            # every lane alike: its operands and the flow that reaches it.
            # Solvers (``tile_cholesky_inplace(fn, A)``) name their target last.
            if any(
                args[-1 if op.endswith("_inplace") and op not in _ELEMENTWISE_INPLACE_OPS else 0] in repl_toks
                for op, args in ops
                if args and op not in _TILE_READ_OPS
            ):
                # ``tile_scatter_add(t, i, j, v, mask)`` and the like with a lane's own operands.
                lane_built(t)
            for tok in _TOK_PAT.findall(t):
                if tok not in sing_toks:
                    set_taint(tok, True)

    def run(i0: int, i1: int) -> None:
        i = i0
        while i < i1:
            t = code[i]
            if not t:
                i += 1
                continue
            state["at"] = t
            mb = _IF_BREAK_PAT.match(t)
            if mb:
                if divergent() or tainted(mb.group(1)):
                    jump(mb.group(2))
                i += 1
                continue
            if t in ("break;", "continue;", "return;"):
                if divergent():
                    jump(t[:-1])
                i += 1
                continue
            if t.endswith("{") and not t.startswith("}"):
                j = close.get(i, i1)
                m_if = _IF_PAT.match(t)
                m_for = _FOR_PAT.match(t)
                m_wh = _WHILE_PAT.match(t)
                if m_if:
                    cond_div = tainted(m_if.group(1))
                    start = i
                    while True:
                        j = close.get(start, i1)
                        scopes.append(_Scope("if", cond_div, why=code[start]))
                        run(start + 1, j)
                        scopes.pop()
                        tj = code[j] if j < n else ""
                        if j < i1 and tj.startswith("}") and tj.endswith("{"):
                            # ``} else {`` / ``} else if (c) {``: a lane takes this arm
                            # depending on every condition of the chain so far.
                            m_ei = re.search(r"else\s+if\s*\((.*)\)\s*\{$", tj)
                            if m_ei:
                                cond_div = cond_div or tainted(m_ei.group(1))
                            start = j
                            continue
                        break
                elif m_for or m_wh or t == "do {":
                    if m_for:
                        parts = [p.strip() for p in m_for.group(1).split(";")]
                        header = m_for.group(1)
                        loop_var = None
                        if parts and parts[0]:
                            mv = re.match(r"^(?:int\s+|uint\s+)?((?:var_\w+)|(?:wp_for_it\d+))\s*=", parts[0])
                            loop_var = mv.group(1) if mv else None
                    else:
                        header = m_wh.group(1) if m_wh else ""
                        loop_var = None
                    scope = _Scope("do" if t == "do {" else "loop", False)
                    scopes.append(scope)
                    for _ in range(64):
                        before = (len(taint), scope.jump_div, scope.div, state["sticky"], len(res.mirror))
                        outer_div = state["sticky"] or any(s.div or s.jump_div for s in scopes[:-1])
                        if header and (outer_div or tainted(header)):
                            scope.div = True
                            scope.why = scope.why or t
                            if loop_var is not None:
                                taint.add(loop_var)
                        run(i + 1, j)
                        if scope.kind == "do":
                            break
                        if (len(taint), scope.jump_div, scope.div, state["sticky"], len(res.mirror)) == before:
                            break
                    scopes.pop()
                else:
                    # A bare block.
                    scopes.append(_Scope("if", False))
                    run(i + 1, j)
                    scopes.pop()
                i = j + 1
                continue
            if t.startswith("}"):
                i += 1
                continue
            statement(i, t)
            i += 1

    run(0, n)
    if trace and res.bad:
        import sys  # noqa: PLC0415

        for tok in sorted(origin, key=lambda k: (len(k), k)):
            print(f"coopflow: {tok} <- {origin[tok]}", file=sys.stderr)
    for lb in sorted(res.mirror & def_divergent):
        res.bad.append(
            f"the wp.tile() of a lane value 'var_{lb}' is built under lane-dependent control flow and indexed "
            "where not every lane is active"
        )
    # Mirrored tiles must only be defined by plain assignments.
    for lb in sorted(res.mirror):
        tok = f"var_{lb}"
        for t in code:
            if tok not in t:
                continue
            mi = _INPLACE_PAT.match(t)
            if (mi and mi.group(1) == tok) or re.search(rf"\bwp::tile_(?:scatter_\w+|assign)\s*\(\s*{tok}\b", t):
                res.bad.append(
                    f"the wp.tile() of a lane value '{tok}' is modified in place and indexed where not every "
                    f"lane is active (in {t!r})"
                )
    res.bad = list(dict.fromkeys(res.bad))
    return res


MIRROR_PREFIX = "__wp_tgm_"


def apply_mirrors(lines: list[str], mirror: dict[str, str], lane_expr: str, sync: str) -> tuple[list[str], list[str]]:
    """Keep a threadgroup copy of each tile in ``mirror`` (label -> element MSL type).

    After every assignment of the tile each lane publishes its element and the
    block synchronizes; ``wp::tile_extract(var_t, i)`` then reads slot ``i``,
    whichever lanes are active at that point. Returns ``(lines, declarations)``.
    """
    if not mirror:
        return lines, []
    out: list[str] = []
    toks = {f"var_{lb}": lb for lb in mirror}
    ext_pat = re.compile(r"\bwp::tile_extract\s*\(\s*(var_\w+)\s*,")
    for ln in lines:
        t = _code(ln)

        def repl(m: re.Match[str]) -> str:
            if m.group(1) not in toks:
                return m.group(0)
            return f"wp_tgm_read({MIRROR_PREFIX}{toks[m.group(1)]},"

        new_ln = ext_pat.sub(repl, ln) if t else ln
        out.append(new_ln)
        m = _ASSIGN_PAT.match(t) if t else None
        if m and m.group(1) in toks and not _DECL_ONLY_PAT.match(t):
            lb = toks[m.group(1)]
            out.append(f"    {MIRROR_PREFIX}{lb}[{lane_expr}] = var_{lb}; {sync};")
    decls = [f"    threadgroup {ty} {MIRROR_PREFIX}{lb}[32];" for lb, ty in mirror.items()]
    return out, decls
