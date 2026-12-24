# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed IR for Metal codegen — Phase 1 of the AST migration.

Warp emits its forward IR as a list of C++-like statement strings. The
existing regex-based codegen in :mod:`warp._src.codegen_metal` matches and
rewrites those strings line by line. This module parses each line once into
a small typed-node representation so downstream passes can walk a structured
tree instead of repeatedly running a 50+-pattern regex sweep over strings.

This is purely additive — the existing regex pipeline is unchanged. The
parser/emitter pair is exercised via a round-trip test that asserts
``emit(parse(lines)) == lines`` on every kernel reachable through
``mujoco_warp.step()``. Once we trust the parser end-to-end, follow-up
commits will migrate the preprocess passes onto it one at a time and
finally replace the body-emit loop in ``generate_msl_kernel``.

Design constraints:

- **Faithful to the IR.** A node carries enough information to re-emit the
  original line. We do not invent operations; we only categorize what's
  there.
- **Cheap.** One regex match per line, no fixed-point loops. The parser
  must beat the existing 50+-pattern intrinsic sweep handily.
- **Comprehensive.** Any line that appears in step()'s 80+ kernels must
  parse — unrecognized shapes are an error, not a soft fallback. If new
  patterns appear later we add them deliberately.
"""

from __future__ import annotations

import dataclasses
import functools
import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------
# All nodes carry the original ``raw`` line (with original indentation) so
# the round-trip emitter can reproduce input bit-exactly. Subsequent passes
# will replace nodes with rewritten versions and the emitter will format the
# new shape from the typed fields directly.


@dataclass(frozen=True)
class Node:
    """Base node — every parsed statement subclasses this."""

    raw: str
    """The original IR string, including leading indentation and trailing semicolon."""


@dataclass(frozen=True)
class Comment(Node):
    """``// some text`` — emitted by Warp for source-line tracking."""


@dataclass(frozen=True)
class Pragma(Node):
    """``#line 123 "file.py"`` directives."""


@dataclass(frozen=True)
class Empty(Node):
    """Blank line — preserved for round-trip fidelity."""


@dataclass(frozen=True)
class Return(Node):
    """``return;`` or ``return <value>;``.

    ``value`` is the bare expression text when present (single-value
    returning ``@wp.func`` helpers lower to this form), or ``None`` for
    a bare return. Top-level kernels never carry a value.
    """

    value: str | None = None


@dataclass(frozen=True)
class BlockOpen(Node):
    """``if (var_C) {`` — opens a body block.

    ``cond`` is the condition variable label or expression (e.g., ``"var_29"``
    or ``"!var_12"``). The structural pass folds matching ``BlockClose``
    nodes into nested ``If``/``Else`` (Phase 1.x).
    """

    cond: str


@dataclass(frozen=True)
class BlockElse(Node):
    """``} else {`` — between an if-body and its else-body."""


@dataclass(frozen=True)
class BlockClose(Node):
    """``}`` — closes the most recent open block."""


@dataclass(frozen=True)
class Label(Node):
    """``start_for_K:;`` / ``end_for_K:;`` / ``start_while_K:;`` / ``end_while_K:;``."""

    name: str  # e.g., "start_for_0", "end_while_3"


@dataclass(frozen=True)
class Goto(Node):
    """``goto start_for_K;`` etc."""

    target: str  # e.g., "start_for_0"


@dataclass(frozen=True)
class ForIterCmp(Node):
    """``if (iter_cmp(var_X) == 0) goto end_for_K;`` — Warp's loop-end test.

    Belongs to the for-loop preamble; the structural pass eats it.
    """

    iter_var: str  # the range iterator local label, e.g., "13"
    end_label: str  # e.g., "end_for_0"


@dataclass(frozen=True)
class WhileCondTest(Node):
    """``if ((var_C) == false) goto end_while_K;`` — Warp's while-loop test."""

    cond_var: str  # the condition local label
    end_label: str


@dataclass(frozen=True)
class Tid(Node):
    """``builtin_tid1d(var_X);`` / ``builtin_tid2d(var_X, var_Y);`` etc.

    ``arity`` is 1, 2, or 3; ``targets`` are the destination variable labels.
    """

    arity: int
    targets: tuple[str, ...]


@dataclass(frozen=True)
class Assign(Node):
    """``var_X = <rhs>;`` — an assignment.

    The RHS is a typed :class:`Expr`. For Phase 1 the parser categorizes the
    RHS just enough for downstream passes to recognize the operation; the
    expression's textual form is preserved in the node so an unmodified emit
    is straightforward.
    """

    lhs: str  # variable label being assigned to
    expr: Expr


@dataclass(frozen=True)
class VoidCall(Node):
    """A statement that calls a function for side effects (no LHS).

    Covers ``wp::array_store(...)``, ``wp::store(...)``, the 2-arg/3-arg
    in-place forms (``wp::*_inplace(...)``), ``printf(...)``, ``wp::assign(...)``,
    and user-function calls without an assignment.
    """

    op: str  # e.g., "array_store", "store", "assign_inplace", "printf", "user_call"
    args: tuple[str, ...]
    extra: tuple[tuple[str, Any], ...] = ()
    """For ``op == "user_call"``, holds ``(("name", "<func_name>"),)``."""


# ---------------------------------------------------------------------------
# Structured nodes — produced by the fold pass (Phase 1.1)
# ---------------------------------------------------------------------------
# These don't appear after :func:`parse`; they only exist after :func:`fold`
# has paired matching brace tokens and recognised for/while preambles.


@dataclass(frozen=True)
class If(Node):
    """An ``if`` block.

    Warp's IR lowers Python ``if/else`` to two separate ``if`` statements
    (the second on the negated condition), so we don't carry an else-arm.
    The condition is the bare expression text (e.g., ``"var_29"`` or
    ``"!var_12"``). ``raw_open`` and ``raw_close`` are the literal lines
    that bracket the block in the input — preserved verbatim so emission
    keeps the original indent.
    """

    cond: str
    body: tuple[Node, ...]
    raw_open: str
    raw_close: str


@dataclass(frozen=True)
class For(Node):
    """A dynamic-range ``for`` loop.

    Folded from Warp's 4-line goto-based opener
    (``wp::range`` / ``start_for_K:;`` / ``iter_cmp`` / ``iter_next``) plus
    the trailing ``goto start_for_K`` / ``end_for_K:;`` pair. ``range_var``
    is the local label of the ``wp::range_t`` value (its declaration is
    suppressed downstream — the MSL ``for`` declares the induction
    variable inline). ``start`` and ``stop`` are bare textual expressions
    (e.g., ``"0"``, ``"var_N"``, or for the 2-arg form ``"var_S"``,
    ``"var_E"``).
    """

    iter_var: str
    range_var: str
    start: str
    stop: str
    body: tuple[Node, ...]
    # Stride for the induction variable. ``"1"`` for the common 1-/2-arg
    # ``range(stop)`` / ``range(start, stop)`` forms; some kernel like
    # mujoco_warp's ``_solve_LD_sparse_fused`` use 3-arg ``range(start,
    # stop, step)`` where step is a runtime expression (e.g.
    # ``BLOCK_DIM = wp.block_dim()``).
    step: str = "1"


@dataclass(frozen=True)
class While(Node):
    """A ``while`` loop, folded from Warp's goto-based form.

    ``label_k`` is the numeric loop suffix (e.g., ``"3"`` for ``start_while_3``)
    used by the fold pass to rewrite mid-body ``goto start_while_K`` /
    ``goto end_while_K`` into :class:`Continue` / :class:`Break` and the
    canonical condition test into :class:`WhileCondBreak`.
    """

    label_k: str
    body: tuple[Node, ...]


@dataclass(frozen=True)
class Break(Node):
    """``break;`` — folded from a mid-body ``goto end_while_K``."""


@dataclass(frozen=True)
class Continue(Node):
    """``continue;`` — folded from a mid-body ``goto start_while_K``."""


@dataclass(frozen=True)
class WhileCondBreak(Node):
    """Folded form of ``if ((var_C) == false) goto end_while_K;``.

    Emitted as ``if (!var_C) { break; }`` so a structurally-rewritten
    while loop has no remaining ``goto`` references.
    """

    cond_var: str


@dataclass(frozen=True)
class _DoWhileZero(Node):
    """Synthetic ``do { body } while (0);`` wrapper used when an inlined
    function's body contains mid-function ``return`` statements that we
    rewrote to ``break`` — the wrapper makes those breaks exit the entire
    inlined region in one hop without a goto.
    """

    body: tuple[Node, ...]


@dataclass(frozen=True)
class _RawLine(Node):
    """A literal pre-formatted MSL line. Used by the inliner to emit
    variable declarations for the inlined locals (whose mangled names
    aren't in the host kernel's ``adj.variables`` table, so the standard
    declaration loop wouldn't emit them).
    """


# ---------------------------------------------------------------------------
# Expression nodes
# ---------------------------------------------------------------------------
# RHS shapes for ``Assign``. We don't fully decompose composite expressions
# (operator-form arithmetic from Warp's IR is preserved as a string in
# ``Raw``); we just identify the kind so passes can dispatch.


@dataclass(frozen=True)
class Expr:
    """Base — every expression carries its raw textual form so emit works
    even if a pass hasn't been migrated to construct from typed fields yet.
    """

    raw: str


@dataclass(frozen=True)
class Var(Expr):
    """``var_X`` — a bare variable reference."""

    label: str


@dataclass(frozen=True)
class Const(Expr):
    """A literal — ``0``, ``1.0f``, ``true``, etc."""

    value: str


@dataclass(frozen=True)
class Builtin(Expr):
    """``wp::name(args)`` — a builtin call. ``name`` is the bare function
    name (e.g., ``"address"``, ``"add"``, ``"vec_t"``). For type-parametric
    builtins (``vec_t``, ``mat_t``, ``quat_t``), the type tokens are part of
    ``raw`` and are re-parsed by downstream passes that need them.
    """

    name: str
    args: tuple[str, ...]


@dataclass(frozen=True)
class UserCall(Expr):
    """A non-builtin function call. The mangled name resolves to a
    ``warp._src.context.Function`` via the kernel's reference table —
    handled by the inliner (Phase 2).
    """

    name: str  # e.g., "_write_scalar_0"
    args: tuple[str, ...]


@dataclass(frozen=True)
class AddrOf(Expr):
    """``&(<inner>)`` — used by Warp for shape and struct-field pointers.

    ``inner_kind`` distinguishes ``"shape"`` (``&(var_arr.shape)``) from
    ``"field_arrow"`` (``&(var_struct->field)``) and ``"field_dot"``
    (``&(var_struct.field)``).
    """

    inner_kind: str
    inner_target: str  # arr/struct local label
    inner_field: str | None  # field name for struct field, else None


@dataclass(frozen=True)
class RawExpr(Expr):
    """An expression we don't decompose further — operator forms like
    ``(var_a == var_b)``, ``(var_a + var_b)``, ``!var_X``, ``var_X && var_Y``,
    or the result of an in-loop assignment alias ``var_X = var_Y``.

    Downstream passes that need to manipulate these can re-parse the raw
    string; the bulk-rewriting passes (intrinsic translation, finalize)
    operate on raw strings anyway.
    """


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

# Each pattern matches the FULL line (including trailing semicolon and any
# leading indentation). Patterns are checked in order — the first match
# wins. The order is important: more specific patterns must come first.

_SYNTH_TMP_PAT = re.compile(r"\bvar_(mtp\d+)\b")
_RE_EMPTY = re.compile(r"^\s*$")
_RE_COMMENT = re.compile(r"^\s*//")
_RE_PRAGMA = re.compile(r"^\s*#")
_RE_RETURN = re.compile(r"^\s*return\s*;\s*$")
_RE_RETURN_VALUE = re.compile(r"^\s*return\s+(?P<value>.+?)\s*;\s*$")
_RE_BLOCK_OPEN = re.compile(r"^\s*if\s*\(\s*(?P<cond>.+?)\s*\)\s*\{\s*$")
_RE_BLOCK_ELSE = re.compile(r"^\s*\}\s*else\s*\{\s*$")
_RE_BLOCK_CLOSE = re.compile(r"^\s*\}\s*$")
_RE_LABEL = re.compile(r"^\s*(?P<name>(?:start|end)_(?:for|while)_\d+)\s*:\s*;\s*$")
_RE_GOTO = re.compile(r"^\s*goto\s+(?P<target>\w+)\s*;\s*$")
_RE_FOR_ITER_CMP = re.compile(
    r"^\s*if\s*\(\s*iter_cmp\s*\(\s*var_(?P<iter>\w+)\s*\)\s*==\s*0\s*\)\s*"
    r"goto\s+(?P<end>end_for_\d+)\s*;\s*$"
)
_RE_WHILE_COND = re.compile(
    r"^\s*if\s*\(\s*\(\s*var_(?P<cond>\w+)\s*\)\s*==\s*false\s*\)\s*"
    r"goto\s+(?P<end>end_while_\d+)\s*;\s*$"
)
_RE_TID = re.compile(r"^\s*builtin_tid(?P<arity>\d)d?\s*\((?P<args>[^()]*)\)\s*;\s*$")
# Reverse-mode dual-variable resets (``adj_15 = int(0);``) assign to an
# ``adj_``-prefixed local rather than a ``var_`` one. They are parsed as
# ordinary assignments so they keep their position in the statement stream;
# the ``lhs`` keeps its ``adj_`` prefix so no downstream fold can mistake it
# for the same-numbered primal variable.
_RE_ASSIGN = re.compile(r"^(?P<indent>\s*)(?P<pfx>var_|adj_)(?P<lhs>\w+)\s*=\s*(?P<rhs>.+?)\s*;\s*$")
# Reverse-mode gradient accumulation onto a dual variable (``adj_0 += adj_ret;``).
# Emitted by ``Adjoint.add_return`` for every value-returning ``@wp.func``, so it
# only ever shows up inside an inlined function's reverse body. There is nothing
# for a fold to do with it — it passes through to MSL verbatim.
# Also ``var_`` targets: an inlined adjoint's ``adj_x += adj_ret`` after its
# dual was bound to a tile_map element temporary (``var_tm<k>_g<j>``).
_RE_ADJ_ACCUM = re.compile(r"^\s*(?:adj_\w+|var_tm\d+_g\d+)\s*(?:\+=|-=)\s*.+?;\s*$")
# ``adj_lights.intensities = adj_208;`` — the adjoint of a struct field,
# emitted by ``Adjoint.emit_Attribute`` for every ``s.field`` read. Passed
# through verbatim; the flat emitter decides what it means, since only there
# is the kernel's argument list known (see ``_ADJ_STRUCT_FIELD_STORE_PAT``).
_RE_ADJ_STRUCT_FIELD = re.compile(r"^\s*adj_\w+(?:\.\w+)+\s*(?:=|\+=|-=)")
_RE_VOID_CALL = re.compile(r"^(?P<indent>\s*)(?P<func>[\w:]+)\s*(?P<tpl><[^()]*>)?\s*\((?P<args>.*)\)\s*;\s*$")

# RHS shape recognizers used inside Assign parsing. Each captures just enough
# to label the operation; details that downstream passes need stay in the
# raw RHS string carried by the Expr.
_RE_RHS_VAR = re.compile(r"^var_(\w+)$")
_RE_RHS_BUILTIN = re.compile(r"^wp::(\w+)\b")
_RE_RHS_USER_CALL = re.compile(r"^(\w+)\s*\(")
_RE_RHS_ADDR_SHAPE = re.compile(r"^&\s*\(\s*var_(\w+)\s*\.\s*shape\s*\)$")
_RE_RHS_ADDR_FIELD_ARROW = re.compile(r"^&\s*\(\s*var_(\w+)\s*->\s*(\w+)\s*\)$")
_RE_RHS_ADDR_FIELD_DOT = re.compile(r"^&\s*\(\s*var_(\w+)\s*\.\s*(\w+)\s*\)$")


# Constant detection: Warp emits typed literals like ``0``, ``0.0f``, ``true``.
# We only mark the obvious shapes; anything richer falls through to RawExpr.
_RE_CONST = re.compile(r"^(?:-?\d+(?:\.\d*)?(?:[eE][+-]?\d+)?[uflLU]*|true|false)$")


class MetalASTParseError(ValueError):
    """Raised when a line doesn't match any known shape.

    The error carries the offending line so callers can surface it in a
    debuggable form — the right response is to add a recognizer for the new
    shape, never to silently fall back.
    """


def _split_top_level_args(s: str) -> list[str]:
    """Split a comma-separated arg list, respecting parens and angle brackets.

    ``a, b, c`` -> ``["a", "b", "c"]``
    ``foo(a, b), c`` -> ``["foo(a, b)", "c"]``
    ``vec_t<3, T>(x), y`` -> ``["vec_t<3, T>(x)", "y"]``
    """
    out: list[str] = []
    depth = 0
    angle_depth = 0
    last = 0
    for i, ch in enumerate(s):
        if ch == "(" or ch == "[" or ch == "{":
            depth += 1
        elif ch == ")" or ch == "]" or ch == "}":
            depth -= 1
        elif ch == "<":
            # Only count as angle bracket if it's part of a template ref —
            # cheap heuristic: preceded by an identifier or ``::``.
            if i > 0 and (s[i - 1].isalnum() or s[i - 1] == "_" or s[i - 1] == ":"):
                angle_depth += 1
        elif ch == ">":
            if angle_depth > 0:
                angle_depth -= 1
        elif ch == "," and depth == 0 and angle_depth == 0:
            out.append(s[last:i].strip())
            last = i + 1
    if last < len(s):
        tail = s[last:].strip()
        if tail:
            out.append(tail)
    return out


def _parse_rhs(rhs: str) -> Expr:
    """Categorize the RHS of an assignment into one of the Expr subclasses.

    The classification is shallow on purpose: we identify the shape so passes
    can dispatch (Builtin/UserCall/AddrOf/Var/Const/RawExpr), and leave any
    deeper structure encoded in the raw text. Operator-form expressions like
    ``(var_a == var_b)`` remain RawExpr — Warp's IR doesn't generate enough
    of them, and at the granularity we operate, intrinsic translation runs
    on raw strings anyway.
    """
    s = rhs.strip()

    m = _RE_RHS_VAR.match(s)
    if m:
        return Var(raw=s, label=m.group(1))

    if _RE_CONST.match(s):
        return Const(raw=s, value=s)

    m = _RE_RHS_ADDR_SHAPE.match(s)
    if m:
        return AddrOf(raw=s, inner_kind="shape", inner_target=m.group(1), inner_field=None)

    m = _RE_RHS_ADDR_FIELD_ARROW.match(s)
    if m:
        return AddrOf(raw=s, inner_kind="field_arrow", inner_target=m.group(1), inner_field=m.group(2))

    m = _RE_RHS_ADDR_FIELD_DOT.match(s)
    if m:
        return AddrOf(raw=s, inner_kind="field_dot", inner_target=m.group(1), inner_field=m.group(2))

    m = _RE_RHS_BUILTIN.match(s)
    if m:
        # Builtin: ``wp::name(args)`` or ``wp::name<types>(args)``. We capture
        # the bare name; passes that need to discriminate generic forms (vec_t,
        # mat_t, quat_t) re-parse from the raw string.
        name = m.group(1)
        # Find the opening paren of the call (if present); strip the optional
        # template parameter list between the name and ``(``.
        open_paren = s.find("(")
        if open_paren < 0 or s[-1] != ")":
            return RawExpr(raw=s)
        args = _split_top_level_args(s[open_paren + 1 : -1])
        return Builtin(raw=s, name=name, args=tuple(args))

    m = _RE_RHS_USER_CALL.match(s)
    if m and s[-1] == ")":
        # Non-``wp::`` call — user @wp.func, or a struct constructor like
        # ``StructName_<hash>()``. Treat both as UserCall; downstream passes
        # already distinguish struct-ctor (no args, name in struct table)
        # from real user calls.
        name = m.group(1)
        open_paren = s.find("(")
        args = _split_top_level_args(s[open_paren + 1 : -1])
        return UserCall(raw=s, name=name, args=tuple(args))

    return RawExpr(raw=s)


def parse_line(line: str) -> Node:
    """Parse a single Warp-IR line into a typed :class:`Node`.

    Raises :class:`MetalASTParseError` if no shape matches.
    """
    if _RE_EMPTY.match(line):
        return Empty(raw=line)
    if _RE_COMMENT.match(line):
        return Comment(raw=line)
    if _RE_PRAGMA.match(line):
        return Pragma(raw=line)
    if _RE_RETURN.match(line):
        return Return(raw=line, value=None)
    m = _RE_RETURN_VALUE.match(line)
    if m:
        return Return(raw=line, value=m.group("value"))

    m = _RE_LABEL.match(line)
    if m:
        return Label(raw=line, name=m.group("name"))

    m = _RE_FOR_ITER_CMP.match(line)
    if m:
        return ForIterCmp(raw=line, iter_var=m.group("iter"), end_label=m.group("end"))

    m = _RE_WHILE_COND.match(line)
    if m:
        return WhileCondTest(raw=line, cond_var=m.group("cond"), end_label=m.group("end"))

    m = _RE_GOTO.match(line)
    if m:
        return Goto(raw=line, target=m.group("target"))

    m = _RE_TID.match(line)
    if m:
        arity = int(m.group("arity"))
        args = [a.strip() for a in m.group("args").split(",") if a.strip()]
        targets = tuple(a[len("var_") :] if a.startswith("var_") else a for a in args)
        return Tid(raw=line, arity=arity, targets=targets)

    m = _RE_BLOCK_ELSE.match(line)
    if m:
        return BlockElse(raw=line)
    m = _RE_BLOCK_CLOSE.match(line)
    if m:
        return BlockClose(raw=line)

    m = _RE_BLOCK_OPEN.match(line)
    if m:
        return BlockOpen(raw=line, cond=m.group("cond").strip())

    m = _RE_ASSIGN.match(line)
    if m:
        rhs = m.group("rhs")
        lhs = m.group("lhs") if m.group("pfx") == "var_" else f"adj_{m.group('lhs')}"
        return Assign(raw=line, lhs=lhs, expr=_parse_rhs(rhs))

    if _RE_ADJ_ACCUM.match(line):
        return _RawLine(raw=line)

    if _RE_ADJ_STRUCT_FIELD.match(line):
        return _RawLine(raw=line)

    m = _RE_VOID_CALL.match(line)
    if m:
        func_full = m.group("func")
        # Distinguish wp::name from user calls and printf.
        if func_full == "printf":
            op = "printf"
            args_raw = m.group("args")
            args = tuple(_split_top_level_args(args_raw))
            return VoidCall(raw=line, op=op, args=args, extra=())
        if func_full.startswith("wp::"):
            op = func_full[len("wp::") :]
            args_raw = m.group("args")
            args = tuple(_split_top_level_args(args_raw))
            return VoidCall(raw=line, op=op, args=args, extra=())
        # User function call without LHS.
        args = tuple(_split_top_level_args(m.group("args")))
        return VoidCall(raw=line, op="user_call", args=args, extra=(("name", func_full),))

    raise MetalASTParseError(f"unrecognised IR line: {line!r}")


def parse(lines: list[str]) -> list[Node]:
    """Parse a kernel's forward IR into a flat list of typed nodes.

    Phase 1 keeps the structure flat — control-flow tokens (BlockOpen /
    BlockClose / BlockElse / Label / Goto) appear in the list as siblings.
    A later pass folds matched if/else and for/while regions into nested
    :class:`If` / :class:`For` / :class:`While` nodes so visitors can recurse.
    """
    return [parse_line(line) for line in canonicalize_constant_loops(lines)]


# ---------------------------------------------------------------------------
# Rolled constant-range loops (Warp > 1.18, GH-1954)
# ---------------------------------------------------------------------------
# A constant ``range()`` longer than ``max_unroll`` with no ``break`` /
# ``continue`` is lowered with a plain ``int32`` counter instead of a
# ``wp::range_t``:
#
#   forward                                   reverse
#   var_X = START;                            var_X = LAST;
#   start_for_K:;                             start_for_K:;
#       if (var_X >= STOP) goto end_for_K;        if (var_X < START) goto end_for_K;
#       var_Y = var_X;                            var_Y = var_X;
#       var_X += STEP;                            var_X -= STEP;
#
# (``<=`` / ``>`` for a negative step). The reverse opener carries its own
# bounds, so no ``wp::iter_reverse`` / replayed ``wp::range`` is involved.
# Both are rewritten to the ``wp::range`` / ``iter_cmp`` / ``iter_next``
# opener of older Warp, which the structural fold already turns into a native
# ``for``. The range object gets a fresh ``var_X__crange`` name: ``var_X``
# itself is an ordinary declared ``int32`` local that the replay still assigns
# (``var_X = START;`` standing alone), so its declaration must survive the
# fold's range-object decl suppression.

_CRANGE_INIT = re.compile(r"^(?P<indent>\s*)var_(?P<it>\w+)\s*=\s*(?P<value>-?\d+)\s*;\s*$")
_CRANGE_LABEL = re.compile(r"^\s*start_for_(?P<k>\d+)\s*:\s*;\s*$")
_CRANGE_TEST = re.compile(
    r"^(?P<indent>\s*)if\s*\(\s*var_(?P<it>\w+)\s*(?P<op>>=|<=|<|>)\s*(?P<bound>-?\d+)\s*\)\s*"
    r"goto\s+end_for_(?P<k>\d+)\s*;\s*$"
)
_CRANGE_VALUE = re.compile(r"^(?P<indent>\s*)var_(?P<val>\w+)\s*=\s*var_(?P<it>\w+)\s*;\s*$")
_CRANGE_STEP = re.compile(r"^\s*var_(?P<it>\w+)\s*(?P<op>\+=|-=)\s*(?P<step>-?\d+)\s*;\s*$")
CRANGE_SUFFIX = "__crange"


def canonicalize_constant_loops(lines: list[str]) -> list[str]:
    """Rewrite rolled constant-range loop openers to the ``wp::range`` form.

    Lines that do not form the five-line opener described above pass through
    unchanged, so IR from Warp <= 1.18 (and any loop that keeps a
    ``wp::range_t``) is unaffected. An opener whose comparison and step
    disagree raises :class:`MetalASTParseError` instead of guessing the
    iteration space.
    """
    lines = list(lines)
    if not any("start_for_" in ln for ln in lines):
        return lines
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        m_init = _CRANGE_INIT.match(lines[i])
        m_label = _CRANGE_LABEL.match(lines[i + 1]) if m_init and i + 4 < n else None
        if m_label is None:
            out.append(lines[i])
            i += 1
            continue
        m_test = _CRANGE_TEST.match(lines[i + 2])
        m_value = _CRANGE_VALUE.match(lines[i + 3])
        m_step = _CRANGE_STEP.match(lines[i + 4])
        it = m_init.group("it")
        if not (
            m_test
            and m_value
            and m_step
            and m_test.group("k") == m_label.group("k")
            and m_test.group("it") == it
            and m_value.group("it") == it
            and m_step.group("it") == it
        ):
            out.append(lines[i])
            i += 1
            continue
        init = int(m_init.group("value"))
        bound = int(m_test.group("bound"))
        step = int(m_step.group("step"))
        cmp_op, step_op = m_test.group("op"), m_step.group("op")
        if step == 0:
            raise MetalASTParseError(f"constant range loop with zero step: {lines[i + 4]!r}")
        if step_op == "+=" and cmp_op == (">=" if step > 0 else "<="):
            # Forward: START, STOP, STEP as written.
            start, stop, rstep = init, bound, step
        elif step_op == "-=" and cmp_op == ("<" if step > 0 else ">"):
            # Reverse: LAST down to START (inclusive) in steps of -STEP.
            start, stop, rstep = init, bound - step, -step
        else:
            raise MetalASTParseError(
                f"constant range loop opener with inconsistent test/step: {lines[i + 2].strip()!r} / {lines[i + 4].strip()!r}"
            )
        rng = f"var_{it}{CRANGE_SUFFIX}"
        k = m_label.group("k")
        out.append(f"{m_init.group('indent')}{rng} = wp::range({start}, {stop}, {rstep});")
        out.append(lines[i + 1])
        out.append(f"{m_test.group('indent')}if (iter_cmp({rng}) == 0) goto end_for_{k};")
        out.append(f"{m_value.group('indent')}var_{m_value.group('val')} = wp::iter_next({rng});")
        i += 5
    return out


def emit(nodes: list[Node]) -> list[str]:
    """Re-emit a parsed node list as IR strings.

    Flat nodes emit their raw line; structured nodes emit their open/close
    pair around a recursive walk of their body.
    """
    out: list[str] = []
    _emit_into(nodes, out, [0])
    return out


@functools.lru_cache(maxsize=4096)
def _var_write_pat(name: str) -> re.Pattern[str]:
    """Statements that may write the local ``var_<name>``: (compound)
    assignment, increment / decrement, taking its address, or a
    statement-level call on it (``wp::assign(var_X, ...)``; adjoint calls
    only read the primal). Over-approximates, which only costs a copy."""
    ref = rf"var_{name}"
    return re.compile(
        rf"(?:\b{ref}\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|\+\+\s*{ref}\b|--\s*{ref}\b"
        rf"|\b{ref}\s*(?:\+\+|--)|&\s*\(?\s*{ref}\b"
        rf"|^\s*(?!(?:if|while|for|switch|return)\b|(?:wp::)?(?:wp_)?adj_)(?:wp::)?\w+\s*\(\s*&?\s*{ref}\b)"
    )


def _loop_bound_captures(n: For, k: int) -> tuple[list[str], str, str]:
    """Freeze a ``for`` loop's stop / step when its body writes a variable
    they read.

    ``wp::range`` (warp/native/range.h) evaluates start / stop / step once,
    when the range object is built; a C ``for`` header re-reads its
    condition and increment every iteration. A loop that reassigns its own
    bound (``for i in range(0, n, s): n = n - 1``, which Warp's IR writes
    back into the very local the header reads) therefore ran a different
    number of iterations on Metal. Such bounds are copied into ``const int``
    locals right before the loop (``wp::range`` takes ``int``, so the
    conversion matches). Loops whose bounds the body never writes are
    emitted unchanged.
    """
    exprs = {"stop": n.stop, "step": n.step}
    refs = {key: set(re.findall(r"\bvar_(\w+)\b", e)) for key, e in exprs.items()}
    names = refs["stop"] | refs["step"]
    if not names:
        return [], n.stop, n.step
    body: list[str] = []
    _emit_into(list(n.body), body, [0])
    written = {nm for nm in names if any(_var_write_pat(nm).search(ln) for ln in body if f"var_{nm}" in ln)}
    pre: list[str] = []
    out = dict(exprs)
    for key, e in exprs.items():
        if refs[key] & written:
            cap = f"wp_rng{k}_{key}_{n.range_var}"
            pre.append(f"const int {cap} = ({e});")
            out[key] = cap
    return pre, out["stop"], out["step"]


def _emit_into(nodes, out: list[str], counter: list[int]) -> None:
    for n in nodes:
        if isinstance(n, If):
            out.append(n.raw_open)
            _emit_into(list(n.body), out, counter)
            out.append(n.raw_close)
        elif isinstance(n, For):
            # Match the existing ``_preprocess_for_loops`` output, which
            # emits the synthetic ``for (...) {`` and matching ``}`` at
            # column 0 regardless of nesting.
            #
            # The iter_var is declared at function scope (its decl is
            # emitted by the kernel-level decl loop, not skipped) so that
            # later code outside the loop body can still reference it —
            # this matches Warp's flat IR semantics and is required by
            # mujoco_warp's iterative linesearch which mutates the iter
            # var inside an early-break path. We therefore *don't* re-
            # declare with ``int`` here; just assign in the init clause.
            iv = n.iter_var
            pre, stop, step = _loop_bound_captures(n, counter[0])
            if pre:
                counter[0] += 1
                out.extend(pre)
            if step == "1":
                inc = f"++var_{iv}"
            else:
                inc = f"var_{iv} += {step}"
            # NB: emits ``<`` regardless of step sign. A post-emit pass
            # in :mod:`codegen_metal` rewrites ``<`` to ``>`` for
            # negative-step ranges (see ``_fix_negative_step_for_loops``).
            out.append(f"for (var_{iv} = {n.start}; var_{iv} < {stop}; {inc}) {{")
            _emit_into(list(n.body), out, counter)
            out.append("}")
        elif isinstance(n, While):
            # Same column-0 convention as ``_preprocess_while_loops``.
            out.append("while (true) {")
            _emit_into(list(n.body), out, counter)
            out.append("}")
        elif isinstance(n, _DoWhileZero):
            # Inlined function bodies that contain mid-function returns get
            # wrapped in ``do { ... } while (0);`` so the rewritten breaks
            # exit the whole region in one hop. MSL accepts ``do/while``.
            out.append("do {")
            _emit_into(list(n.body), out, counter)
            out.append("} while (0);")
        else:
            out.append(n.raw)


# ---------------------------------------------------------------------------
# Structural fold (Phase 1.1)
# ---------------------------------------------------------------------------
# Recognise the goto/label patterns that Warp emits for dynamic ranges and
# while loops and fold them into structured For / While nodes whose body is
# a recursively-folded list. Also pair every BlockOpen with its matching
# BlockClose / BlockElse and produce :class:`If` nodes.
#
# The fold is OUTPUT-EQUIVALENT to running ``_preprocess_for_loops`` then
# ``_preprocess_while_loops`` from :mod:`warp._src.codegen_metal`: emitting
# the folded tree produces the same lines those preprocessors do. This is
# the validation contract for Phase 1.1 — we don't reinvent the rewrite,
# just structure it.


# The arguments are ordinary ``var_X`` locals in the forward IR, but
# ``lower_reverse_ranges`` synthesises range lines whose bounds are computed
# expressions, so this accepts anything without a top-level comma.
_RANGE_LINE = re.compile(r"^\s*var_(?P<dst>\w+)\s*=\s*wp::range\s*\((?P<args>.*)\)\s*;\s*$")
_INDENT_OF = re.compile(r"^(\s*)")


def _leading_indent(s: str) -> str:
    """Return the leading whitespace of ``s``."""
    m = _INDENT_OF.match(s)
    return m.group(1) if m else ""


def _range_bounds(args_text: str) -> tuple[str, str, str] | None:
    """``(start, stop, step)`` expressions for a ``wp::range(...)`` arg list."""
    args = [a.strip() for a in _split_top_level_args(args_text) if a.strip()]
    if len(args) == 1:
        return "0", args[0], "1"
    if len(args) == 2:
        return args[0], args[1], "1"
    if len(args) == 3:
        return args[0], args[1], args[2]
    return None


# ---------------------------------------------------------------------------
# Reverse-mode range loops
# ---------------------------------------------------------------------------
# A ``for`` loop's reverse pass does not appear in ``body_replay`` at all —
# Warp keeps only the ``wp::range(...)`` construction there and puts the whole
# loop, forward recompute included, in ``body_reverse``, opened by
# ``var_R = wp::iter_reverse(var_R);``. There is no ``range_t`` value in MSL
# (the fold turns every loop into a native ``for``), so the reversed iterator
# has to be resolved statically: look up the original bounds and emit the
# reversed range that ``warp/native/range.h``'s ``iter_reverse`` computes.

_ITER_REVERSE_LINE = re.compile(
    r"^(?P<indent>\s*)var_(?P<dst>\w+)\s*=\s*wp::iter_reverse\s*\(\s*var_(?P<src>\w+)\s*\)\s*;\s*$"
)
_ADJ_RANGE_LINE = re.compile(r"^\s*wp::adj_range\s*\(.*\)\s*;\s*$")
_START_FOR_LABEL = re.compile(r"^\s*start_for_\d+\s*:\s*;\s*$")


def _static_int(expr: str, const_ints: dict[str, int]) -> int | None:
    """Value of ``expr`` if it is an integer literal or a known const local."""
    s = expr.strip()
    if s.startswith("var_"):
        return const_ints.get(s[len("var_") :])
    try:
        return int(s)
    except ValueError:
        return None


_PRE_LOOP_ASSIGN = re.compile(r"^\s*var_\w+\s*=\s*[^;]*;\s*$")


def lower_reverse_ranges(sections: list[list[str]], const_ints: dict[str, int], what: str) -> list[list[str]]:
    """Replace ``iter_reverse`` openers with the equivalent reversed range.

    Also drops the now-unused forward ``wp::range(...)`` construction (its only
    consumer is the ``iter_reverse``) and the no-op ``wp::adj_range(...)``.

    ``sections`` (replay, then reverse) is processed as one stream — the range
    a reverse loop reopens is constructed in the replay — and returned with the
    same split.
    """
    from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

    lines = [line for section in sections for line in section]
    bounds_at = []
    total = 0
    for section in sections:
        total += len(section)
        bounds_at.append(total)

    defs: dict[str, tuple[str, str, str]] = {}
    out: list[str] = []
    out_bounds: list[int] = []

    def _opens_loop(i: int, dst: str) -> bool:
        # Loop-carried copies may sit between the range and its label
        # (see ``_hoist_pre_loop_assigns``).
        for line_ in lines[i + 1 :]:
            if _is_inert_line(line_):
                continue
            if (
                _PRE_LOOP_ASSIGN.match(line_)
                and not _RANGE_LINE.match(line_)
                and not _ITER_REVERSE_LINE.match(line_)
                and not re.search(rf"\bvar_{dst}\b", line_)
            ):
                continue
            return bool(_START_FOR_LABEL.match(line_))
        return False
    for i, line in enumerate(lines):
        while len(out_bounds) < len(bounds_at) and bounds_at[len(out_bounds)] == i:
            out_bounds.append(len(out))
        m = _RANGE_LINE.match(line)
        if m is not None:
            bounds = _range_bounds(m.group("args"))
            if bounds is not None:
                defs[m.group("dst")] = bounds
                # Keep it only when it opens a real forward loop; standing
                # alone it is just the record the reverse pass reads.
                if not _opens_loop(i, m.group("dst")):
                    continue
            out.append(line)
            continue

        if _ADJ_RANGE_LINE.match(line):
            continue

        m = _ITER_REVERSE_LINE.match(line)
        if m is None:
            out.append(line)
            continue

        bounds = defs.get(m.group("src"))
        if bounds is None:
            raise MetalCodegenError(
                f"reverse-mode loop in {what}: cannot resolve the range behind `wp::iter_reverse(var_{m.group('src')})`"
            )
        start, stop, step = bounds
        k = _static_int(step, const_ints)
        # Mirrors ``wp::iter_reverse`` in warp/native/range.h. Integer division
        # truncates toward zero in both C++ and MSL, so the expression carries
        # over unchanged. An empty forward range (including step == 0) reverses
        # to an empty range (GH-2046): with |step| > 1 the truncating division
        # alone would yield one spurious iteration at ``start``.
        if k == 0:
            rev_start, rev_stop, rev_step = "0", "0", "1"  # degenerate: empty
        elif k is not None:
            adjust = -1 if k > 0 else 1
            rev_start = f"(({start}) + (({stop}) - ({start}) {'-' if adjust < 0 else '+'} 1) / {k} * {k})"
            rev_stop = f"(({start}) - ({k}))"
            rev_step = str(-k)
            if abs(k) > 1:
                nonempty = f"(({start}) < ({stop}))" if k > 0 else f"(({start}) > ({stop}))"
                rev_start = f"({nonempty} ? {rev_start} : ({start}))"
                rev_stop = f"({nonempty} ? {rev_stop} : ({start}))"
        elif not re.fullmatch(r"-?var_\w+", step.strip()):
            raise MetalCodegenError(
                f"reverse-mode loop in {what}: the loop step ({step}) is neither a compile-time "
                f"constant nor a local, so the reversed iteration bounds cannot be computed"
            )
        else:
            # Runtime step (``range(a, b, s)`` with a kernel argument ``s``):
            # the same formula with the sign tests at run time. The division
            # only runs on the non-empty branch, so a zero step never divides;
            # the for-loop fold gives the runtime step its direction test
            # (``_fix_dynamic_step_for_loops``), where ``start == stop`` runs
            # no iteration for either sign or a zero step.
            s_, b_, k_ = f"({start})", f"({stop})", f"({step})"
            pos = f"({k_} > 0 && {s_} < {b_})"
            neg = f"({k_} < 0 && {s_} > {b_})"
            rev_start = (
                f"({pos} ? ({s_} + ({b_} - {s_} - 1) / {k_} * {k_}) : "
                f"({neg} ? ({s_} + ({b_} - {s_} + 1) / {k_} * {k_}) : {s_}))"
            )
            rev_stop = f"(({pos} || {neg}) ? ({s_} - {k_}) : {s_})"
            # A bare ``-var_X`` keeps the for header in the shape the step
            # passes match (``[^)]+``); reversing a reversed range
            # (the adjoint of ``reversed(range(...))``) negates it back.
            step_ = step.strip()
            rev_step = step_[1:] if step_.startswith("-") else f"-{step_}"
        # The reversed range can itself be reversed again (the adjoint of an
        # in-kernel ``reversed(range(...))``), so record its bounds too.
        defs[m.group("dst")] = (rev_start, rev_stop, rev_step)
        if not _opens_loop(i, m.group("dst")):
            # The replay of an in-kernel ``reversed(range(...))``: only the
            # record the reverse pass reopens, like a standing ``wp::range``.
            continue
        out.append(f"{m.group('indent')}var_{m.group('dst')} = wp::range({rev_start}, {rev_stop}, {rev_step});")

    while len(out_bounds) < len(bounds_at):
        out_bounds.append(len(out))
    result: list[list[str]] = []
    lo = 0
    for hi in out_bounds:
        result.append(out[lo:hi])
        lo = hi
    return result


def fold(nodes: list[Node], query_iter_vars: dict[str, str] | None = None) -> tuple[list[Node], set[str]]:
    """Fold for/while/if patterns into structured nodes.

    Returns ``(folded_nodes, vars_to_skip_decl)`` where the second value
    lists the local labels whose top-level declaration must be suppressed
    (the ``wp::range_t`` iterator object and the for-loop induction
    variable, both of which the synthetic ``for`` line declares inline).

    ``query_iter_vars`` maps local labels of spatial-query-typed iterator
    objects to their ctype (see :func:`query_iterator_vars`); it lets the
    fold recognize Python-style ``for x in <query>`` loops, which share
    the label / ``iter_cmp`` / ``iter_next`` shape with ``range`` loops
    but iterate an opaque query object instead of a ``wp::range_t``.
    """
    skip: set[str] = set()
    nodes = _hoist_pre_loop_assigns(nodes)
    folded, _ = _fold_range(nodes, 0, len(nodes), end_label=None, skip=skip, query_iter_vars=query_iter_vars)
    return folded, skip


def _hoist_pre_loop_assigns(nodes: list[Node]) -> list[Node]:
    """Move assignments Warp places between a loop's ``wp::range`` and its
    ``start_for_K:;`` label in front of the ``wp::range`` line.

    When a variable reassigned inside a loop already holds a value (e.g. a
    ``for kk in range(i)`` index reused by a second loop inside an unrolled
    ``range(wp.static(N))``), Warp emits the loop-carried copy
    (``var_26 = wp::copy(var_18);``) after the range object, which breaks
    the 4-line opener :func:`_match_for_opener` folds and leaves a raw
    ``wp::iter_next`` behind. Moving the copies is safe when they neither
    read the range object nor write a variable the range bounds read.
    """
    out = list(nodes)
    i = 0
    while i < len(out):
        n = out[i]
        m = _RANGE_LINE.match(n.raw) if isinstance(n, Assign) else None
        if m is None:
            i += 1
            continue
        range_var = m.group("dst")
        bound_refs = set(re.findall(r"\bvar_(\w+)\b", m.group("args")))
        j = i + 1
        while j < len(out) and isinstance(out[j], Assign) and not _RANGE_LINE.match(out[j].raw):
            a = out[j]
            if a.lhs in bound_refs or a.lhs == range_var or re.search(rf"\bvar_{range_var}\b", a.expr.raw):
                break
            j += 1
        if j > i + 1 and j < len(out) and isinstance(out[j], Label) and out[j].name.startswith("start_for_"):
            out[i:j] = [*out[i + 1 : j], n]
            i = j + 1
            continue
        i += 1
    return out


# Query-object ctypes whose Python-style iterator protocol the MSL header
# implements (``wp_iter_cmp`` / ``wp_iter_next`` overloads on the unified
# ``wp_bvh_query_t`` and on ``wp_hash_grid_query_t``). The float16/float64
# hash-grid variants (``_h`` / ``_d``) are recognized separately so the
# fold can raise a targeted unsupported-type error instead of the generic
# remaining-intrinsic one.
_ITER_QUERY_SUPPORTED_CTYPES = frozenset({"wp::bvh_query_t", "wp::mesh_query_aabb_t", "wp::hash_grid_query_f"})

_ITER_NEXT_LINE = re.compile(r"^\s*var_(\w+)\s*=\s*wp::iter_next\s*\(\s*var_(\w+)\s*\)\s*;\s*$")


def query_iterator_vars(adj, subs: dict[str, str] | None = None) -> dict[str, str]:
    """Map local labels of query-typed iterator objects to their ctype.

    Feeds :func:`fold`'s ``query_iter_vars`` — the iterator object's IR
    type is what tells the fold whether the MSL header's ``wp_iter_cmp``
    / ``wp_iter_next`` protocol applies to a ``for x in <iter>`` loop.
    ``subs`` is the inliner's substitution map; when given, labels are
    translated to their post-inline (mangled or caller-bound) names.
    """
    out: dict[str, str] = {}
    for var in list(getattr(adj, "args", ())) + list(adj.variables):
        try:
            ctype = var.ctype()
        except Exception:
            continue
        if ctype not in _ITER_QUERY_SUPPORTED_CTYPES and not ctype.startswith("wp::hash_grid_query_"):
            continue
        name = f"var_{var.label}"
        if subs is not None:
            name = subs.get(name, name)
        if name.startswith("var_"):
            out[name[len("var_") :]] = ctype
    return out


def _try_fold_query_for(
    nodes: list[Node],
    i: int,
    end: int,
    skip: set[str],
    query_iter_vars: dict[str, str] | None,
) -> tuple[While, int] | None:
    """Fold the 3-line iterator opener over a spatial query object.

    Python's ``for f in wp.mesh_query_aabb(...)`` lowers to the same
    label / ``iter_cmp`` / ``iter_next`` shape as ``range`` loops, but the
    iterator is constructed by an ordinary preceding assignment (any
    expression) rather than a ``wp::range`` call, so ``_match_for_opener``
    doesn't claim it. Native semantics: ``iter_cmp`` ADVANCES the query
    and returns whether an item was found; ``iter_next`` reads the stored
    hit back. The loop therefore lowers to the exact goto semantics as a
    ``While`` whose body leads with two raw MSL lines:

        while (true) {
            if (!wp_iter_cmp(var_Q)) { break; }
            var_Y = wp_iter_next(var_Q);
            ...
        }

    ``continue`` inside the body returns to the condition, which advances
    the query — identical to ``goto start_for_K`` in the flat IR.

    Returns ``(while_node, next_index)`` or ``None`` when the shape does
    not match. Raises for recognized-but-unsupported iterator types
    (``hash_grid_query_t``) so the user gets a targeted message.
    """
    if not query_iter_vars or i + 2 >= end:
        return None
    n0 = nodes[i]
    if not isinstance(n0, Label) or not n0.name.startswith("start_for_"):
        return None
    k_suffix = n0.name[len("start_for_") :]
    n1 = nodes[i + 1]
    if not isinstance(n1, ForIterCmp) or n1.end_label != f"end_for_{k_suffix}":
        return None
    n2 = nodes[i + 2]
    if not isinstance(n2, Assign):
        return None
    m = _ITER_NEXT_LINE.match(n2.raw)
    if m is None or m.group(2) != n1.iter_var:
        return None
    query_var = n1.iter_var
    ctype = query_iter_vars.get(query_var)
    if ctype is None:
        return None
    if ctype not in _ITER_QUERY_SUPPORTED_CTYPES:
        from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

        raise MetalCodegenError(f"MSL codegen: 'for ... in' iteration over {ctype!r} is not supported on Metal yet")
    iter_var = m.group(1)
    body_nodes, after = _fold_range(
        nodes, i + 3, end, end_label=f"end_for_{k_suffix}", skip=skip, query_iter_vars=query_iter_vars
    )
    body_nodes = _drop_goto(body_nodes, f"start_for_{k_suffix}", end_target=f"end_for_{k_suffix}")
    if body_nodes and isinstance(body_nodes[-1], Continue):
        body_nodes = body_nodes[:-1]
    pre = (
        _RawLine(raw=f"if (!wp_iter_cmp(var_{query_var})) {{ break; }}"),
        _RawLine(raw=f"var_{iter_var} = wp_iter_next(var_{query_var});"),
    )
    return While(raw=n0.raw, label_k=f"qfor_{k_suffix}", body=pre + tuple(body_nodes)), after


def _match_for_opener(nodes: list[Node], i: int) -> tuple[Node, str, str, str, str, str, str] | None:
    """If ``nodes[i:i+4]`` is a Warp for-loop opener, return its parts.

    Returns ``(range_assign, range_var, start_expr, stop_expr, step_expr,
    iter_var, k_suffix)`` or ``None`` if the 4-line shape doesn't match.
    """
    if i + 3 >= len(nodes):
        return None
    n0 = nodes[i]
    if not isinstance(n0, Assign):
        return None
    m = _RANGE_LINE.match(n0.raw)
    if not m:
        return None
    range_var = m.group("dst")
    bounds = _range_bounds(m.group("args"))
    if bounds is None:
        return None
    start_expr, stop_expr, step_expr = bounds

    n1 = nodes[i + 1]
    if not isinstance(n1, Label) or not n1.name.startswith("start_for_"):
        return None
    k_suffix = n1.name[len("start_for_") :]

    n2 = nodes[i + 2]
    if not isinstance(n2, ForIterCmp):
        return None
    if n2.iter_var != range_var:
        return None
    if n2.end_label != f"end_for_{k_suffix}":
        return None

    n3 = nodes[i + 3]
    if not isinstance(n3, Assign):
        return None
    # The iter_next assignment looks like ``var_Y = wp::iter_next(var_X);``.
    iter_next_match = re.match(r"^\s*var_(\w+)\s*=\s*wp::iter_next\s*\(\s*var_(\w+)\s*\)\s*;\s*$", n3.raw)
    if not iter_next_match or iter_next_match.group(2) != range_var:
        return None
    iter_var = iter_next_match.group(1)
    return n0, range_var, start_expr, stop_expr, step_expr, iter_var, k_suffix


def _fold_range(
    nodes: list[Node],
    start: int,
    end: int,
    end_label: str | None,
    skip: set[str],
    query_iter_vars: dict[str, str] | None = None,
) -> tuple[list[Node], int]:
    """Fold ``nodes[start:end]`` into structured form.

    ``end_label`` (when not ``None``) is the matching close label for the
    enclosing structure; encountering it stops the fold and returns the
    consumed range. The single-pass scan handles for-loops, while-loops,
    and if blocks — anything else passes through unchanged.

    Returns ``(folded_nodes, next_index)`` where ``next_index`` is the
    position immediately after the consumed range (one past ``end_label``).
    """
    out: list[Node] = []
    i = start
    while i < end:
        n = nodes[i]

        # For-loop opener (4-line shape: range / start_label / iter_cmp / iter_next).
        opener = _match_for_opener(nodes, i)
        if opener is not None:
            range_node, range_var, start_expr, stop_expr, step_expr, iter_var, k_suffix = opener
            body_nodes, after = _fold_range(
                nodes, i + 4, end, end_label=f"end_for_{k_suffix}", skip=skip, query_iter_vars=query_iter_vars
            )
            # Rewrite ``goto start_for_K`` → ``continue;`` and
            # ``goto end_for_K`` → ``break;`` in the body. The trailing
            # implicit ``goto start_for_K`` becomes a redundant
            # ``continue;`` at end-of-body — drop it after the rewrite to
            # keep the emit clean.
            body_nodes = _drop_goto(body_nodes, f"start_for_{k_suffix}", end_target=f"end_for_{k_suffix}")
            if body_nodes and isinstance(body_nodes[-1], Continue):
                body_nodes = body_nodes[:-1]
            # Suppress the ``wp::range_t`` opaque-iterator local decl —
            # MSL has no equivalent type and the synthetic ``for`` emits
            # its own state. Keep the iter_var's decl so the variable
            # stays in scope for any post-loop reads (see ``For`` emit).
            skip.add(range_var)
            out.append(
                For(
                    raw=range_node.raw,
                    iter_var=iter_var,
                    range_var=range_var,
                    start=start_expr,
                    stop=stop_expr,
                    body=tuple(body_nodes),
                    step=step_expr,
                )
            )
            i = after
            continue

        # Python-style iterator loop over a spatial query object
        # (3-line opener: ``start_for_K:;`` / ``iter_cmp`` / ``iter_next``).
        qfold = _try_fold_query_for(nodes, i, end, skip, query_iter_vars)
        if qfold is not None:
            qnode, after = qfold
            out.append(qnode)
            i = after
            continue

        # While-loop opener (``start_while_K:;``).
        if isinstance(n, Label) and n.name.startswith("start_while_"):
            k_suffix = n.name[len("start_while_") :]
            body_nodes, after = _fold_range(
                nodes, i + 1, end, end_label=f"end_while_{k_suffix}", skip=skip, query_iter_vars=query_iter_vars
            )
            # Rewrite mid-body break/continue/cond-test into structural forms
            # so the resulting While body has no remaining ``goto`` references
            # to this loop's labels.
            body_nodes = _rewrite_while_body(body_nodes, k_suffix)
            out.append(
                While(
                    raw=n.raw,
                    label_k=k_suffix,
                    body=tuple(body_nodes),
                )
            )
            i = after
            continue

        # Stop fold if we hit the enclosing structure's close label.
        if end_label is not None and isinstance(n, Label) and n.name == end_label:
            return out, i + 1

        # If-block (no else — Warp lowers ``if/else`` to two separate ifs).
        if isinstance(n, BlockOpen):
            body_nodes, after = _fold_if_body(nodes, i + 1, end, skip, query_iter_vars=query_iter_vars)
            close_node = nodes[after]
            if not isinstance(close_node, BlockClose):
                raise MetalASTParseError(f"if-body terminated by unexpected node {type(close_node).__name__}")
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(body_nodes),
                    raw_open=n.raw,
                    raw_close=close_node.raw,
                )
            )
            i = after + 1
            continue

        out.append(n)
        i += 1

    if end_label is not None:
        raise MetalASTParseError(f"unterminated structure: expected label {end_label!r} before end of input")
    return out, end


def _fold_if_body(
    nodes: list[Node],
    start: int,
    end: int,
    skip: set[str],
    query_iter_vars: dict[str, str] | None = None,
) -> tuple[list[Node], int]:
    """Fold an if-body, stopping at the matching BlockClose.

    Recurses into nested for/while/if. Returns the folded body and the
    index of the terminating BlockClose.
    """
    out: list[Node] = []
    i = start
    while i < end:
        n = nodes[i]
        if isinstance(n, BlockClose):
            return out, i

        opener = _match_for_opener(nodes, i)
        if opener is not None:
            range_node, range_var, start_expr, stop_expr, step_expr, iter_var, k_suffix = opener
            body_nodes, after = _fold_range(
                nodes, i + 4, end, end_label=f"end_for_{k_suffix}", skip=skip, query_iter_vars=query_iter_vars
            )
            # Drop the trailing ``goto start_for_K`` (which ``_drop_goto``
            # rewrote to a redundant ``continue;``) and convert mid-body
            # ``goto end_for_K`` to ``break;``. Matches the top-level
            # ``_fold_range`` for-fold so for-loops nested inside if-
            # bodies behave the same as top-level ones.
            body_nodes = _drop_goto(body_nodes, f"start_for_{k_suffix}", end_target=f"end_for_{k_suffix}")
            if body_nodes and isinstance(body_nodes[-1], Continue):
                body_nodes = body_nodes[:-1]
            # Suppress the ``wp::range_t`` opaque-iterator local decl —
            # MSL has no equivalent type and the synthetic ``for`` emits
            # its own state. Keep the iter_var's decl so the variable
            # stays in scope for any post-loop reads (see ``For`` emit).
            skip.add(range_var)
            out.append(
                For(
                    raw=range_node.raw,
                    iter_var=iter_var,
                    range_var=range_var,
                    start=start_expr,
                    stop=stop_expr,
                    body=tuple(body_nodes),
                    step=step_expr,
                )
            )
            i = after
            continue

        qfold = _try_fold_query_for(nodes, i, end, skip, query_iter_vars)
        if qfold is not None:
            qnode, after = qfold
            out.append(qnode)
            i = after
            continue

        if isinstance(n, Label) and n.name.startswith("start_while_"):
            k_suffix = n.name[len("start_while_") :]
            body_nodes, after = _fold_range(
                nodes, i + 1, end, end_label=f"end_while_{k_suffix}", skip=skip, query_iter_vars=query_iter_vars
            )
            body_nodes = _rewrite_while_body(body_nodes, k_suffix)
            out.append(
                While(
                    raw=n.raw,
                    label_k=k_suffix,
                    body=tuple(body_nodes),
                )
            )
            i = after
            continue

        if isinstance(n, BlockOpen):
            inner, after = _fold_if_body(nodes, i + 1, end, skip, query_iter_vars=query_iter_vars)
            close_node = nodes[after]
            if not isinstance(close_node, BlockClose):
                raise MetalASTParseError(f"if-body terminated by unexpected node {type(close_node).__name__}")
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(inner),
                    raw_open=n.raw,
                    raw_close=close_node.raw,
                )
            )
            i = after + 1
            continue

        out.append(n)
        i += 1

    raise MetalASTParseError("unterminated if body: hit end of input before }")


def _drop_goto(body: tuple[Node, ...] | list[Node], target: str, end_target: str | None = None) -> list[Node]:
    """Rewrite ``Goto(start_target)`` to ``continue;`` and ``Goto(end_target)``
    to ``break;`` inside a for-loop body.

    ``target`` is the loop's start label (``start_for_K``). Warp lowers a
    Python ``continue`` statement to ``goto start_for_K`` and additionally
    emits an *implicit* trailing ``goto start_for_K`` at the end of each
    iteration. Both reach the loop head — the user-visible ``continue``
    must stay (otherwise mid-body continues silently fall through and
    invalidate kernel logic, e.g. mujoco_warp's freejoint branch in
    ``_kinematics_branch``), but the implicit trailing one is redundant.
    We therefore rewrite *every* such goto to ``continue;`` and let the
    caller strip the trailing one if it wants.

    ``end_target`` (when supplied) is the loop's end label
    (``end_for_K``); gotos to it are Warp's lowering of an early
    ``break``-style exit and we rewrite each one to ``break;``.

    Recurses into :class:`If` bodies. Inner :class:`For` and :class:`While`
    nodes are left alone — gotos belonging to them have already been
    resolved by their own fold pass.
    """
    out: list[Node] = []
    for n in body:
        if isinstance(n, Goto) and n.target == target:
            indent = _leading_indent(n.raw)
            out.append(Continue(raw=f"{indent}continue;"))
            continue
        if isinstance(n, Goto) and end_target is not None and n.target == end_target:
            indent = _leading_indent(n.raw)
            out.append(Break(raw=f"{indent}break;"))
            continue
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(_drop_goto(n.body, target, end_target)),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        out.append(n)
    return out


# ---------------------------------------------------------------------------
# Function inlining (Phase 2)
# ---------------------------------------------------------------------------
# Some kernels (notably ``_limit_pos`` and the other sensor-write kernels in
# mujoco_warp) write their output only by passing it to a ``@wp.func`` user
# helper. The output-array detector in ``generate_msl_kernel`` scans for
# direct write ops (``wp::array_store`` / ``wp::atomic_*`` / our synthetic
# scalar-store), so without inlining those kernels are rejected as having no
# outputs. Inlining splices the helper's body into the call site so the
# downstream pipeline sees the writes directly.
#
# What we do:
#   1. Walk the AST. When we find a user-function call node:
#      a. Resolve the called overload via the kernel's reference table.
#      b. Build the callee's IR (forward only).
#      c. Mangle every callee local label to ``<inline_id>__<orig>`` so it
#         can't collide with caller locals or other inlined calls.
#      d. Substitute callee parameter names with the caller's actual arg
#         expressions (a textual sub on each line).
#      e. Parse the substituted lines, structurally fold them.
#      f. Recurse: inline any nested user calls in the same way.
#      g. If the body contains any ``return``, wrap it in ``do { ... }
#         while (0)`` and rewrite each ``return`` to ``break``. MSL accepts
#         ``do/while``.
#   2. Splice the resulting node list at the call site.
#
# Output equivalence is no longer the test for this pass — there is no
# "existing pipeline" to compare against (function-call kernels are
# rejected today). Correctness is verified end-to-end by the launch tests:
# inlined kernels run on Metal and produce the same answers as on CPU.


_INLINE_ID_COUNTER = [0]


def _next_inline_id() -> int:
    _INLINE_ID_COUNTER[0] += 1
    return _INLINE_ID_COUNTER[0]


# Mutation detection for by-value parameter copies (see
# ``_find_mutated_locals``). Address-derivation lines bind a pointer local
# to a base local; mutating intrinsics write through a local or pointer.
_ADDR_CHAIN_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*&\s*\(\s*var_(\w+)\s*(?:->|\.)")
_INDEXREF_PAT = re.compile(r"^\s*var_(\w+)\s*=\s*wp::indexref\s*\(\s*var_(\w+)\s*[,)]")
_MUT_TARGET_PAT = re.compile(
    r"wp::(?:store|assign|assign_inplace|add_inplace|sub_inplace|mul_inplace|div_inplace)\s*\(\s*var_(\w+)\b"
)


def _find_mutated_locals(fn_lines: list[str]) -> set[str]:
    """Labels of locals (incl. params) a function body writes through.

    Warp's IR mutates a local either directly (``wp::assign_inplace(var_p,
    i, v)``) or through a derived pointer (``var_X = &(var_p.field);
    wp::store(var_X, v)``, possibly chained through ``->`` accesses or
    ``wp::indexref``). Walk pointer derivations back to their root local
    and collect every root that a mutating intrinsic targets. Used to
    decide which inlined-function params need a by-value copy — an aliased
    param that the callee mutates would otherwise leak the write back into
    the caller's variable (C++ Warp passes params by value).
    """
    parent: dict[str, str] = {}
    for raw in fn_lines:
        m = _ADDR_CHAIN_PAT.match(raw) or _INDEXREF_PAT.match(raw)
        if m:
            parent[m.group(1)] = m.group(2)
    mutated: set[str] = set()
    for raw in fn_lines:
        for m in _MUT_TARGET_PAT.finditer(raw):
            v = m.group(1)
            seen: set[str] = set()
            while v in parent and v not in seen:
                seen.add(v)
                v = parent[v]
            mutated.add(v)
    return mutated


def _substitute_var_refs(line: str, subs: dict[str, str]) -> str:
    """Replace every ``var_<X>``, ``ret_<i>`` or ``adj_<X>`` token in ``line``
    per ``subs``.

    Uses ``\\b`` word boundaries so we substitute whole identifiers only —
    no mid-identifier matches and no recursion into the replacement value.

    ``adj_`` tokens only appear when inlining a function's *reverse* body;
    forward bodies never contain them, so including the prefix here is a
    no-op for the forward path. Note ``adj_ret_0`` matches as one token
    (``\\w+`` is greedy and ``_r`` is not a word boundary), so a multi-value
    return's adjoints never collide with a local named ``ret_0``.
    """
    if not subs:
        return line

    def repl(m: re.Match[str]) -> str:
        full = m.group(0)
        return subs.get(full, full)

    # Match all forms in one sweep so ``ret_0 = var_x;`` translates
    # correctly. Order doesn't matter because each match is local.
    return re.sub(r"\b(?:var_|ret_|adj_)\w+\b", repl, line)


def _build_function_overload_table(adj) -> dict[str, list[Any]]:
    """Map mangled call-site names back to the specialized ``Function``
    overload(s) whose adj we can build and inline.

    Generic ``@wp.func``s (e.g. ``def safe_div(x: Any, y: Any)``) get
    one Function per (input-type) specialization, all created via
    ``shallowcopy(parent_func)`` — which means *every* specialization
    shares the parent's ``native_func`` name. The IR call site uses that
    same name, so a single ``native_func`` may correspond to multiple
    distinct overloads, each with its own typed adj. We therefore return
    a list per native_func and let the call-site disambiguate by
    matching parameter types to caller-argument types.

    Pulls candidates from two sources:
      1. ``adj.get_references()[2]`` — Warp's own table of directly-
         referenced user functions.
      2. ``adj.func.__globals__`` — every Function-typed name visible in
         the kernel's module. Some kernels (notably JIT-defined inner
         kernels like ``_primitive_narrowphase__locals__primitive_narrowphase``)
         call functions that aren't in the ``get_references`` table even
         though they're emitted in the IR; we want to inline those too.
    """
    from warp._src.context import Function  # noqa: PLC0415

    out: dict[str, list[Any]] = {}
    seen_overloads: set[int] = set()  # id() of overloads already added

    def _add(overload):
        native = getattr(overload, "native_func", None)
        if native is None:
            return
        oid = id(overload)
        if oid in seen_overloads:
            return
        seen_overloads.add(oid)
        out.setdefault(native, []).append(overload)

    # ``user_overloads`` is only set on *user-defined* Warp functions
    # (``Function.__init__`` creates it under ``if func:``). Builtins are
    # also ``Function`` instances and have no such attribute — reaching one
    # through a kernel's globals raised AttributeError before this guard
    # (warp.fem's ``example_stokes_transfer`` imports builtins by name).
    def _overloads(fn) -> tuple:
        return tuple(getattr(fn, "user_overloads", {}).values())

    # The exact functions this body called during ``build``. ``wp.static``
    # call targets are re-evaluated per call site, so two calls through the
    # same factory expression (warp_nn's ``wp.static(tile_gemm(shape))(...)``
    # twice in one kernel) resolve to two distinct ``Function`` objects whose
    # ``native_func`` names differ only by suffix; the static-expression
    # table and the module sweep below keep only the last of them.
    for fn in getattr(adj, "called_user_functions", None) or ():
        if isinstance(fn, Function) and not fn.is_builtin():
            for overload in _overloads(fn):
                _add(overload)
            _add(fn)

    refs = adj.get_references()
    fn_table = refs[2]
    for fn in fn_table:
        for overload in _overloads(fn):
            _add(overload)

    # ``wp.static(factory(...))(args)`` call targets. ``get_references``
    # cannot resolve the callee of a call whose ``func`` is itself a call,
    # and the module sweep below only sees the *last* closure registered
    # under a given key — each factory invocation (Newton's
    # ``create_solve_closest_distance(support_map).core``) makes a fresh
    # ``Function`` with its own ``native_func`` suffix, so the one the
    # kernel actually calls can be shadowed by a later one.
    static_objs = list(getattr(adj, "resolved_static_expressions", {}).values())
    static_objs += [obj for _code, obj in getattr(adj, "deferred_static_expressions", ())]
    for obj in static_objs:
        if isinstance(obj, Function) and not obj.is_builtin():
            for overload in _overloads(obj):
                _add(overload)
            _add(obj)

    # Functions passed by value to a builtin (``wp.tile_map(fn, t)``): the
    # builtin call doesn't register its callable args in ``get_references``,
    # and a closure ``fn`` from a factory called more than once is shadowed
    # in the module sweep below by the last instance (Kamino's
    # ``make_1d_tile_based_kernels(...)._isnan``). Resolve every free name
    # in the kernel body through the kernel's own closure instead.
    try:
        import ast as _py_ast  # noqa: PLC0415

        local_names = adj.assigned_name_ids()
        for node in adj.reference_nodes():
            if isinstance(node, _py_ast.Name) and node.id not in local_names:
                obj = adj.resolve_external_reference(node.id)
                if isinstance(obj, Function) and not obj.is_builtin():
                    for overload in _overloads(obj):
                        _add(overload)
                    _add(obj)
    except Exception:
        pass

    func = getattr(adj, "func", None)
    globals_dict = getattr(func, "__globals__", None) if func is not None else None
    if globals_dict is not None:
        for value in globals_dict.values():
            if not isinstance(value, Function):
                continue
            for overload in _overloads(value):
                _add(overload)

    # Sweep every registered Warp module for user functions. Functions
    # produced by ``wp.static(factory(...))(...)`` (the blocked-cholesky
    # pattern in mujoco_warp) live in their own ``module="unique"`` module
    # and aren't visible from the calling kernel's globals or its
    # ``get_references`` table — so without this sweep their ``native_func``
    # never makes it into ``fn_map`` and the inliner leaves the user_call
    # un-expanded, which silently zeros the kernel's output (the call's
    # output args show as ``var_X`` aliases that the kernel-level scan
    # doesn't recognise as writes).
    from warp._src.context import user_modules  # noqa: PLC0415

    for mod in user_modules.values():
        for fn in mod.functions.values():
            if not isinstance(fn, Function):
                continue
            for overload in _overloads(fn):
                _add(overload)
            # Top-level fn (without overloads, e.g. concrete @wp.func)
            _add(fn)

    return out


def _pick_overload(overloads: list[Any], caller_args: tuple[str, ...], var_types: dict[str, str]) -> Any:
    """Select the overload whose parameter types match ``caller_args``.

    ``caller_args`` is a tuple of textual expressions; only the bare
    ``var_<label>`` forms participate in type matching (literals and
    other expressions are ignored — they're treated as wildcards).
    Falls back to ``overloads[0]`` if no positive match is found, which
    matches the previous (pre-list) behaviour for the single-overload
    case.
    """
    if len(overloads) == 1:
        return overloads[0]

    # Resolve the ctype of each caller-arg that we can; leave the rest
    # as ``None`` (wildcard).
    arg_ctypes: list[str | None] = []
    for arg in caller_args:
        m = re.match(r"^\s*var_(\w+)\s*$", arg)
        if m and m.group(1) in var_types:
            arg_ctypes.append(var_types[m.group(1)])
        else:
            arg_ctypes.append(None)

    for ovl in overloads:
        params = ovl.adj.args
        # Only the leading args correspond to inputs; trailing entries
        # in caller_args are return-value slots (extra outputs) which
        # don't appear in ``ovl.adj.args``.
        if len(arg_ctypes) < len(params):
            continue
        match = True
        for p, ct in zip(params, arg_ctypes[: len(params)]):
            if ct is None:
                continue  # wildcard
            if p.ctype() != ct:
                match = False
                break
        if match:
            return ovl

    return overloads[0]


def _has_return(nodes: tuple[Node, ...] | list[Node]) -> bool:
    for n in nodes:
        if isinstance(n, Return):
            return True
        if isinstance(n, If) and _has_return(n.body):
            return True
        if isinstance(n, (For, While)) and _has_return(n.body):
            # Returns inside loops still need wrapping.
            return True
    return False


def _rewrite_returns_to_breaks(
    nodes: tuple[Node, ...] | list[Node],
    return_value_dst: str | None = None,
    ret_flag: str | None = None,
    in_loop: bool = False,
) -> list[Node]:
    """Replace ``return;`` with ``break;`` (used after wrapping in do-while-0).

    For single-value-returning functions, Warp's IR uses ``return <expr>;``
    to carry the value. ``return_value_dst`` (when set) is the bare
    variable name (without the ``var_`` prefix) where each such value
    should be assigned before the synthetic break — that's how
    ``var_X = foo(...)`` calls splice in.

    Returns nested inside ``For`` / ``While`` bodies can't reach the
    do-while-0 wrapper with a plain ``break`` (it would only exit the
    inner loop), so when ``ret_flag`` is set those returns additionally
    raise the flag and every enclosing loop is followed by an
    ``if (flag) break;`` guard that propagates the exit outward level by
    level. mujoco_warp's GJK/EPA helpers return from inside their
    iteration loops, so this path is load-bearing. The caller declares
    the flag (``bool <ret_flag> = false;``) only when a loop-nested
    return exists.
    """
    out: list[Node] = []
    for n in nodes:
        if isinstance(n, Return):
            indent = _leading_indent(n.raw)
            if n.value is not None and return_value_dst is not None:
                # Synthesize ``var_<dst> = <value>;`` then break out.
                stmt = f"{indent}var_{return_value_dst} = {n.value};"
                if _COPY_RHS_PAT.match(str(n.value).strip()):
                    # ``return <local>`` — parse it into a real ``Assign``
                    # rather than an opaque raw line, so the struct-field
                    # passes see the copy edge. warp.fem's geometry helpers
                    # return freshly constructed ``CellArg`` structs whose
                    # array fields are only reachable through this edge.
                    out.append(parse_line(stmt))
                else:
                    out.append(_RawLine(raw=stmt))
            if in_loop and ret_flag is not None:
                out.append(_RawLine(raw=f"{indent}{ret_flag} = true;"))
            out.append(Break(raw=f"{indent}break;"))
            continue
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(_rewrite_returns_to_breaks(n.body, return_value_dst, ret_flag, in_loop)),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, (For, While, _DoWhileZero)) and ret_flag is not None and _has_return(n.body):
            new_body = tuple(_rewrite_returns_to_breaks(n.body, return_value_dst, ret_flag, in_loop=True))
            if isinstance(n, For):
                out.append(
                    For(
                        raw=n.raw,
                        iter_var=n.iter_var,
                        range_var=n.range_var,
                        start=n.start,
                        stop=n.stop,
                        body=new_body,
                        step=n.step,
                    )
                )
            elif isinstance(n, While):
                out.append(While(raw=n.raw, label_k=n.label_k, body=new_body))
            else:
                out.append(_DoWhileZero(raw=n.raw, body=new_body))
            indent = _leading_indent(n.raw) or "    "
            # Propagate the exit outward: breaks the enclosing loop, or
            # the do-while-0 wrapper at the top level.
            out.append(_RawLine(raw=f"{indent}if ({ret_flag}) {{ break; }}"))
            continue
        out.append(n)
    return out


def _has_loop_nested_return(nodes: tuple[Node, ...] | list[Node], in_loop: bool = False) -> bool:
    """True if any ``Return`` sits inside a ``For``/``While`` body."""
    for n in nodes:
        if isinstance(n, Return) and in_loop:
            return True
        if isinstance(n, If):
            if _has_loop_nested_return(n.body, in_loop):
                return True
        elif isinstance(n, (For, While, _DoWhileZero)):
            if _has_loop_nested_return(n.body, True):
                return True
    return False


# NOTE: ``_DoWhileZero`` is defined near the other structured-body node
# types (above) so every fold pass can ``isinstance`` against it without an
# import cycle.


def assemble_adjoint_body(
    replay_lines: list[str],
    reverse_lines: list[str],
    const_ints: dict[str, int],
    what: str,
    query_iter_vars=(),
) -> tuple[list[Node], set[str]]:
    """Fold a kernel's reverse-mode body into one node list.

    The two halves — the replay (forward recompute) and the reversed adjoint
    statements — have to be folded separately because a kernel-level early
    ``return`` straddles them: Warp emits ``goto labelN`` in the replay and
    puts ``labelN:`` at the matching point of the *reverse* sweep, so the jump
    lands part-way into the backward pass. Metal has no ``goto``, so
    :func:`_lower_return_labels` re-expresses that as a program counter, and
    the replay's now-``return``-terminated region becomes a ``do { } while
    (0)`` whose ``break`` exits it in one hop.

    Returns ``(nodes, skip_decls)``. Any program-counter or return-flag
    declaration the lowering needs is prepended to ``nodes`` as a raw line, so
    callers do not have to thread it through the declaration pass.
    """
    pc_var = "var__kernel_retpc"
    replay_lines, reverse_lines, n_labels, hop_decls = _lower_return_labels(replay_lines, reverse_lines, pc_var, what)
    replay_lines, reverse_lines = lower_reverse_ranges([replay_lines, reverse_lines], const_ints, what)
    replay_nodes, replay_skip = fold(parse(replay_lines), query_iter_vars=query_iter_vars)
    reverse_nodes, reverse_skip = fold(parse(reverse_lines), query_iter_vars=query_iter_vars)

    decls: list[Node] = []
    if n_labels is not None:
        decls.append(_RawLine(raw=f"    int {pc_var} = {n_labels};"))
    decls.extend(_RawLine(raw=line) for line in hop_decls)
    if _has_return(replay_nodes):
        ret_flag = None
        if _has_loop_nested_return(replay_nodes):
            ret_flag = "var__kernel_ret_flag"
            decls.append(_RawLine(raw=f"    bool {ret_flag} = false;"))
        replay_nodes = [_DoWhileZero(raw="", body=tuple(_rewrite_returns_to_breaks(replay_nodes, None, ret_flag)))]
    return [*decls, *replay_nodes, *reverse_nodes], replay_skip | reverse_skip


def _lower_forward_reverse_ranges(lines: list[str], adj, what: str) -> list[str]:
    """Resolve ``reversed(range(...))`` in an inlined ``@wp.func`` forward body.

    The kernel's own forward body goes through :func:`lower_reverse_ranges`
    in ``generate_msl_kernel``; a callee body is spliced in later, so its
    ``wp::iter_reverse`` openers need the same lowering against the callee's
    own constants (before its locals are mangled). Bodies without one are
    returned unchanged.
    """
    if not any("iter_reverse" in ln for ln in lines):
        return lines
    const_ints = {
        str(v.label): v.constant
        for v in adj.variables
        if isinstance(v.constant, int) and not isinstance(v.constant, bool)
    }
    (lines,) = lower_reverse_ranges([lines], const_ints, what)
    return lines


def _inline_one_call(
    fn_overload,
    caller_args: tuple[str, ...],
    fn_map: dict[str, list[Any]],
    depth: int,
    max_depth: int,
    const_ints_out: dict[str, int],
    struct_locals_out: dict[str, Any],
    var_types: dict[str, str],
    return_value_dst: str | None = None,
) -> list[Node]:
    """Inline a single user-function call. Returns the spliced node list.

    ``const_ints_out`` is mutated to record every inlined int-typed
    constant local (mangled label → int value) so subsequent passes can
    treat them the same as ``adj.variables`` constants.

    ``struct_locals_out`` is mutated to record every inlined Struct-typed
    local (mangled label → Struct class) so the kernel-level field-
    pointer pass can resolve field accesses on inlined struct instances.

    ``return_value_dst`` (when non-None) is the bare variable name where
    each ``return <value>;`` in the callee body should write before the
    synthetic break — used for single-value-returning calls of the form
    ``var_X = foo(args);``.
    """
    if depth > max_depth:
        from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

        raise MetalCodegenError(
            f"function inlining exceeded max depth {max_depth} — possible recursion in {fn_overload.key!r}"
        )

    # ``@wp.func_native``: the Python body is a stub, so call the snippet as
    # an MSL helper instead of splicing an empty body.
    if getattr(fn_overload, "native_snippet", None) is not None:
        from warp._src.codegen_metal import _native_snippet_call  # noqa: PLC0415

        return _native_snippet_call(fn_overload, caller_args, return_value_dst)

    # Build the callee's IR. Pass the same default options the top-level
    # kernel build uses (see ``codegen_metal.generate_msl_kernel``) so that
    # tile-builtin value funcs (``wp.tile``, ``wp.tile_cholesky_solve``,
    # etc.) which read ``options["block_dim"]`` / ``options["output_arch"]``
    # don't crash with a KeyError when the callee is a wrapper around tile
    # primitives.
    if not getattr(fn_overload.adj, "blocks", None):
        fn_overload.adj.build(
            builder=None,
            default_builder_options={
                "enable_backward": False,
                "output_arch": None,
                "block_dim": 256,
                "metal_backend": True,
            },
        )

    # Same value-level fp32 demotion the kernel body received (no-op unless
    # ``metal_demote_fp64`` is set).
    from warp._src.codegen_metal import (
        _demote_f64_value_tokens,
        _normalize_adj_ir,
    )

    _normalize_adj_ir(fn_overload.adj)
    fn_lines = [_demote_f64_value_tokens(ln) for ln in fn_overload.adj.blocks[0].body_forward]
    fn_lines = _lower_forward_reverse_ranges(fn_lines, fn_overload.adj, repr(fn_overload.key))

    # Build the substitution map.
    inline_id = _next_inline_id()
    fn_param_labels = [a.label for a in fn_overload.adj.args]
    n_params = len(fn_param_labels)
    n_caller_args = len(caller_args)

    # A value-returning ``@wp.func`` like
    #   def f(x): return a, b
    # lowers in Warp's IR to a body that writes its return values into
    # special ``ret_0``, ``ret_1``, ... locals before a bare ``return;``.
    # The call site looks like ``f_<id>(input1, ..., ret0_dst, ret1_dst);``
    # — caller args after the regular params are output slots.
    if n_caller_args < n_params:
        from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

        raise MetalCodegenError(f"inlining {fn_overload.key!r}: expected at least {n_params} args, got {n_caller_args}")
    n_returns = n_caller_args - n_params

    subs: dict[str, str] = {}
    for pname, caller_arg in zip(fn_param_labels, caller_args[:n_params], strict=True):
        subs[f"var_{pname}"] = caller_arg
    # By-value semantics for mutated value-type params. Binding a param to
    # the caller's variable is an ALIAS: if the callee writes the param
    # (e.g. mujoco_warp's ``ccd()`` zeroing ``geom.size`` for the capsule
    # shrink), the write would leak back into the caller — C++ Warp passes
    # params by value, so the same kernel silently diverges on Metal
    # (G1 hfield: every prism after the first saw a zero-radius capsule).
    # Detect mutated params and bind them to a fresh copy instead. Array /
    # tile params keep the alias (reference semantics — matching CUDA).
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.codegen_metal import _msl_var_type  # noqa: PLC0415

    mutated_locals = _find_mutated_locals(fn_lines)
    param_copy_decls: list[Node] = []
    for i, (pname, caller_arg) in enumerate(zip(fn_param_labels, caller_args[:n_params], strict=True)):
        if pname not in mutated_locals:
            continue
        arg_var = fn_overload.adj.args[i]
        ctype = arg_var.ctype()
        copy_label = f"{inline_id}__argcopy_{pname}"
        if ctype.startswith("wp::array_t<") and any(
            re.match(rf"^\s*wp::assign\s*\(\s*var_{pname}\s*,", ln) for ln in fn_lines
        ):
            # The callee REBINDS the array param (``a, b = b, a`` in a
            # loop): bind a local handle so the rebinding stays inside the
            # callee. ``codegen_metal_locals.fold_dynamic_array_locals``
            # lowers the rebinding.
            param_copy_decls.extend(parse([f"    var_{copy_label} = {caller_arg};"]))
            subs[f"var_{pname}"] = f"var_{copy_label}"
            var_types[copy_label] = ctype
            continue
        if ctype.endswith("*") or "array_t" in ctype or "wp::tile_" in ctype:
            # Tiles (``tile_shared_t`` / ``tile_register_t`` / ``tile_stack_t``)
            # are ``tile_t&`` parameters in C++: writes reach the caller's tile.
            continue
        if isinstance(arg_var.type, Struct):
            # Struct locals are split into per-field MSL locals; register
            # the copy so declarations are emitted, and let the whole-
            # struct-copy pass expand ``var_copy = caller_arg;`` per field.
            # The copy statement must be a parsed ``Assign`` node — the
            # array-field backing pass propagates backings along
            # ``var_X = var_Y;`` copy edges and skips raw lines.
            struct_locals_out[copy_label] = arg_var.type
            param_copy_decls.extend(parse([f"    var_{copy_label} = {caller_arg};"]))
        else:
            try:
                msl_type = _msl_var_type(ctype)
            except Exception:
                continue  # unknown type: keep the alias (pre-existing behavior)
            param_copy_decls.append(_RawLine(raw=f"    {msl_type} var_{copy_label} = {caller_arg};"))
        subs[f"var_{pname}"] = f"var_{copy_label}"
        try:
            var_types[copy_label] = ctype
        except Exception:
            pass
    # Map each ret_<i> to the corresponding extra caller arg.
    for i in range(n_returns):
        subs[f"ret_{i}"] = caller_args[n_params + i]
    # Mangle locals (everything not a parameter).
    fn_param_set = set(fn_param_labels)
    for var in fn_overload.adj.variables:
        if var.label in fn_param_set:
            continue
        subs[f"var_{var.label}"] = f"var_{inline_id}__{var.label}"
    # Synthetic pointer temps from ``codegen_metal._normalize_ir_lines`` are
    # not in ``adj.variables``; mangle them too so inlined copies stay apart.
    for tmp in set(_SYNTH_TMP_PAT.findall("\n".join(fn_lines))):
        subs[f"var_{tmp}"] = f"var_{inline_id}__{tmp}"

    substituted_lines = [_substitute_var_refs(line, subs) for line in fn_lines]

    # Parse + structurally fold the substituted body. Query-iterator vars
    # are computed against the SUBSTITUTED names (mangled locals / caller-
    # bound params) so ``for x in <query>`` loops inside helpers fold too.
    fn_nodes = parse(substituted_lines)
    fn_folded, fold_skip = fold(fn_nodes, query_iter_vars=query_iterator_vars(fn_overload.adj, subs))

    # Recursively inline nested user calls.
    #
    # The callee's body may reference *other* ``@wp.func``s that the
    # kernel itself never calls directly (e.g. a passive-dynamics kernel
    # whose only @wp.func reference is a wrapper which then calls
    # ``mul_quat`` and ``quat_to_vel``). Those names won't be in the
    # kernel-level ``fn_map``, so without expansion the recursive walk
    # leaves them as undeclared identifiers in the emitted MSL. Merge in
    # the callee's own overload table — keyed by mangled native-func name
    # — before recursing.
    callee_fn_map = _build_function_overload_table(fn_overload.adj)
    if callee_fn_map:
        merged: dict[str, list[Any]] = {k: list(v) for k, v in fn_map.items()}
        for k, v in callee_fn_map.items():
            existing = merged.get(k, [])
            seen = {id(o) for o in existing}
            merged[k] = existing + [o for o in v if id(o) not in seen]
        fn_map = merged

    # Extend var_types with this overload's mangled local labels so any
    # nested user call inside the callee body can resolve its caller-arg
    # types correctly when picking among multi-overload native_funcs.
    # Mutates the shared dict so the kernel-level codegen can read the
    # full ctype map after inlining (used by translators that need
    # inlined tile-local shapes — ``tile_transpose`` / ``tile_view``).
    for var in fn_overload.adj.variables:
        if var.label in fn_param_set:
            continue
        try:
            var_types[f"{inline_id}__{var.label}"] = var.ctype()
        except Exception:
            pass
    inlined_var_types = var_types

    fn_folded = _inline_walk(
        fn_folded, fn_map, depth + 1, max_depth, const_ints_out, struct_locals_out, inlined_var_types
    )

    # Record any Struct-typed locals so the kernel-level field-pointer
    # pass can resolve field accesses on inlined struct instances.
    for var in fn_overload.adj.variables:
        if var.label in fn_param_set:
            continue
        if isinstance(var.type, Struct):
            mangled_label = f"{inline_id}__{var.label}"
            struct_locals_out[mangled_label] = var.type

    # Emit declarations for the inlined locals. They aren't in the host
    # kernel's ``adj.variables`` table, so the standard declaration loop in
    # ``generate_msl_kernel`` doesn't see them. We emit them as raw lines
    # at the splice point.
    from warp._src.codegen_metal import _msl_constant_str, _msl_local_init  # noqa: PLC0415

    # Param copies first: the callee body reads them from its first line.
    decls: list[Node] = [*param_copy_decls]
    for var in fn_overload.adj.variables:
        if var.label in fn_param_set:
            continue
        # Skip locals that the for-loop fold already absorbed (range
        # iterator and induction variables are declared inline by the
        # synthetic ``for (...) {`` line).
        if var.label in fold_skip:
            continue
        # Skip ret_<i> "locals": they get substituted away by the
        # ret-to-output mapping, so no declaration needed.
        if var.label.startswith("ret_") or var.ctype() == "wp::range_t":
            continue
        try:
            msl_type = _msl_var_type(var.ctype())
        except Exception:
            # If a type isn't recognized, skip — the unsupported-intrinsic
            # guard will surface a clear error if the variable is actually
            # referenced.
            continue
        mangled_label = f"{inline_id}__{var.label}"
        mangled = f"var_{mangled_label}"
        if var.constant is None:
            decls.append(_RawLine(raw=f"    {msl_type} {mangled}{_msl_local_init(msl_type)};"))
        else:
            decls.append(_RawLine(raw=f"    const {msl_type} {mangled} = {_msl_constant_str(var.constant, msl_type)};"))
            # Record int constants so downstream passes (notably
            # fold_views' slice-step check) can recognise inlined
            # const-zeros the same as kernel-level ones.
            if isinstance(var.constant, int) and not isinstance(var.constant, bool):
                const_ints_out[mangled_label] = var.constant

    # If the body contains any return, wrap and convert to break. Returns
    # nested inside loops additionally need a propagation flag (a plain
    # break would only exit the inner loop, not the do-while-0 wrapper).
    if _has_return(fn_folded):
        ret_flag = None
        if _has_loop_nested_return(fn_folded):
            ret_flag = f"var_{inline_id}__ret_flag"
            decls.append(_RawLine(raw=f"    bool {ret_flag} = false;"))
        body_with_breaks = _rewrite_returns_to_breaks(fn_folded, return_value_dst, ret_flag)
        return _outline_mark(fn_overload, inline_id, [*decls, _DoWhileZero(raw="", body=tuple(body_with_breaks))])

    return _outline_mark(fn_overload, inline_id, [*decls, *fn_folded])


def _outline_mark(fn_overload, inline_id: int, nodes: list[Node]) -> list[Node]:
    """Bracket an inlined body with outline-region markers (see
    :mod:`warp._src.codegen_metal_outline`); a no-op when outlining is off."""
    from warp._src.codegen_metal_outline import region_markers  # noqa: PLC0415

    markers = region_markers(fn_overload, inline_id)
    if markers is None:
        return nodes
    return [Comment(raw=markers[0]), *nodes, Comment(raw=markers[1])]


# ---------------------------------------------------------------------------
# Reverse-mode (adjoint) function inlining
# ---------------------------------------------------------------------------
# Warp lowers each ``return`` in a ``@wp.func`` to ``goto label<N>;`` in the
# replay (forward-recompute) body and a matching ``label<N>:;`` in the reverse
# body, so an early return jumps out of the recompute and lands part-way into
# the reverse sweep. **Metal supports neither** — the shader compiler rejects
# both outright ("'goto' is not supported in Metal", "labeled statements are
# not supported in Metal"), so the jump has to be re-expressed structurally.
#
# The jump-free equivalent is a small program counter. Each ``goto label<N>``
# becomes ``pc = N`` plus an exit from the recompute region; the reverse sweep
# then guards each statement so it runs only when the label it belongs to was
# reached. In the reversed stream labels appear in *decreasing* order, and
# everything ahead of the first one belongs to the fall-through path alone:
#
#     <fall-through segment>       runs iff pc >= <label count>
#     label2:;  <segment>          runs iff pc >= 2
#     label1:;  <segment>          runs iff pc >= 1
#     label0:;  <segment>          always runs
#
# which is exactly "execute everything at or after the label we jumped to".
#
# The guard is applied per statement rather than per segment, because a label
# can sit *inside* a block: ``if c: return x`` puts one in the middle of the
# reversed ``if``, and no single guarded region can start there and end past
# the closing brace. Leaving the block's own ``if (c) {`` ungated is right —
# a return inside the block is only reachable when ``c`` held, so the block
# condition already encodes it. Structural lines (block delimiters, loop
# labels and their gotos, range constructions) therefore pass through
# unguarded, which also keeps the for-loop fold's contiguous line window
# intact.

_RE_RET_LABEL = re.compile(r"^\s*label(?P<n>\d+)\s*:\s*;\s*$")
_RE_RET_GOTO = re.compile(r"^\s*goto\s+label(?P<n>\d+)\s*;\s*$")


def _is_inert_line(line: str) -> bool:
    """True for lines that carry no statement (blank, comment, ``#line``)."""
    return bool(_RE_EMPTY.match(line) or _RE_COMMENT.match(line) or _RE_PRAGMA.match(line))


def _is_structural_line(line: str) -> bool:
    """True for lines that carry control flow rather than a value computation.

    These must never be wrapped in a guard: block delimiters would nest
    unbalanced, and the loop opener's four lines have to stay contiguous for
    :func:`_match_for_opener` to recognise them.
    """
    return bool(
        _is_inert_line(line)
        or _RE_BLOCK_OPEN.match(line)
        or _RE_BLOCK_ELSE.match(line)
        or _RE_BLOCK_CLOSE.match(line)
        or _RE_LABEL.match(line)
        or _RE_GOTO.match(line)
        or _RE_FOR_ITER_CMP.match(line)
        or _RE_WHILE_COND.match(line)
        or _RANGE_LINE.match(line)
        or _ITER_REVERSE_LINE.match(line)
        or _ITER_NEXT_LINE.match(line)
    )


def _loop_depths(lines: list[str]) -> list[int]:
    """Loop-nesting depth of each line, from the ``start_``/``end_`` labels.

    Warp brackets every reverse loop body with ``start_for_N:;`` … ``end_for_N:;``
    (in execution order), so the depth is a running count over those markers.
    Both markers report the depth *inside* the loop they delimit.
    """
    depths = [0] * len(lines)
    depth = 0
    for i, line in enumerate(lines):
        m = _RE_LABEL.match(line)
        if m is None:
            depths[i] = depth
            continue
        if m.group("name").startswith("start_"):
            depth += 1
            depths[i] = depth
        else:
            depths[i] = depth
            depth -= 1
    return depths


def _lower_loop_local_return_hops(
    reverse: list[str], hop_prefix: str, what: str
) -> tuple[list[str], list[str], set[int]]:
    """Re-express a ``return`` from inside a loop as a per-iteration skip flag.

    Warp puts the replay of a loop body *inside* the reverse sweep, so a
    ``return`` from inside a loop emits its ``goto label<N>`` and its matching
    ``label<N>:;`` into the **same** reverse stream, both within the same loop
    body, and the jump always points forward:

        if (cond) { <replay tail>   goto label2; }
        <replay and adjoint of the statements after the return>
        if (cond) { label2:;        <adjoint of the return> }

    So the jump means "for the iteration that returned, skip the statements the
    forward pass never reached" — a forward hop within a single iteration. A
    boolean set at the jump and cleared at the label expresses that exactly,
    with no ``goto`` and no program counter carried across iterations.

    This is why the earlier "a single PC cannot re-enter the loop at iteration
    k, statement p" reading was wrong: the reverse sweep never re-enters the
    loop part-way. It re-runs every iteration and skips a span within one of
    them, which needs no iteration number at all.

    Returns ``(reverse, decls, handled)`` where ``handled`` is the set of label
    numbers consumed here, so the caller's program-counter pass skips them.
    """
    from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

    depths = _loop_depths(reverse)
    labels: dict[int, int] = {}
    gotos: dict[int, list[int]] = {}
    for i, line in enumerate(reverse):
        if (m := _RE_RET_LABEL.match(line)) is not None:
            labels[int(m.group("n"))] = i
        elif (m := _RE_RET_GOTO.match(line)) is not None:
            gotos.setdefault(int(m.group("n")), []).append(i)

    spans: dict[int, tuple[int, int]] = {}
    for n, lab_i in labels.items():
        if depths[lab_i] == 0:
            continue  # function-level label: the caller's PC pass owns it
        targets = gotos.get(n, ())
        # The hop is only a within-iteration skip if there is exactly one jump,
        # it precedes the label, and control never leaves the loop nest in
        # between. Anything else (a second jump, a backward jump, or a jump from
        # outside the loop) would genuinely need to re-enter the loop body,
        # which Metal cannot express — and would otherwise leave a raw ``goto``
        # behind for the shader compiler to reject with a worse message.
        if len(targets) != 1 or targets[0] >= lab_i or min(depths[targets[0] : lab_i + 1]) < depths[lab_i]:
            raise MetalCodegenError(
                f"adjoint of {what}: `return` from inside a loop is not supported on Metal in this "
                f"shape (label{n} is not a forward hop within one loop iteration). Metal has no "
                f"`goto`, and the reverse pass would need one to re-enter the loop body."
            )
        spans[n] = (targets[0], lab_i)

    if not spans:
        return reverse, [], set()

    hop_vars = {n: f"{hop_prefix}{n}" for n in sorted(spans)}
    goto_at = {g: n for n, (g, _) in spans.items()}
    label_at = {lb: n for n, (_, lb) in spans.items()}

    out: list[str] = []
    run: list[str] = []
    run_cond: str | None = None

    def _flush() -> None:
        nonlocal run, run_cond
        if run_cond is not None:
            out.append(f"    if ({run_cond}) {{")
            out.extend(f"    {line}" for line in run)
            out.append("    }")
        else:
            out.extend(run)
        run = []
        run_cond = None

    for i, line in enumerate(reverse):
        indent = _leading_indent(line)
        if i in goto_at:
            _flush()
            out.append(f"{indent}{hop_vars[goto_at[i]]} = true;")
            continue
        if i in label_at:
            # Clearing at the label keeps the flag scoped to this iteration.
            _flush()
            out.append(f"{indent}{hop_vars[label_at[i]]} = false;")
            continue
        active = sorted(hop_vars[n] for n, (g, lb) in spans.items() if g < i < lb)
        # Structural lines pass through unguarded so block delimiters stay
        # balanced and the for-loop fold's contiguous line window survives.
        cond = " && ".join(f"!{v}" for v in active) if active and not _is_structural_line(line) else None
        if cond != run_cond:
            _flush()
            run_cond = cond
        run.append(line)
    _flush()

    return out, [f"    bool {v} = false;" for v in hop_vars.values()], set(spans)


def _lower_return_labels(
    replay: list[str], reverse: list[str], pc_var: str, what: str
) -> tuple[list[str], list[str], int | None, list[str]]:
    """Replace Warp's return ``goto``/label pairs with structured control flow.

    Returns ``(replay, reverse, n_labels, decls)``. ``n_labels`` is ``None``
    when the pattern needed no program counter — either the function never
    returns early, or it has the one shape that needs no bookkeeping at all: a
    single ``return`` as the last statement, whose jump and label are adjacent
    across the replay/reverse seam and so cancel out. ``decls`` holds any
    declarations the lowering introduced.
    """
    from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

    labels = [int(m.group("n")) for line in reverse if (m := _RE_RET_LABEL.match(line))]
    if not labels:
        return replay, reverse, None, []

    # Returns from inside a loop are self-contained within the reverse stream;
    # lower them first so the program-counter pass below sees only the
    # function-level labels that genuinely straddle the replay/reverse seam.
    reverse, hop_decls, handled = _lower_loop_local_return_hops(reverse, f"{pc_var}_hop", what)
    if handled:
        labels = [int(m.group("n")) for line in reverse if (m := _RE_RET_LABEL.match(line))]
        if not labels:
            return replay, reverse, None, hop_decls

    gotos = [i for i, line in enumerate(replay) if _RE_RET_GOTO.match(line)]
    live_replay = [i for i, line in enumerate(replay) if not _is_inert_line(line)]
    live_reverse = [i for i, line in enumerate(reverse) if not _is_inert_line(line)]
    if (
        len(labels) == 1
        and len(gotos) == 1
        and live_replay
        and gotos[0] == live_replay[-1]
        and live_reverse
        and _RE_RET_LABEL.match(reverse[live_reverse[0]])
    ):
        # Single trailing return: the jump is a no-op forward hop to the very
        # next statement. Drop both and the two bodies simply concatenate.
        return (
            [line for i, line in enumerate(replay) if i != gotos[0]],
            [line for i, line in enumerate(reverse) if i != live_reverse[0]],
            None,
            hop_decls,
        )

    # Any label still inside a loop here is one the hop lowering declined to
    # take (it raises on those), so this only fires if that classification and
    # this one ever disagree.
    depths = _loop_depths(reverse)
    for i, line in enumerate(reverse):
        if _RE_RET_LABEL.match(line) and depths[i] != 0:
            raise MetalCodegenError(
                f"adjoint of {what}: `return` from inside a loop is not supported on Metal. "
                f"Metal has no `goto`, and the reverse pass needs one to re-enter the loop body "
                f"at the point the function returned from."
            )

    n_labels = max(labels) + 1

    replay_out: list[str] = []
    for line in replay:
        m = _RE_RET_GOTO.match(line)
        if m is None:
            replay_out.append(line)
            continue
        indent = _leading_indent(line)
        replay_out.append(f"{indent}{pc_var} = {m.group('n')};")
        # ``return;`` is the marker ``_rewrite_returns_to_breaks`` turns into
        # a ``break`` out of the do-while-0 that wraps the recompute region.
        replay_out.append(f"{indent}return;")

    reverse_out: list[str] = []
    guard = n_labels
    open_guard = False

    def _close():
        nonlocal open_guard
        if open_guard:
            reverse_out.append("    }")
            open_guard = False

    for line in reverse:
        m = _RE_RET_LABEL.match(line)
        if m is not None:
            _close()
            guard = int(m.group("n"))
            continue
        if guard == 0 or _is_structural_line(line):
            _close()
            reverse_out.append(line)
            continue
        if not open_guard:
            reverse_out.append(f"    if ({pc_var} >= {guard}) {{")
            open_guard = True
        reverse_out.append(f"    {line}")
    _close()

    return replay_out, reverse_out, n_labels, hop_decls


def _ensure_func_backward_built(fn_overload) -> None:
    """Build ``fn_overload.adj`` with reverse-mode bodies if it lacks them.

    A ``@wp.func`` reached through the forward inliner is built with
    ``enable_backward=False``, so ``body_reverse`` is empty even though
    ``blocks`` exists. Rebuilding is safe: ``Adjoint.build`` resets its own
    state, and the forward splice already consumed the lines it needed.
    """
    blocks = getattr(fn_overload.adj, "blocks", None)
    if blocks and getattr(blocks[0], "body_reverse", None):
        return
    fn_overload.adj.build(
        builder=None,
        default_builder_options={
            "enable_backward": True,
            "output_arch": None,
            "block_dim": 256,
            "metal_backend": True,
        },
    )


# Placeholder line emitted at each inlined ADJOINT call site, expanded by
# ``codegen_metal._expand_struct_dual_resets`` into one zero assignment per
# scalar leaf of every struct dual belonging to that inlined body. Written as
# a comment so that a build which somehow skips the expansion still compiles
# (with the old, wrong accumulate-across-iterations behaviour) rather than
# emitting a bare identifier.
_STRUCT_DUAL_RESET_MARKER = "// @@WP_METAL_RESET_STRUCT_DUALS"


def _inline_one_adj_call(
    fn_overload,
    caller_args: tuple[str, ...],
    fn_map: dict[str, list[Any]],
    depth: int,
    max_depth: int,
    const_ints_out: dict[str, int],
    struct_locals_out: dict[str, Any],
    var_types: dict[str, str],
) -> list[Node]:
    """Inline a single ``adj_<func>(...)`` call. Returns the spliced nodes.

    The callee's own reverse-mode body is spliced in as *replay followed by
    reversed reverse*, the same shape ``generate_msl_kernel`` uses for the
    kernel itself. The replay is needed: it recomputes the callee's locals,
    which the reverse statements read and which no longer exist by the time
    the kernel's reverse sweep reaches this call.
    """
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.codegen_metal import (  # noqa: PLC0415
        MetalCodegenError,
        _msl_constant_str,
        _msl_local_init,
        _msl_var_type,
        _msl_zero_init,
        _rewrite_adj_aggregate_init,
    )

    if depth > max_depth:
        raise MetalCodegenError(
            f"function inlining exceeded max depth {max_depth} — possible recursion in {fn_overload.key!r}"
        )

    if getattr(fn_overload, "custom_grad_func", None) is not None:
        return _inline_custom_grad_call(
            fn_overload, caller_args, fn_map, depth, max_depth, const_ints_out, struct_locals_out, var_types
        )
    _ensure_func_backward_built(fn_overload)
    if getattr(fn_overload, "native_snippet", None) is not None:
        # Without an ``adj_snippet`` the native adjoint is empty, so the call
        # contributes no gradient (as on CPU/CUDA).
        if not getattr(fn_overload, "adj_native_snippet", None):
            return []
        from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

        raise MetalCodegenError(
            f"@wp.func_native {fn_overload.key!r}: the adjoint of a native snippet is not supported on Metal"
        )
    adj = fn_overload.adj
    block = adj.blocks[0]

    param_labels = [a.label for a in adj.args]
    n_params = len(param_labels)
    n_rets = len(adj.return_var or ())
    n_args = len(caller_args)

    # Call ABI (see ``Adjoint.add_call`` in codegen.py): user functions take
    # ``adj_f(primal inputs..., [primal outputs...,] adjoint inputs...,
    # adjoint outputs...)``. Primal outputs are passed only when the function
    # returns more than one value — a lone return value comes back by C++
    # return, so it has no output slot on either the forward or adjoint call.
    fwd_args = caller_args[:n_params]
    if n_rets == 1 and n_args == 2 * n_params + 1:
        fwd_rets: tuple[str, ...] = ()
        adj_args = caller_args[n_params : 2 * n_params]
        adj_rets = caller_args[2 * n_params :]
    elif n_args == 2 * (n_params + n_rets):
        fwd_rets = caller_args[n_params : n_params + n_rets]
        adj_args = caller_args[n_params + n_rets : 2 * n_params + n_rets]
        adj_rets = caller_args[2 * n_params + n_rets :]
    else:
        raise MetalCodegenError(
            f"adjoint of {fn_overload.key!r}: unexpected call arity ({n_args} arguments for "
            f"{n_params} parameters and {n_rets} return values)"
        )

    inline_id = _next_inline_id()
    param_set = set(param_labels)

    # Zero-init rewrites run against the callee's own labels, before
    # substitution — including the parameters', which alias the caller's
    # adjoint slots exactly as the C++ reference parameters do.
    zero_by_label: dict[str, str | None] = {}
    for var in adj.variables:
        try:
            zero_by_label[str(var.label)] = _msl_zero_init(_msl_var_type(var.ctype(value_type=True)))
        except Exception:
            zero_by_label[str(var.label)] = None

    def _rewrite(lines):
        out = (_rewrite_adj_aggregate_init(line, zero_by_label) for line in lines)
        return [line for line in out if line is not None]

    from warp._src.codegen_metal import _normalize_adj_ir  # noqa: PLC0415

    _normalize_adj_ir(adj)
    replay_lines = _rewrite(block.body_replay)
    reverse_lines = _rewrite(reversed(block.body_reverse))

    pc_var = f"var_{inline_id}__retpc"
    what = repr(fn_overload.key)
    replay_lines, reverse_lines, n_labels, hop_decls = _lower_return_labels(replay_lines, reverse_lines, pc_var, what)

    # ``iter_reverse`` openers reference range constructions that live in the
    # replay, so both halves have to be resolved against one table.
    callee_const_ints = {
        str(v.label): v.constant
        for v in adj.variables
        if isinstance(v.constant, int) and not isinstance(v.constant, bool)
    }
    replay_lines, reverse_lines = lower_reverse_ranges([replay_lines, reverse_lines], callee_const_ints, what)

    subs: dict[str, str] = {}
    for pname, fwd, grad in zip(param_labels, fwd_args, adj_args, strict=True):
        subs[f"var_{pname}"] = fwd
        subs[f"adj_{pname}"] = grad
    if n_rets == 1 and not fwd_rets:
        subs["adj_ret"] = adj_rets[0]
    else:
        for i in range(n_rets):
            subs[f"ret_{i}"] = fwd_rets[i]
            subs[f"adj_ret_{i}"] = adj_rets[i]
    for var in adj.variables:
        if var.label in param_set:
            continue
        subs[f"var_{var.label}"] = f"var_{inline_id}__{var.label}"
        subs[f"adj_{var.label}"] = f"adj_{inline_id}__{var.label}"
    for tmp in set(_SYNTH_TMP_PAT.findall("\n".join([*replay_lines, *reverse_lines]))):
        subs[f"var_{tmp}"] = f"var_{inline_id}__{tmp}"

    replay_lines = [_substitute_var_refs(line, subs) for line in replay_lines]
    reverse_lines = [_substitute_var_refs(line, subs) for line in reverse_lines]

    query_iters = query_iterator_vars(adj, subs)
    replay_nodes, replay_skip = fold(parse(replay_lines), query_iter_vars=query_iters)
    reverse_nodes, reverse_skip = fold(parse(reverse_lines), query_iter_vars=query_iters)

    # Merge the callee's own overload table so helpers it calls (which the
    # kernel may never reference directly) resolve during the recursive walk.
    callee_fn_map = _build_function_overload_table(adj)
    if callee_fn_map:
        merged: dict[str, list[Any]] = {k: list(v) for k, v in fn_map.items()}
        for k, v in callee_fn_map.items():
            existing = merged.get(k, [])
            seen = {id(o) for o in existing}
            merged[k] = existing + [o for o in v if id(o) not in seen]
        fn_map = merged

    for var in adj.variables:
        if var.label in param_set:
            continue
        try:
            var_types[f"{inline_id}__{var.label}"] = var.ctype()
        except Exception:
            pass
        if isinstance(var.type, Struct):
            struct_locals_out[f"{inline_id}__{var.label}"] = var.type

    replay_nodes = _inline_walk(
        replay_nodes, fn_map, depth + 1, max_depth, const_ints_out, struct_locals_out, var_types
    )
    reverse_nodes = _inline_walk(
        reverse_nodes, fn_map, depth + 1, max_depth, const_ints_out, struct_locals_out, var_types
    )

    # Declarations for the inlined locals: one primal and one dual per
    # variable. The duals must be zeroed — they accumulate.
    decls: list[Node] = []
    if n_labels is not None:
        decls.append(_RawLine(raw=f"    int {pc_var} = {n_labels};"))
    decls.extend(_RawLine(raw=line) for line in hop_decls)
    # A struct-typed local has no single MSL dual: ``codegen_metal`` splits it
    # into one local per scalar leaf and declares those in the kernel
    # PROLOGUE, once. That is fine when the inlined body runs once, but this
    # call site may sit inside a reverse loop — and then the leaves accumulate
    # across iterations instead of starting from zero each time the callee's
    # reverse body runs. Chained struct duals compound, so the error grows
    # super-linearly in the trip count: warp.fem's ``fem.lookup`` builds a
    # Sample from a Sample, and darcy's velocity gradient came out 1x/3x/14x/
    # 99x too large at nodes touched by 1/2/4/8 elements (the loop's trip
    # count is the node's incident-element count).
    #
    # Emit a marker rather than the resets themselves: only ``codegen_metal``
    # knows the full set of per-leaf dual roots for this body (it builds them
    # from several sources, not just ``adj.variables``), and it expands every
    # root prefixed with this inline id. See ``_expand_struct_dual_resets``.
    decls.append(_RawLine(raw=f"    {_STRUCT_DUAL_RESET_MARKER} {inline_id}"))
    fold_skip = replay_skip | reverse_skip
    for var in adj.variables:
        if var.label in param_set or var.label.startswith("ret_"):
            continue
        ctype = var.ctype()
        if ctype == "wp::range_t":
            continue
        if isinstance(var.type, Struct):
            # Struct-typed locals get no dual declaration here: the kernel
            # prologue declares one local per scalar leaf, and the marker
            # emitted above re-zeroes them per entry to this body.
            continue
        try:
            msl_type = _msl_var_type(ctype)
            dual_type = _msl_var_type(var.ctype(value_type=True))
        except Exception:
            continue
        mangled = f"var_{inline_id}__{var.label}"
        if var.label not in fold_skip:
            if var.constant is None:
                decls.append(_RawLine(raw=f"    {msl_type} {mangled}{_msl_local_init(msl_type)};"))
            else:
                decls.append(
                    _RawLine(raw=f"    const {msl_type} {mangled} = {_msl_constant_str(var.constant, msl_type)};")
                )
                if isinstance(var.constant, int) and not isinstance(var.constant, bool):
                    const_ints_out[f"{inline_id}__{var.label}"] = var.constant
        decls.append(_RawLine(raw=f"    {dual_type} adj_{inline_id}__{var.label} = {_msl_zero_init(dual_type)};"))

    if _has_return(replay_nodes):
        ret_flag = None
        if _has_loop_nested_return(replay_nodes):
            ret_flag = f"var_{inline_id}__ret_flag"
            decls.append(_RawLine(raw=f"    bool {ret_flag} = false;"))
        replay_nodes = [_DoWhileZero(raw="", body=tuple(_rewrite_returns_to_breaks(replay_nodes, None, ret_flag)))]

    return [*decls, *replay_nodes, *reverse_nodes]


def _inline_custom_grad_call(
    fn_overload,
    caller_args: tuple[str, ...],
    fn_map: dict[str, list[Any]],
    depth: int,
    max_depth: int,
    const_ints_out: dict[str, int],
    struct_locals_out: dict[str, Any],
    var_types: dict[str, str],
) -> list[Node]:
    """Inline ``adj_<func>(...)`` for a ``@wp.func`` with a ``@wp.func_grad``.

    Native codegen emits the adjoint of such a function as the gradient
    function's *forward* body (``custom_reverse_mode``): its parameters are
    the primal inputs followed by the adjoints of the return values, and
    ``wp.adjoint[x]`` names the caller's adjoint slot of input ``x``. Splice
    that body with the same call ABI as :func:`_inline_one_adj_call` (the
    automatic adjoint of the primal body used to be inlined instead).
    """
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.codegen_metal import (  # noqa: PLC0415
        MetalCodegenError,
        _msl_constant_str,
        _msl_local_init,
        _msl_var_type,
    )

    grad_fn = fn_overload.custom_grad_func
    if getattr(grad_fn, "native_snippet", None) is not None or getattr(fn_overload, "native_snippet", None):
        raise MetalCodegenError(f"custom gradient of native function {fn_overload.key!r} is not supported on Metal")
    fwd_adj = fn_overload.adj
    n_params = len(fwd_adj.args)
    n_rets = len(fwd_adj.return_var or ())
    n_args = len(caller_args)
    fwd_args = caller_args[:n_params]
    if n_args == 2 * n_params + n_rets:
        # Single return, or a custom adjoint (which takes no primal outputs).
        adj_args = caller_args[n_params : 2 * n_params]
        adj_rets = caller_args[2 * n_params :]
    elif n_args == 2 * (n_params + n_rets):
        adj_args = caller_args[n_params + n_rets : 2 * n_params + n_rets]
        adj_rets = caller_args[2 * n_params + n_rets :]
    else:
        raise MetalCodegenError(
            f"custom adjoint of {fn_overload.key!r}: unexpected call arity ({n_args} arguments for "
            f"{n_params} parameters and {n_rets} return values)"
        )

    from warp.config import DeterministicMode  # noqa: PLC0415

    gadj = grad_fn.adj
    # Built with the Metal kernel options (plain atomics, CPU-style dispatch),
    # every time: another backend's build may have left its own IR behind.
    gadj.skip_build = False
    gadj.build(
        builder=None,
        default_builder_options={
            "enable_backward": False,
            "output_arch": None,
            "block_dim": 1,
            "metal_backend": True,
            "deterministic": DeterministicMode.NOT_GUARANTEED,
            "deterministic_max_records": 0,
        },
    )
    gparams = [a.label for a in gadj.args]
    if len(gparams) != n_params + len(adj_rets):
        raise MetalCodegenError(
            f"custom adjoint of {fn_overload.key!r}: {len(gparams)} gradient-function parameters for "
            f"{n_params} inputs and {len(adj_rets)} return adjoints"
        )
    inline_id = _next_inline_id()
    subs: dict[str, str] = {}
    from warp._src.types import is_array as _is_array  # noqa: PLC0415

    for i, pname in enumerate(gparams):
        if i < n_params:
            subs[f"var_{pname}"] = fwd_args[i]
            adj_arg = adj_args[i]
            # ``wp.adjoint[arr]`` is the gradient buffer the reverse kernel
            # binds as ``adj_<arg>``. Spell it ``var_adj_<arg>`` so the array
            # passes (address/load/store/atomic folding, len, shape) treat it
            # like any other array argument; the final rename strips ``var_``.
            if _is_array(gadj.args[i].type) and re.fullmatch(r"adj_\w+", adj_arg):
                adj_arg = f"var_{adj_arg}"
            subs[f"adj_{pname}"] = adj_arg
        else:
            subs[f"var_{pname}"] = adj_rets[i - n_params]
    param_set = set(gparams)
    body = _lower_forward_reverse_ranges(list(gadj.blocks[0].body_forward), gadj, repr(fn_overload.key))
    for var in gadj.variables:
        if var.label in param_set:
            continue
        subs[f"var_{var.label}"] = f"var_{inline_id}__{var.label}"
    for tmp in set(_SYNTH_TMP_PAT.findall("\n".join(body))):
        subs[f"var_{tmp}"] = f"var_{inline_id}__{tmp}"
    # Loop gotos (start_/end_ labels) are folded into structured loops by
    # ``parse``; any other goto is unexpected in a forward body.
    if any(
        re.search(r"\bgoto\b", ln) and not re.search(r"\bgoto (?:start|end)_\w+;", ln)
        for ln in body
        if not ln.lstrip().startswith("//")
    ):
        raise MetalCodegenError(
            f"custom adjoint of {fn_overload.key!r}: unexpected goto in a @wp.func_grad body on Metal"
        )
    body = [_substitute_var_refs(line, subs) for line in body]
    query_iters = query_iterator_vars(gadj, subs)
    nodes, skip = fold(parse(body), query_iter_vars=query_iters)

    callee_fn_map = _build_function_overload_table(gadj)
    if callee_fn_map:
        merged: dict[str, list[Any]] = {k: list(v) for k, v in fn_map.items()}
        for k, v in callee_fn_map.items():
            existing = merged.get(k, [])
            seen = {id(o) for o in existing}
            merged[k] = existing + [o for o in v if id(o) not in seen]
        fn_map = merged
    decls: list[Node] = []
    for var in gadj.variables:
        if var.label in param_set:
            continue
        try:
            var_types[f"{inline_id}__{var.label}"] = var.ctype()
        except Exception:
            pass
        if isinstance(var.type, Struct):
            struct_locals_out[f"{inline_id}__{var.label}"] = var.type
            continue
        ctype = var.ctype()
        if ctype == "wp::range_t" or var.label in skip:
            continue
        try:
            msl_type = _msl_var_type(ctype)
        except Exception:
            continue
        mangled = f"var_{inline_id}__{var.label}"
        if var.constant is None:
            decls.append(_RawLine(raw=f"    {msl_type} {mangled}{_msl_local_init(msl_type)};"))
        else:
            decls.append(_RawLine(raw=f"    const {msl_type} {mangled} = {_msl_constant_str(var.constant, msl_type)};"))
            if isinstance(var.constant, int) and not isinstance(var.constant, bool):
                const_ints_out[f"{inline_id}__{var.label}"] = var.constant
    nodes = _inline_walk(nodes, fn_map, depth + 1, max_depth, const_ints_out, struct_locals_out, var_types)
    # A gradient function returns nothing; an early ``return;`` ends the
    # adjoint (native: returns from adj_<func>). Same do-while-0 rewrite as
    # the forward inliner, with a flag for returns nested in loops.
    if _has_return(nodes):
        ret_flag = None
        if _has_loop_nested_return(nodes):
            ret_flag = f"var_{inline_id}__ret_flag"
            decls.append(_RawLine(raw=f"    bool {ret_flag} = false;"))
        nodes = [_DoWhileZero(raw="", body=tuple(_rewrite_returns_to_breaks(nodes, None, ret_flag)))]
    return [*decls, *nodes]


def _inline_walk(
    nodes: tuple[Node, ...] | list[Node],
    fn_map: dict[str, list[Any]],
    depth: int,
    max_depth: int,
    const_ints_out: dict[str, int],
    struct_locals_out: dict[str, Any],
    var_types: dict[str, str],
) -> list[Node]:
    out: list[Node] = []
    for n in nodes:
        # Adjoint of a user function: ``adj_<native_func>(...)``. Emitted into
        # the reverse body for every ``@wp.func`` the kernel calls.
        if isinstance(n, VoidCall) and n.op == "user_call":
            name = dict(n.extra).get("name") or ""
            if name.startswith("adj_") and name[len("adj_") :] in fn_map:
                ovl = _pick_overload(fn_map[name[len("adj_") :]], n.args, var_types)
                out.extend(
                    _inline_one_adj_call(
                        ovl,
                        n.args,
                        fn_map,
                        depth,
                        max_depth,
                        const_ints_out,
                        struct_locals_out,
                        var_types,
                    )
                )
                continue

        # Void user-function call.
        if isinstance(n, VoidCall) and n.op == "user_call":
            name = dict(n.extra).get("name")
            if name in fn_map:
                ovl = _pick_overload(fn_map[name], n.args, var_types)
                spliced = _inline_one_call(
                    ovl,
                    n.args,
                    fn_map,
                    depth,
                    max_depth,
                    const_ints_out,
                    struct_locals_out,
                    var_types,
                )
                out.extend(spliced)
                continue

        # Single-value-returning user call: ``var_X = foo(args)``. The
        # callee's body uses ``return <value>;`` form; the rewriter
        # converts each one into ``var_X = value; break;`` before
        # wrapping the body in ``do { ... } while (0);``.
        if isinstance(n, Assign) and isinstance(n.expr, UserCall) and n.expr.name in fn_map:
            name = n.expr.name
            ovl = _pick_overload(fn_map[name], n.expr.args, var_types)
            spliced = _inline_one_call(
                ovl,
                n.expr.args,
                fn_map,
                depth,
                max_depth,
                const_ints_out,
                struct_locals_out,
                var_types,
                return_value_dst=n.lhs,
            )
            out.extend(spliced)
            continue

        # Recurse into structured bodies.
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(
                        _inline_walk(n.body, fn_map, depth, max_depth, const_ints_out, struct_locals_out, var_types)
                    ),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, For):
            out.append(
                For(
                    raw=n.raw,
                    iter_var=n.iter_var,
                    range_var=n.range_var,
                    start=n.start,
                    stop=n.stop,
                    body=tuple(
                        _inline_walk(n.body, fn_map, depth, max_depth, const_ints_out, struct_locals_out, var_types)
                    ),
                    step=n.step,
                )
            )
            continue
        if isinstance(n, While):
            out.append(
                While(
                    raw=n.raw,
                    label_k=n.label_k,
                    body=tuple(
                        _inline_walk(n.body, fn_map, depth, max_depth, const_ints_out, struct_locals_out, var_types)
                    ),
                )
            )
            continue
        if isinstance(n, _DoWhileZero):
            out.append(
                _DoWhileZero(
                    raw=n.raw,
                    body=tuple(
                        _inline_walk(n.body, fn_map, depth, max_depth, const_ints_out, struct_locals_out, var_types)
                    ),
                )
            )
            continue
        out.append(n)
    return out


def inline_user_calls(
    nodes: list[Node], kernel_adj, max_depth: int = 24, extra_var_types: dict[str, str] | None = None
) -> tuple[list[Node], dict[str, int], dict[str, Any], dict[str, str]]:
    """Splice every user-``@wp.func`` call into the AST tree.

    Returns ``(inlined_nodes, inlined_const_ints, inlined_struct_locals,
    inlined_var_ctypes)``:

    - ``inlined_const_ints``: mangled label → int value for each
      inlined const-int local. Lets ``fold_views`` recognise slice-step
      constants from inside inlined bodies.

    - ``inlined_struct_locals``: mangled label → ``Struct`` class for
      each inlined struct local. Lets the kernel-level struct-field-
      pointer pass resolve field accesses on structs constructed inside
      inlined helper bodies (e.g. the ``Geom`` struct built by
      ``geom_collision_pair`` for primitive narrowphase).

    - ``inlined_var_ctypes``: mangled label → ctype string. Surfaces
      every inlined local's type to the kernel-level codegen so passes
      that need shape info on inlined tile vars (e.g. the
      ``tile_transpose`` / ``tile_view`` translators) can look it up.
      Includes the kernel's own ``var.ctype()`` entries by virtue of
      seeding ``var_types`` with them.

    ``kernel_adj`` is the top-level kernel's ``Adjoint`` object — used
    for the references table that resolves call-site mangled names
    back to Function overloads.

    ``extra_var_types`` types call-site arguments that are NOT in
    ``kernel_adj`` — currently the temporaries the ``tile_map`` expansion
    synthesises (see ``codegen_metal._expand_user_tile_map``). Without them
    a mapped generic ``@wp.func`` would resolve by wildcard and could take
    ``overloads[0]``, which is the silent-wrong-types failure the seeding
    comment below describes.
    """
    fn_map = _build_function_overload_table(kernel_adj)
    if not fn_map:
        return list(nodes), {}, {}, {}
    inlined_const_ints: dict[str, int] = {}
    inlined_struct_locals: dict[str, Any] = {}
    # Seed var_types with the kernel's own arguments *and* locals so
    # generic-overload selection at each call site can match parameter
    # types against caller-argument types.
    #
    # The arguments matter as much as the locals: warp.fem passes its
    # geometry ``CellArg`` struct straight through as a kernel parameter,
    # so ``Quadmesh__cell_deformation_gradient(var_domain_arg, var_13)``
    # is discriminated entirely by that argument. With only locals seeded
    # it read as a wildcard, and a process holding both a Quadmesh2D and
    # a Quadmesh3D (the two share one generic ``@wp.func``, hence two
    # concrete specializations under one ``native_func``) fell back to
    # ``overloads[0]`` — splicing the 2D body's vec2/mat22 local
    # declarations under 3D vec3 array reads. That is an MSL compile
    # error at best ("assigning to 'float2' from incompatible type
    # 'float3'") and silently wrong types where it does compile.
    var_types: dict[str, str] = {}
    for var in list(getattr(kernel_adj, "args", ())) + list(kernel_adj.variables):
        try:
            var_types[var.label] = var.ctype()
        except Exception:
            pass
    if extra_var_types:
        var_types.update(extra_var_types)
    out = _inline_walk(
        nodes,
        fn_map,
        depth=0,
        max_depth=max_depth,
        const_ints_out=inlined_const_ints,
        struct_locals_out=inlined_struct_locals,
        var_types=var_types,
    )
    return out, inlined_const_ints, inlined_struct_locals, var_types


_TUPLE_CTYPE_PREFIX = "wp::tuple_t<"
_TUPLE_CTOR_PAT = re.compile(r"^(?P<indent>\s*)var_(?P<lhs>\w+)\s*=\s*wp::tuple\s*\((?P<args>.*)\)\s*;\s*$")
_TUPLE_COPY_PAT = re.compile(
    r"^(?P<indent>\s*)var_(?P<lhs>\w+)\s*=\s*(?:wp::copy\s*\(\s*)?var_(?P<rhs>\w+)\s*\)?\s*;\s*$"
)
_TUPLE_EXTRACT_PAT = re.compile(r"\bwp::extract\s*<\s*(\d+)\s*>\s*\(\s*var_(\w+)\s*\)")


def _tuple_elem_ctypes(ctype: str) -> list[str] | None:
    """``wp::tuple_t<wp::int32, wp::vec_t<3,wp::float32>>`` -> element ctypes."""
    ct = ctype.strip()
    if not ct.startswith(_TUPLE_CTYPE_PREFIX) or not ct.endswith(">"):
        return None
    inner = ct[len(_TUPLE_CTYPE_PREFIX) : -1]
    elems: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(inner):
        if ch in "<(":
            depth += 1
        elif ch in ">)":
            depth -= 1
        elif ch == "," and depth == 0:
            elems.append(inner[start:i].strip())
            start = i + 1
    elems.append(inner[start:].strip())
    return [e for e in elems if e]


def _iter_leaves(nodes):
    for n in nodes:
        if isinstance(n, (If, For, While, _DoWhileZero)):
            yield from _iter_leaves(n.body)
        else:
            yield n


def fold_tuple_locals(
    nodes: list[Node], adj, extra_var_ctypes: dict[str, str] | None = None
) -> tuple[list[Node], set[str]]:
    """Scalarize ``wp::tuple_t`` locals into one MSL local per element.

    Tuple values reach the IR when a ``@wp.func`` takes a tuple argument
    (``f((i, 2))``) — after inlining, the callee reads the elements with
    ``wp::extract<k>(var_T)``. MSL has no tuple type, so a tuple whose
    every use is a construction (``var_T = wp::tuple(a, b)``), an element
    read (``wp::extract<k>(var_T)``), or a whole-tuple copy between tuple
    locals is rewritten to per-element locals ``var_T__tk``. Tuples with
    any other use (tile shape/offset tuples) are left for
    :func:`fold_drop_unsupported_locals` to elide as before.

    Returns ``(nodes, scalarized_labels)``; the scalarized labels' tuple
    declarations must be skipped. ``extra_var_ctypes`` gains the element
    locals' ctypes.
    """
    tuple_types: dict[str, list[str]] = {}
    for var in adj.variables:
        elems = _tuple_elem_ctypes(var.ctype())
        if elems is not None:
            tuple_types[var.label] = elems
    for label, ct in (extra_var_ctypes or {}).items():
        elems = _tuple_elem_ctypes(ct)
        if elems is not None:
            tuple_types[label] = elems
    if not tuple_types:
        return nodes, set()

    # Classify every reference; a tuple with any unrecognised use is not
    # scalarized (nor is any tuple it is copied to/from).
    ok = set(tuple_types)
    copy_edges: list[tuple[str, str]] = []
    ref_pat = re.compile(r"\bvar_(\w+)\b")
    for leaf in _iter_leaves(nodes):
        raw = getattr(leaf, "raw", "") or ""
        if "var_" not in raw:
            continue
        m = _TUPLE_CTOR_PAT.match(raw)
        if m and m.group("lhs") in tuple_types:
            rest = m.group("args")
            for r in ref_pat.findall(rest):
                ok.discard(r)
            continue
        m = _TUPLE_COPY_PAT.match(raw)
        if m and m.group("lhs") in tuple_types and m.group("rhs") in tuple_types:
            copy_edges.append((m.group("lhs"), m.group("rhs")))
            continue
        stripped = _TUPLE_EXTRACT_PAT.sub("", raw)
        for r in ref_pat.findall(stripped):
            ok.discard(r)
    changed = True
    while changed:
        changed = False
        for a, b in copy_edges:
            if (a in ok) != (b in ok):
                ok.discard(a)
                ok.discard(b)
                changed = True
    if not ok:
        return nodes, set()

    from warp._src.codegen_metal import _msl_local_init, _msl_var_type  # noqa: PLC0415

    decls: list[Node] = []
    for label in sorted(ok):
        for k, etc in enumerate(tuple_types[label]):
            try:
                msl_type = _msl_var_type(etc)
            except Exception:
                return nodes, set()
            decls.append(_RawLine(raw=f"    {msl_type} var_{label}__t{k}{_msl_local_init(msl_type)};"))
            if extra_var_ctypes is not None:
                extra_var_ctypes[f"{label}__t{k}"] = etc

    def rewrite_leaf(n: Node) -> list[Node]:
        raw = getattr(n, "raw", "") or ""
        if "var_" not in raw:
            return [n]
        m = _TUPLE_CTOR_PAT.match(raw)
        if m and m.group("lhs") in ok:
            args = _split_top_level_args(m.group("args"))
            lhs = m.group("lhs")
            return parse([f"{m.group('indent')}var_{lhs}__t{k} = {a.strip()};" for k, a in enumerate(args)])
        m = _TUPLE_COPY_PAT.match(raw)
        if m and m.group("lhs") in ok:
            lhs, rhs = m.group("lhs"), m.group("rhs")
            n_el = len(tuple_types[lhs])
            return parse([f"{m.group('indent')}var_{lhs}__t{k} = var_{rhs}__t{k};" for k in range(n_el)])

        def _sub(mm: re.Match[str]) -> str:
            if mm.group(2) in ok:
                return f"var_{mm.group(2)}__t{mm.group(1)}"
            return mm.group(0)

        new_raw = _TUPLE_EXTRACT_PAT.sub(_sub, raw)
        if new_raw == raw:
            return [n]
        return parse([new_raw])

    def walk(ns) -> list[Node]:
        out: list[Node] = []
        for n in ns:
            if isinstance(n, If):
                out.append(
                    If(raw=n.raw, cond=n.cond, body=tuple(walk(n.body)), raw_open=n.raw_open, raw_close=n.raw_close)
                )
            elif isinstance(n, For):
                out.append(
                    For(
                        raw=n.raw,
                        iter_var=n.iter_var,
                        range_var=n.range_var,
                        start=n.start,
                        stop=n.stop,
                        body=tuple(walk(n.body)),
                        step=n.step,
                    )
                )
            elif isinstance(n, While):
                out.append(While(raw=n.raw, label_k=n.label_k, body=tuple(walk(n.body))))
            elif isinstance(n, _DoWhileZero):
                out.append(_DoWhileZero(raw=n.raw, body=tuple(walk(n.body))))
            else:
                out.extend(rewrite_leaf(n))
        return out

    return [*decls, *walk(nodes)], set(ok)


# ---------------------------------------------------------------------------
# Array fields of ``wp.array[Struct]`` elements
# ---------------------------------------------------------------------------
# A struct element stores its array fields as host-side ``array_t`` records
# (CPU ``contents()`` pointers on Metal), which a kernel cannot dereference.
# Kernels that merely *contain* such reads on a path that only runs when the
# struct array is non-empty (Newton's ``compute_shape_local_bounds`` reads
# Gaussian splat data, but every model without splats passes ``None``) must
# still compile. Reads lower to zero values and the arg label is reported so
# the launcher can refuse a launch with a non-empty array.

_SA_ADDR_PAT = re.compile(r"^\s*var_(?P<lhs>\w+)\s*=\s*wp::address\s*\(\s*var_(?P<arr>\w+)\s*,(?P<rest>.*)\)\s*;\s*$")


def fold_struct_array_array_fields(
    nodes: list[Node],
    adj,
    extra_var_ctypes: dict[str, str] | None = None,
    const_ints: dict[str, int] | None = None,
    synthetic_out: dict[str, tuple[str, tuple[str, ...]]] | None = None,
) -> tuple[list[Node], set[str], set[str]]:
    """Bind or stub reads of array fields through ``wp.array[Struct]`` elements.

    When the element index is a non-negative constant (Newton's VBD kernels
    read ``collision_info_array[0].<field>``) and ``synthetic_out`` is given,
    each array field becomes a synthetic array input
    ``<arg>__e<k>__<field>`` recorded in ``synthetic_out`` as
    ``(arg, ("[k]", field))``; the launcher binds it from the element's
    array record. Reads through any other element are stubbed.

    Returns ``(nodes, skip_decls, arg_labels)`` where ``arg_labels`` names
    the struct-array kernel args whose array fields are read through a
    stub.
    """
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.codegen_metal import (  # noqa: PLC0415
        MetalCodegenError,
        _is_array_arg,
        _is_array_arg_type,
        _msl_var_type,
        _msl_zero_init,
    )

    struct_args: dict[str, set[str]] = {}
    for a in adj.args:
        if not _is_array_arg(a):
            continue
        dtype = getattr(a.type, "dtype", None)
        if isinstance(dtype, Struct):
            fields = {f for f, v in dtype.vars.items() if _is_array_arg_type(v.type)}
            if fields:
                struct_args[a.label] = fields
    if not struct_args:
        return nodes, set(), set()
    struct_ctypes = {a.label: getattr(a.type.dtype, "native_name", None) for a in adj.args if a.label in struct_args}

    ctypes_of: dict[str, str] = {v.label: v.ctype() for v in adj.variables}
    ctypes_of.update(extra_var_ctypes or {})

    elem: dict[str, str] = {}  # element ptr / struct copy label -> arg label
    elem_idx: dict[str, int] = {}  # element ptr / copy label -> constant element index
    fptr: dict[str, str] = {}  # array-field ptr / array value label -> arg label
    eptr: dict[str, str] = {}  # element-of-array-field ptr label -> arg label
    syn_ptr: dict[str, str] = {}  # array-field ptr label -> synthetic array label
    syn_val: dict[str, str] = {}  # loaded array-field value label -> synthetic array label
    # Dynamic element index: a per-field pointer table (see
    # ``_struct_array_ptr_table``). Values are ``(table label, index local,
    # field type)``.
    elem_dyn: dict[str, str] = {}  # element ptr / copy label -> captured index local
    pt_ptr: dict[str, tuple[str, str, Any]] = {}
    pt_val: dict[str, tuple[str, str, Any]] = {}
    pt_shape: dict[str, tuple[str, str, Any]] = {}
    pt_elem: dict[str, tuple[str, str, Any, list[str]]] = {}
    pt_decls: list[Node] = []
    used: set[str] = set()
    consts = dict(const_ints or {})
    for v in adj.variables:
        if isinstance(v.constant, int) and not isinstance(v.constant, bool):
            consts.setdefault(str(v.label), v.constant)

    def _const_index(rest: str) -> int | None:
        parts = [p.strip() for p in _split_top_level_args(rest)]
        if len(parts) != 1:
            return None
        p = parts[0]
        if re.fullmatch(r"\d+", p):
            return int(p)
        if p.startswith("var_") and isinstance(consts.get(p[4:]), int) and consts[p[4:]] >= 0:
            return consts[p[4:]]
        return None

    # Struct values whose element index can be tracked at run time: each
    # gets its own index local (``var_X__ptidx``, -1 for a default-constructed
    # struct, whose array members are empty) that every definition of ``X``
    # updates. A value qualifies only when *every* definition is an element
    # address with a runtime index, a default construction, or a load / copy /
    # ``wp::where`` / ``wp::assign`` of qualifying values of one struct-array
    # argument, and no array member is written through it. Anything else stays
    # untracked, so reading its array members fails loudly.
    track_arg, maybe_empty = (
        _sa_trackable(emit(nodes), struct_args, struct_ctypes, ctypes_of, _const_index)
        if synthetic_out is not None
        else ({}, set())
    )
    maybe_empty = {f"{label}__ptidx" for label in maybe_empty}  # as index-local names

    nonneg_cache: list[set[str]] = []

    def _wrapped_index(arr: str, rest: str) -> str:
        """The element index of ``wp::address(arr, rest)`` wrapped like native
        Warp (``arr[-1]`` is the last element), as ``wrap_negative_array_indices``
        does for the address itself."""
        idx = rest.strip()
        mi = re.fullmatch(r"var_(\w+)", idx)
        if mi is None:
            return idx
        if not nonneg_cache:
            nonneg_cache.append(_nonneg_locals(nodes, consts))
        if mi.group(1) in nonneg_cache[0]:
            return idx
        return f"wp_wrap_index({idx}, {arr}_shape[0])"

    def _sub_syn(text: str) -> str:
        if not syn_val:
            return text
        return re.sub(r"\bvar_(\w+)\b", lambda mm: f"var_{syn_val.get(mm.group(1), mm.group(1))}", text)

    def cap_of(label: str) -> str:
        if label not in elem_dyn:
            raise MetalCodegenError(
                f"Kernel {adj.fun_name!r}: internal error tracking struct-array element 'var_{label}'"
            )
        return f"var_{elem_dyn[label]}"

    def bind(label: str, arg: str | None, index_expr: str, indent: str) -> list[Node]:
        """``label`` now holds element ``index_expr`` of ``arg`` (-1: default)."""
        cap = f"{label}__ptidx"
        if label not in elem_dyn:
            pt_decls.append(_RawLine(raw=f"    int var_{cap} = -1;"))
            if arg is not None:
                elem[label] = arg
            elem_dyn[label] = cap
        return [_RawLine(raw=f"{indent}var_{cap} = {index_expr};")]

    def rewrite_leaf(n: Node) -> list[Node]:
        raw = getattr(n, "raw", "") or ""
        if "var_" not in raw:
            return [n]
        ind = _leading_indent(raw)
        m = _SA_DEFAULT_STRUCT_PAT.match(raw)
        if m and m.group("lhs") in track_arg:
            return [n, *bind(m.group("lhs"), track_arg[m.group("lhs")], "-1", ind)]
        m = _SA_WHERE_PAT.match(raw)
        if m and m.group("lhs") in track_arg:
            lhs, a, b = m.group("lhs"), m.group("a"), m.group("b")
            sel = f"((var_{m.group('c')}) ? ({cap_of(a)}) : ({cap_of(b)}))"
            return [n, *bind(lhs, track_arg[lhs], sel, ind)]
        m = _SA_ASSIGN_PAT.match(raw)
        if m and m.group("dst") in track_arg:
            return [n, *bind(m.group("dst"), track_arg[m.group("dst")], cap_of(m.group("src")), ind)]
        m = _SA_ADDR_PAT.match(raw)
        if m and m.group("arr") in struct_args:
            elem[m.group("lhs")] = m.group("arr")
            k = _const_index(m.group("rest"))
            if k is not None and synthetic_out is not None:
                elem_idx[m.group("lhs")] = k
            elif m.group("lhs") in track_arg:
                return [n, *bind(m.group("lhs"), m.group("arr"), _wrapped_index(m.group("arr"), m.group("rest")), ind)]
            return [n]
        m = _MESH_LOAD_PAT.match(raw)
        if m:
            src, lhs = m.group("src"), m.group("lhs")
            if src in syn_ptr:
                syn_val[lhs] = syn_ptr[src]
                return []
            if src in pt_ptr:
                pt_val[lhs] = pt_ptr[src]
                return []
            if src in pt_shape:
                pt_shape[lhs] = pt_shape[src]
                return []
            if src in pt_elem:
                return [_RawLine(raw=f"{m.group('indent')}var_{lhs} = {_pt_read(*pt_elem[src])};")]
            if lhs in track_arg:
                return [n, *bind(lhs, track_arg[lhs], cap_of(src), m.group("indent"))]
            if src in elem and src not in elem_dyn:
                elem[lhs] = elem[src]
                if src in elem_idx:
                    elem_idx[lhs] = elem_idx[src]
                return [n]
            if src in fptr:
                fptr[lhs] = fptr[src]
                return []
            if src in eptr:
                arg = eptr[src]
                used.add(arg)
                try:
                    zero = _msl_zero_init(_msl_var_type(ctypes_of[lhs]))
                except Exception as e:
                    raise MetalCodegenError(
                        f"Kernel {adj.fun_name!r}: cannot stub a read of an array field of {arg!r}: {e}"
                    ) from e
                return [_RawLine(raw=f"{m.group('indent')}var_{lhs} = {zero};")]
        m = _MESH_COPY_PAT.match(raw)
        if m and m.group("lhs") in track_arg:
            return [n, *bind(m.group("lhs"), track_arg[m.group("lhs")], cap_of(m.group("src")), m.group("indent"))]
        if m and m.group("src") in elem and m.group("src") not in elem_dyn:
            elem[m.group("lhs")] = elem[m.group("src")]
            if m.group("src") in elem_idx:
                elem_idx[m.group("lhs")] = elem_idx[m.group("src")]
            return [n]
        if m and m.group("src") in pt_val:
            pt_val[m.group("lhs")] = pt_val[m.group("src")]
            return []
        if m and m.group("src") in fptr:
            fptr[m.group("lhs")] = fptr[m.group("src")]
            return []
        if m and m.group("src") in syn_val:
            syn_val[m.group("lhs")] = syn_val[m.group("src")]
            return []
        m = _MESH_FIELD_PTR_PAT.match(raw)
        if m and m.group("root") in elem and m.group("field") in struct_args[elem[m.group("root")]]:
            root = m.group("root")
            if root in elem_idx and synthetic_out is not None:
                arg, k, field = elem[root], elem_idx[root], m.group("field")
                syn = f"{arg}__e{k}__{field}"
                synthetic_out[syn] = (arg, (f"[{k}]", field))
                syn_ptr[m.group("lhs")] = syn
                return []
            if root in elem_dyn and synthetic_out is not None:
                arg, field = elem[root], m.group("field")
                syn = f"{arg}__pt__{field}"
                synthetic_out[syn] = (arg, ("[*]", field))
                ftype = next(a.type for a in adj.args if a.label == arg).dtype.vars[field].type
                pt_ptr[m.group("lhs")] = (syn, elem_dyn[root], ftype)
                return []
        if m and (m.group("root") in pt_ptr or m.group("root") in pt_val) and m.group("field") == "shape":
            pt_shape[m.group("lhs")] = pt_ptr.get(m.group("root")) or pt_val[m.group("root")]
            return []
            fptr[m.group("lhs")] = elem[root]
            return []
        if m and m.group("root") in syn_ptr and m.group("field") == "shape":
            return parse([f"{_leading_indent(raw)}var_{m.group('lhs')} = &(var_{syn_ptr[m.group('root')]}.shape);"])
        if m and m.group("root") in fptr and m.group("field") == "shape":
            fptr[m.group("lhs")] = fptr[m.group("root")]
            used.add(fptr[m.group("root")])
            return []
        m = _SA_ADDR_PAT.match(raw)
        if m and m.group("arr") in fptr:
            eptr[m.group("lhs")] = fptr[m.group("arr")]
            return []
        if m and m.group("arr") in pt_val:
            syn, cap, ftype = pt_val[m.group("arr")]
            pt_elem[m.group("lhs")] = (syn, cap, ftype, [x.strip() for x in _split_top_level_args(m.group("rest"))])
            return []
        if pt_shape or pt_val:

            def _sub_pt(mm: re.Match[str]) -> str:
                info = pt_shape.get(mm.group(1))
                if info is None:
                    return mm.group(0)
                k = mm.group(0)[mm.group(0).index(",") + 1 : -1].strip()
                return _guard(info[1], f"int(var_{info[0]}[(var_{info[1]}) * 5 + 1 + ({k})])")

            def _sub_len(mm: re.Match[str]) -> str:
                info = pt_val.get(mm.group(1))
                return mm.group(0) if info is None else _guard(info[1], f"int(var_{info[0]}[(var_{info[1]}) * 5 + 1])")

            new_pt = _MESH_LEN_PAT.sub(_sub_len, _MESH_SHAPE_EXTRACT_PAT.sub(_sub_pt, raw))
            if new_pt != raw:
                for ref in re.findall(r"\bvar_(\w+)\b", new_pt):
                    if ref in pt_val or ref in pt_ptr or ref in pt_elem or ref in pt_shape:
                        break
                else:
                    return [_RawLine(raw=new_pt)]
        stubbed = fptr.keys() | eptr.keys() | pt_ptr.keys() | pt_val.keys() | pt_elem.keys() | pt_shape.keys()

        def _sub_extract(mm: re.Match[str]) -> str:
            if mm.group(1) in fptr:
                used.add(fptr[mm.group(1)])
                return "0"
            return mm.group(0)

        new_raw = _sub_syn(_MESH_SHAPE_EXTRACT_PAT.sub(_sub_extract, raw))
        for ref in re.findall(r"\bvar_(\w+)\b", new_raw):
            if ref in syn_ptr:
                raise MetalCodegenError(
                    f"Kernel {adj.fun_name!r}: unsupported use of an array field of a wp.array[Struct] "
                    f"element on Metal: {raw.strip()!r}"
                )
            if ref in stubbed:
                raise MetalCodegenError(
                    f"Kernel {adj.fun_name!r}: array fields of wp.array[Struct] elements are read-only on "
                    f"Metal: {raw.strip()!r}"
                )
        return [n] if new_raw == raw else parse([new_raw])

    def walk(ns) -> list[Node]:
        out: list[Node] = []
        for n in ns:
            if isinstance(n, If):
                out.append(
                    If(raw=n.raw, cond=n.cond, body=tuple(walk(n.body)), raw_open=n.raw_open, raw_close=n.raw_close)
                )
            elif isinstance(n, For):
                out.append(
                    For(
                        raw=n.raw,
                        iter_var=n.iter_var,
                        range_var=n.range_var,
                        start=n.start,
                        stop=n.stop,
                        body=tuple(walk(n.body)),
                        step=n.step,
                    )
                )
            elif isinstance(n, While):
                out.append(While(raw=n.raw, label_k=n.label_k, body=tuple(walk(n.body))))
            elif isinstance(n, _DoWhileZero):
                out.append(_DoWhileZero(raw=n.raw, body=tuple(walk(n.body))))
            else:
                out.extend(rewrite_leaf(n))
        return out

    def _guard(cap: str, expr: str) -> str:
        """``expr`` reads pointer-table row ``cap``; an empty array (index -1,
        a default-constructed struct) has shape 0 and no row."""
        return f"((var_{cap}) < 0 ? 0 : {expr})" if cap in maybe_empty else expr

    def _pt_read(syn: str, cap: str, ftype, idx: list[str]) -> str:
        """Element ``idx`` of the array field whose pointer-table row is ``cap``."""
        from warp._src.codegen import Var  # noqa: PLC0415
        from warp._src.codegen_metal import (  # noqa: PLC0415
            _SCALAR_CTYPE_TO_MSL,
            _mat_native,
            _msl_mat_name,
            _msl_vec_ctor,
        )

        dtype = ftype.dtype
        scalar_t = getattr(dtype, "_wp_scalar_type_", dtype)
        scalar = _SCALAR_CTYPE_TO_MSL.get(Var.dtype_to_ctype(scalar_t))
        if scalar is None or scalar in ("double",):
            raise MetalCodegenError(
                f"Kernel {adj.fun_name!r}: array field of {Var.dtype_to_ctype(dtype)!r} elements read through a "
                "wp.array[Struct] element is not supported on Metal"
            )
        # ``_PTAB_ROW`` in codegen_metal. Reading an element of an empty
        # array (index -1) is out of bounds on every device; clamp the row so
        # it at least stays inside the table.
        row = f"(metal::max(var_{cap}, 0)) * 5" if cap in maybe_empty else f"(var_{cap}) * 5"
        dims = [f"int(var_{syn}[{row} + {1 + d}])" for d in range(len(idx))]
        flat = ""
        for d, i in enumerate(idx):
            wrapped = i if re.fullmatch(r"\d+", i) else f"wp_wrap_index({i}, {dims[d]})"
            flat = wrapped if not flat else f"({flat}) * {dims[d]} + {wrapped}"
        p = f"reinterpret_cast<device const {scalar}*>(var_{syn}[{row}])"
        gen = getattr(dtype, "_wp_generic_type_str_", None)
        if gen is None:
            return f"{p}[{flat}]"
        if gen in ("vec_t", "quat_t", "transform_t"):
            n = 7 if gen == "transform_t" else int(dtype._length_)
            comps = ", ".join(f"{p}[({flat}) * {n} + {k}]" for k in range(n))
            return f"{_msl_vec_ctor(n, scalar)}({comps})"
        if gen == "mat_t":
            rows, cols = (int(x) for x in dtype._shape_)
            if not _mat_native(rows, cols, scalar):
                raise MetalCodegenError(
                    f"Kernel {adj.fun_name!r}: {rows}x{cols} matrix array field read through a wp.array[Struct] "
                    "element is not supported on Metal"
                )
            base = f"({flat}) * {rows * cols}"
            colv = [
                f"{_msl_vec_ctor(rows, scalar)}({', '.join(f'{p}[{base} + {r * cols + c}]' for r in range(rows))})"
                for c in range(cols)
            ]
            return f"{_msl_mat_name(rows, cols, scalar)}({', '.join(colv)})"
        raise MetalCodegenError(
            f"Kernel {adj.fun_name!r}: array field of {dtype!r} elements read through a wp.array[Struct] element "
            "is not supported on Metal"
        )

    out = walk(nodes)
    if pt_decls:
        out = [*pt_decls, *out]
    skip_out = set(fptr) | set(eptr) | set(syn_ptr) | set(syn_val)
    skip_out |= set(pt_ptr) | set(pt_val) | set(pt_shape) | set(pt_elem)
    return out, skip_out, used


# ---------------------------------------------------------------------------
# ``wp.mesh_get(id)`` field reads
# ---------------------------------------------------------------------------
# On Metal a mesh id is the ``gpuAddress`` of a ``wp_mesh_desc_t`` descriptor
# (see ``_BVH_HELPERS`` / ``metal_bvh.py``), whose array fields are raw
# addresses of packed storage. A ``wp::Mesh`` local therefore lowers to a
# ``wp_mesh_desc_t`` value and the IR's field-pointer / array-load / address
# chains collapse into direct reads of that storage.

_SA_ASSIGN_PAT = re.compile(r"^\s*wp::assign\s*\(\s*var_(?P<dst>\w+)\s*,\s*var_(?P<src>\w+)\s*\)\s*;\s*$")
_SA_DEF_PAT = re.compile(r"^\s*(?:var_(?P<lhs>\w+)\s*=(?!=)|wp::(?:assign|store)\w*\s*\(\s*var_(?P<dst>\w+)\s*,)")


def _sa_trackable(lines, struct_args, struct_ctypes, ctypes_of, const_index):
    """Struct values whose struct-array element index can be tracked (see
    ``fold_struct_array_array_fields``): ``({label: arg or None}, labels that
    may hold a default-constructed value)``. ``None`` means only default
    values reach the label (its index is always -1)."""
    names = {v: k for k, v in struct_ctypes.items() if v}
    cand: dict[str, str] = {}  # label -> struct native name
    for label, ct in ctypes_of.items():
        base = ct.replace("*", "").replace("&", "").replace("const", "").strip()
        if base in names:
            cand[label] = base
    defs: dict[str, list[tuple[str, tuple[str, ...], str | None]]] = {}
    bad: set[str] = set()
    field_ptr_of: dict[str, str] = {}  # array-member pointer label -> struct label
    for raw in lines:
        m = _SA_DEF_PAT.match(raw)
        if m is None:
            continue
        lhs = m.group("lhs") or m.group("dst")
        if lhs in field_ptr_of and m.group("dst"):
            # A store through an array-member pointer rebinds the member.
            bad.add(field_ptr_of[lhs])
            continue
        mf = _MESH_FIELD_PTR_PAT.match(raw)
        if mf and mf.group("root") in cand:
            arg = names[cand[mf.group("root")]]
            if mf.group("field") in struct_args.get(arg, ()):
                field_ptr_of[mf.group("lhs")] = mf.group("root")
            continue
        if lhs not in cand and lhs not in ctypes_of and m.group("lhs"):
            # Synthetic locals (``var_mtp1``) have no recorded ctype: an
            # element address, or a load / copy of a candidate, is one.
            ma = _SA_ADDR_PAT.match(raw)
            ml = _MESH_LOAD_PAT.match(raw) or _MESH_COPY_PAT.match(raw)
            if ma and ma.group("arr") in struct_args:
                cand[lhs] = struct_ctypes[ma.group("arr")]
            elif ml and ml.group("src") in cand:
                cand[lhs] = cand[ml.group("src")]
        if lhs not in cand:
            continue
        ma = _SA_ADDR_PAT.match(raw)
        if ma and ma.group("arr") in struct_args:
            if const_index(ma.group("rest")) is not None or len(_split_top_level_args(ma.group("rest"))) != 1:
                bad.add(lhs)
            else:
                defs.setdefault(lhs, []).append(("addr", (), ma.group("arr")))
            continue
        md = _SA_DEFAULT_STRUCT_PAT.match(raw)
        if md and md.group("ctor") == cand[lhs]:
            defs.setdefault(lhs, []).append(("default", (), None))
            continue
        mw = _SA_WHERE_PAT.match(raw)
        if mw:
            defs.setdefault(lhs, []).append(("where", (mw.group("a"), mw.group("b")), None))
            continue
        ms = _SA_ASSIGN_PAT.match(raw)
        if ms and m.group("dst"):
            defs.setdefault(lhs, []).append(("copy", (ms.group("src"),), None))
            continue
        ml = _MESH_LOAD_PAT.match(raw) or _MESH_COPY_PAT.match(raw)
        if ml and m.group("lhs"):
            defs.setdefault(lhs, []).append(("copy", (ml.group("src"),), None))
            continue
        bad.add(lhs)
    ok = {label for label in defs if label not in bad}
    args: dict[str, set[str]] = {label: set() for label in ok}
    empty: set[str] = set()
    changed = True
    while changed:
        changed = False
        for label in list(ok):
            a = args[label]
            n_before, e_before = len(a), label in empty
            fail = False
            for kind, srcs, arg in defs[label]:
                if kind == "addr":
                    a.add(arg)
                elif kind == "default":
                    empty.add(label)
                for src in srcs:
                    if src not in ok:
                        fail = True
                        break
                    a |= args[src]
                    if src in empty:
                        empty.add(label)
            if fail or len(a) > 1:
                ok.discard(label)
                changed = True
            elif len(a) != n_before or (label in empty) != e_before:
                changed = True
    return {label: next(iter(args[label]), None) for label in ok}, empty & ok


_SA_DEFAULT_STRUCT_PAT = re.compile(r"^\s*var_(?P<lhs>\w+)\s*=\s*(?P<ctor>[A-Za-z_]\w*)\s*\(\s*\)\s*;\s*$")
_SA_WHERE_PAT = re.compile(
    r"^\s*var_(?P<lhs>\w+)\s*=\s*wp::where\s*\(\s*var_(?P<c>\w+)\s*,\s*var_(?P<a>\w+)\s*,\s*var_(?P<b>\w+)\s*\)\s*;\s*$"
)
_MESH_GET_PAT = re.compile(r"^(?P<indent>\s*)var_(?P<lhs>\w+)\s*=\s*wp::mesh_get\s*\((?P<arg>.*)\)\s*;\s*$")
_MESH_FIELD_PTR_PAT = re.compile(
    r"^\s*var_(?P<lhs>\w+)\s*=\s*&\s*\(\s*\(?\s*var_(?P<root>\w+)\s*\)?\s*(?:\.|->)\s*(?P<field>\w+)\s*\)\s*;\s*$"
)
_MESH_LOAD_PAT = re.compile(r"^(?P<indent>\s*)var_(?P<lhs>\w+)\s*=\s*wp::load\s*\(\s*var_(?P<src>\w+)\s*\)\s*;\s*$")
_MESH_COPY_PAT = re.compile(
    r"^(?P<indent>\s*)var_(?P<lhs>\w+)\s*=\s*(?:wp::copy\s*\(\s*)?var_(?P<src>\w+)\s*\)?\s*;\s*$"
)
_MESH_ADDRESS_PAT = re.compile(
    r"^\s*var_(?P<lhs>\w+)\s*=\s*wp::address\s*\(\s*var_(?P<arr>\w+)\s*,\s*(?P<idx>[^,()]+?)\s*\)\s*;\s*$"
)
_MESH_SHAPE_EXTRACT_PAT = re.compile(r"\bwp::extract\s*\(\s*var_(\w+)\s*,\s*[^,()]+?\s*\)")
_MESH_LEN_PAT = re.compile(r"\bwp::len\s*\(\s*var_(\w+)\s*\)")
# Array fields: element read expression and dim-0 length, given the MSL
# descriptor expression ``d`` and index ``i``.
_MESH_ARRAY_FIELDS = {
    "points": (lambda d, i: f"wp_bvh_load_v3({d}.points, {i})", lambda d: f"{d}.num_points"),
    # A mesh built without velocities has a null array (shape 0), as on CPU.
    "velocities": (
        lambda d, i: f"wp_bvh_load_v3({d}.velocities, {i})",
        lambda d: f"(({d}.velocities != 0ul) ? {d}.num_points : 0)",
    ),
    "indices": (lambda d, i: f"wp_bvh_int_ptr({d}.indices)[{i}]", lambda d: f"({d}.num_tris * 3)"),
}
_MESH_SCALAR_FIELDS = ("num_points", "num_tris", "average_edge_length")


def fold_mesh_get(
    nodes: list[Node], adj, extra_var_ctypes: dict[str, str] | None = None
) -> tuple[list[Node], set[str]]:
    """Lower ``wp.mesh_get(id)`` locals and their field reads.

    ``var_M = wp::mesh_get(id)`` becomes ``var_M = wp_mesh_get_desc(id)``
    (``wp::Mesh`` declares as ``wp_mesh_desc_t``). Field pointers
    (``&((var_M).points)``), the array values loaded from them, their
    ``shape`` pointers/values and element addresses are aliased away;
    element loads become ``wp_bvh_load_v3(var_M.points, i)`` /
    ``wp_bvh_int_ptr(var_M.indices)[i]`` and ``shape[0]`` reads become the
    descriptor's counts. Writes through a mesh field are rejected.

    Returns ``(nodes, skip_decls)``.
    """
    mesh_labels = {v.label for v in adj.variables if v.ctype() == "wp::Mesh"}
    mesh_labels |= {label for label, ct in (extra_var_ctypes or {}).items() if ct == "wp::Mesh"}
    if not mesh_labels:
        return nodes, set()

    # Resolve aliases in program order (the IR defines before it uses).
    field_ptr: dict[str, tuple[str, str]] = {}  # ptr label -> (mesh, field)
    arr: dict[str, tuple[str, str]] = {}  # array_t label -> (mesh, field)
    shape_ptr: dict[str, tuple[str, str]] = {}
    shape_val: dict[str, tuple[str, str]] = {}
    elem_ptr: dict[str, tuple[str, str, str]] = {}  # ptr label -> (mesh, field, idx)

    def mesh_expr(m: str) -> str:
        return f"var_{m}"

    def rewrite_leaf(n: Node) -> list[Node]:
        raw = getattr(n, "raw", "") or ""
        if "var_" not in raw:
            return [n]
        m = _MESH_GET_PAT.match(raw)
        if m and m.group("lhs") in mesh_labels:
            return [_RawLine(raw=f"{m.group('indent')}var_{m.group('lhs')} = wp_mesh_get_desc({m.group('arg')});")]
        m = _MESH_FIELD_PTR_PAT.match(raw)
        if m:
            root, field = m.group("root"), m.group("field")
            if root in mesh_labels:
                field_ptr[m.group("lhs")] = (root, field)
                return []
            if field == "shape" and root in field_ptr:
                shape_ptr[m.group("lhs")] = field_ptr[root]
                return []
            if field == "shape" and root in arr:
                shape_ptr[m.group("lhs")] = arr[root]
                return []
        m = _MESH_LOAD_PAT.match(raw)
        if m:
            src, lhs, indent = m.group("src"), m.group("lhs"), m.group("indent")
            if src in field_ptr:
                mesh, field = field_ptr[src]
                if field in _MESH_SCALAR_FIELDS:
                    return [_RawLine(raw=f"{indent}var_{lhs} = {mesh_expr(mesh)}.{field};")]
                if field not in _MESH_ARRAY_FIELDS:
                    raise _metal_codegen_error(f"wp.mesh_get(): field {field!r} is not supported on Metal")
                arr[lhs] = (mesh, field)
                return []
            if src in shape_ptr:
                shape_val[lhs] = shape_ptr[src]
                return []
            if src in elem_ptr:
                mesh, field, idx = elem_ptr[src]
                read = _MESH_ARRAY_FIELDS[field][0](mesh_expr(mesh), idx)
                return [_RawLine(raw=f"{indent}var_{lhs} = {read};")]
        m = _MESH_COPY_PAT.match(raw)
        if m and m.group("src") in arr:
            arr[m.group("lhs")] = arr[m.group("src")]
            return []
        m = _MESH_ADDRESS_PAT.match(raw)
        if m and m.group("arr") in arr:
            mesh, field = arr[m.group("arr")]
            elem_ptr[m.group("lhs")] = (mesh, field, m.group("idx"))
            return []

        def _len_of(label: str) -> str | None:
            src = shape_val.get(label) or arr.get(label)
            if src is None:
                return None
            mesh, field = src
            return _MESH_ARRAY_FIELDS[field][1](mesh_expr(mesh))

        def _sub_extract(mm: re.Match[str]) -> str:
            ln = _len_of(mm.group(1)) if mm.group(1) in shape_val else None
            return f"({ln})" if ln is not None else mm.group(0)

        def _sub_len(mm: re.Match[str]) -> str:
            ln = _len_of(mm.group(1)) if mm.group(1) in arr else None
            return f"({ln})" if ln is not None else mm.group(0)

        new_raw = _MESH_LEN_PAT.sub(_sub_len, _MESH_SHAPE_EXTRACT_PAT.sub(_sub_extract, raw))
        # Membership per dict: rebuilding the union of all alias keys for
        # every leaf made this pass quadratic on mesh-heavy kernels.
        for ref in re.findall(r"\bvar_(\w+)\b", new_raw):
            if ref in field_ptr or ref in arr or ref in shape_ptr or ref in shape_val or ref in elem_ptr:
                raise _metal_codegen_error(
                    f"wp.mesh_get(): unsupported use of a mesh field on Metal (only element reads and "
                    f"shape queries of points/velocities/indices are supported): {raw.strip()!r}"
                )
        if new_raw == raw:
            return [n]
        return [_RawLine(raw=new_raw)]

    def walk(ns) -> list[Node]:
        out: list[Node] = []
        for n in ns:
            if isinstance(n, If):
                out.append(
                    If(raw=n.raw, cond=n.cond, body=tuple(walk(n.body)), raw_open=n.raw_open, raw_close=n.raw_close)
                )
            elif isinstance(n, For):
                out.append(
                    For(
                        raw=n.raw,
                        iter_var=n.iter_var,
                        range_var=n.range_var,
                        start=n.start,
                        stop=n.stop,
                        body=tuple(walk(n.body)),
                        step=n.step,
                    )
                )
            elif isinstance(n, While):
                out.append(While(raw=n.raw, label_k=n.label_k, body=tuple(walk(n.body))))
            elif isinstance(n, _DoWhileZero):
                out.append(_DoWhileZero(raw=n.raw, body=tuple(walk(n.body))))
            else:
                out.extend(rewrite_leaf(n))
        return out

    out = walk(nodes)
    skip = set(field_ptr) | set(arr) | set(shape_ptr) | set(shape_val) | set(elem_ptr)
    return out, skip


def _metal_codegen_error(msg: str) -> Exception:
    from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

    return MetalCodegenError(msg)


_UNSUPPORTED_CTYPE_PREFIXES = ("wp::str", "wp::tuple_t")


def fold_drop_unsupported_locals(
    nodes: list[Node], adj, extra_var_ctypes: dict[str, str] | None = None
) -> tuple[list[Node], set[str]]:
    """Drop dead-code statements whose values are typed in something MSL
    can't represent.

    ``wp::str`` constants only feed ``wp.printf`` calls (diagnostic warnings
    — MSL has no usable printf in regular kernels). ``wp::tuple_t`` locals
    are constructed by ``wp.matrix(..., shape=(N,M), dtype=int)`` sugar but
    never read by the kernel body. Both can be elided entirely: drop the
    assignment lines, drop printf calls, and skip the locals' declarations.

    ``extra_var_ctypes`` carries the inliner's mangled-label ctype map so
    ``wp.printf`` calls inside inlined ``@wp.func`` bodies (mujoco_warp's
    EPA overflow warnings) are elided the same as kernel-level ones.

    Mirror of ``_preprocess_drop_unsupported_locals`` from the regex
    pipeline.
    """
    drop_locals: set[str] = set()
    for var in adj.variables:
        ct = var.ctype()
        if any(ct.startswith(p) for p in _UNSUPPORTED_CTYPE_PREFIXES):
            drop_locals.add(var.label)
    for label, ct in (extra_var_ctypes or {}).items():
        if any(ct.startswith(p) for p in _UNSUPPORTED_CTYPE_PREFIXES):
            drop_locals.add(label)
    skip_decls = set(drop_locals)

    if not drop_locals and not has_print_calls(nodes):
        return nodes, skip_decls

    return _apply_drop_unsupported(nodes, drop_locals), skip_decls


# ``wp.printf`` lowers to ``printf(...)``; ``wp.print(x)`` to ``wp::print(x)``
# (and ``wp::adj_print`` in reverse bodies). ``wp.expect_eq`` / ``expect_neq``
# / ``expect_near`` only print on mismatch (``warp/native/builtin.h``; they
# never abort and have no adjoint), so they are output-only like ``print``.
# See ``warp.config.metal_print``.
_PRINT_OPS = frozenset({"printf", "print", "adj_print", "expect_eq", "expect_neq", "expect_near"})


def has_print_calls(nodes) -> bool:
    """True if the node tree contains a ``wp.print`` / ``wp.printf`` call."""
    return any(isinstance(n, VoidCall) and n.op in _PRINT_OPS for n in _iter_leaves(nodes))


def _apply_drop_unsupported(nodes: tuple[Node, ...] | list[Node], drop: set[str]) -> list[Node]:
    out: list[Node] = []
    for n in nodes:
        if isinstance(n, VoidCall) and n.op in _PRINT_OPS:
            continue
        if isinstance(n, Assign) and n.lhs in drop:
            continue
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(_apply_drop_unsupported(n.body, drop)),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, For):
            out.append(
                For(
                    raw=n.raw,
                    iter_var=n.iter_var,
                    range_var=n.range_var,
                    start=n.start,
                    stop=n.stop,
                    body=tuple(_apply_drop_unsupported(n.body, drop)),
                    step=n.step,
                )
            )
            continue
        if isinstance(n, While):
            out.append(
                While(
                    raw=n.raw,
                    label_k=n.label_k,
                    body=tuple(_apply_drop_unsupported(n.body, drop)),
                )
            )
            continue
        if isinstance(n, _DoWhileZero):
            out.append(_DoWhileZero(raw=n.raw, body=tuple(_apply_drop_unsupported(n.body, drop))))
            continue
        out.append(n)
    return out


# ---------------------------------------------------------------------------
# View / slice fold (Phase 1.2a)
# ---------------------------------------------------------------------------
# Fold ``slice_t`` + ``view`` IR patterns into direct array ops on the
# underlying argument. Output-equivalent to ``_preprocess_views`` from
# :mod:`warp._src.codegen_metal`, but operates on parsed nodes and recurses
# into structured bodies so view ops nested inside For/While/If get handled
# the same as top-level ones.
#
# Supported pattern (the only one mujoco_warp uses):
#
#     var_S = wp::slice_t(i, i, 0);          // step == 0 == "integer index"
#     var_V = wp::view(arr, var_S, ...);     // arr is a kernel arg
#     ... downstream wp::address / wp::array_store / wp::atomic_* on var_V ...
#
# The downstream ops are rewritten into the same ops on ``arr``, with the
# slice's integer index(es) prepended to the index list. Slice and view
# definitions become declaration-skipped aliases.


_CONST_CMP_PAT = re.compile(r"^\(\s*var_(\w+)\s*(==|!=|<=|>=|<|>)\s*var_(\w+)\s*\)$")
_CONST_NOT_PAT = re.compile(r"^!\(?\s*var_(\w+)\s*\)?$")
_CONST_ANDOR_PAT = re.compile(r"^var_(\w+)\s*(&&|\|\|)\s*var_(\w+)$")
_CONST_COPY_PAT = re.compile(r"^var_(\w+)$")
_IF_COND_VAR_PAT = re.compile(r"^\(?\s*var_(\w+)\s*\)?$")

_CMP_OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def fold_const_branches(nodes: list[Node], adj, extra_const_ints: dict[str, int] | None = None) -> list[Node]:
    """Drop ``if`` bodies whose condition is statically known.

    mujoco_warp's kernel builders bake geom types as Python closure
    constants, so the GJK/EPA helpers are full of
    ``if geomtype == GeomType.MESH:`` branches that native compilers
    dead-code-eliminate. Our MSL pipeline must do the same: the dead
    branches reference struct array fields (``geom.vert``) that are never
    assigned for non-mesh geoms, which otherwise reach codegen as
    unresolvable pointer chains — and they roughly double the emitted
    source of the collision kernels.

    Only single-assignment labels fold (Warp IR temporaries are SSA;
    anything reassigned — e.g. accumulated ``cond && extra`` chains — is
    left alone), and only comparisons/copies/negations/conjunctions whose
    inputs are const ints or already-folded const bools.
    """
    const_ints: dict[str, int] = {}
    for var in adj.variables:
        if var.constant is not None and isinstance(var.constant, int) and not isinstance(var.constant, bool):
            const_ints[var.label] = var.constant
    if extra_const_ints:
        const_ints.update(extra_const_ints)

    assign_counts: dict[str, int] = {}

    def _count(ns: tuple[Node, ...] | list[Node]) -> None:
        for n in ns:
            if isinstance(n, Assign):
                assign_counts[n.lhs] = assign_counts.get(n.lhs, 0) + 1
            if isinstance(n, (If, For, While, _DoWhileZero)):
                _count(n.body)

    _count(nodes)

    const_bools: dict[str, bool] = {}

    def _eval_pass(ns: tuple[Node, ...] | list[Node]) -> bool:
        changed = False
        for n in ns:
            if isinstance(n, Assign) and assign_counts.get(n.lhs) == 1 and n.lhs not in const_bools:
                raw = n.expr.raw.strip()
                m = _CONST_CMP_PAT.match(raw)
                if m and m.group(1) in const_ints and m.group(3) in const_ints:
                    const_bools[n.lhs] = _CMP_OPS[m.group(2)](const_ints[m.group(1)], const_ints[m.group(3)])
                    changed = True
                    continue
                m = _CONST_NOT_PAT.match(raw)
                if m and m.group(1) in const_bools:
                    const_bools[n.lhs] = not const_bools[m.group(1)]
                    changed = True
                    continue
                m = _CONST_ANDOR_PAT.match(raw)
                if m and m.group(1) in const_bools and m.group(3) in const_bools:
                    a, b = const_bools[m.group(1)], const_bools[m.group(3)]
                    const_bools[n.lhs] = (a and b) if m.group(2) == "&&" else (a or b)
                    changed = True
                    continue
                m = _CONST_COPY_PAT.match(raw)
                if m and m.group(1) in const_bools:
                    const_bools[n.lhs] = const_bools[m.group(1)]
                    changed = True
                    continue
            if isinstance(n, (If, For, While, _DoWhileZero)):
                changed |= _eval_pass(n.body)
        # Short-circuit ``a or b`` / ``a and b``, which Warp emits as
        #   x = a; if (!x) { ...; x = x || b; }   (``if (x)`` / ``&&`` for and)
        # ``x`` has two assignments, so it is folded as a pattern: the
        # value is const when ``a`` decides it or both operands are const.
        # The ``if`` itself is left to run (it reads the first value).
        for i in range(len(ns) - 1):
            n, nxt = ns[i], ns[i + 1]
            if not isinstance(n, Assign) or n.lhs in const_bools or assign_counts.get(n.lhs) != 2:
                continue
            ma = _CONST_COPY_PAT.match(n.expr.raw.strip())
            if not ma or not isinstance(nxt, If) or not nxt.body:
                continue
            last = nxt.body[-1]
            if not isinstance(last, Assign) or last.lhs != n.lhs:
                continue
            mo = _CONST_ANDOR_PAT.match(last.expr.raw.strip())
            if not mo or mo.group(1) != n.lhs:
                continue
            is_or = mo.group(2) == "||"
            cond = nxt.cond.strip()
            want = _CONST_NOT_PAT.match(cond) if is_or else _IF_COND_VAR_PAT.match(cond)
            if not want or want.group(1) != n.lhs:
                continue
            a = const_bools.get(ma.group(1))
            b = const_bools.get(mo.group(3))
            if a is not None and a == is_or:
                val = a
            elif a is not None and b is not None:
                val = b
            else:
                continue
            const_bools[n.lhs] = val
            short_circuit_ifs.add(id(nxt))
            changed = True
        return changed

    short_circuit_ifs: set[int] = set()
    while _eval_pass(nodes):
        pass

    if not const_bools:
        return nodes

    def _const_cond(cond: str) -> bool | None:
        c = cond.strip()
        m = _IF_COND_VAR_PAT.match(c)
        if m and m.group(1) in const_bools:
            return const_bools[m.group(1)]
        m = _CONST_NOT_PAT.match(c)
        if m and m.group(1) in const_bools:
            return not const_bools[m.group(1)]
        return None

    folded_where: set[str] = set()

    def _fold_where(n: Assign) -> Node | None:
        # ``x = wp::where(c, a, b)`` merges values assigned in an ``if``'s
        # branches; with ``c`` constant one branch was dropped above, and
        # its value (for an array, an alias that is never declared) must
        # not be referenced.
        raw = n.expr.raw.strip()
        if not raw.startswith("wp::where(") or not raw.endswith(")"):
            return None
        args = [a.strip() for a in _split_top_level_args(raw[len("wp::where(") : -1])]
        if len(args) != 3:
            return None
        m = _IF_COND_VAR_PAT.match(args[0])
        if not m or m.group(1) not in const_bools:
            return None
        chosen = args[1] if const_bools[m.group(1)] else args[2]
        indent = n.raw[: len(n.raw) - len(n.raw.lstrip())]
        try:
            folded = parse_line(f"{indent}var_{n.lhs} = {chosen};")
        except MetalASTParseError:
            return None
        folded_where.add(n.lhs)
        return folded

    def _rewrite(ns: tuple[Node, ...] | list[Node]) -> list[Node]:
        out: list[Node] = []
        for n in ns:
            if isinstance(n, Assign):
                folded = _fold_where(n)
                if folded is not None:
                    out.append(folded)
                    continue
            if isinstance(n, If):
                known = None if id(n) in short_circuit_ifs else _const_cond(n.cond)
                if known is not None:
                    if known:
                        out.extend(_rewrite(n.body))
                    continue
                out.append(
                    If(raw=n.raw, cond=n.cond, body=tuple(_rewrite(n.body)), raw_open=n.raw_open, raw_close=n.raw_close)
                )
                continue
            if isinstance(n, For):
                out.append(
                    For(
                        raw=n.raw,
                        iter_var=n.iter_var,
                        range_var=n.range_var,
                        start=n.start,
                        stop=n.stop,
                        body=tuple(_rewrite(n.body)),
                        step=n.step,
                    )
                )
                continue
            if isinstance(n, While):
                out.append(While(raw=n.raw, label_k=n.label_k, body=tuple(_rewrite(n.body))))
                continue
            if isinstance(n, _DoWhileZero):
                out.append(_DoWhileZero(raw=n.raw, body=tuple(_rewrite(n.body))))
                continue
            out.append(n)
        return out

    out = _rewrite(nodes)
    if not folded_where:
        return out
    # A folded merge whose result is never read (the value of a dropped
    # branch, e.g. ``vert`` in mujoco_warp's ``multicontact`` for two
    # non-mesh geoms) is dropped with it.
    refs: dict[str, int] = {}

    def _count_refs(ns) -> None:
        for n in ns:
            for lbl in _VAR_LABEL_PAT.findall(n.raw):
                refs[lbl] = refs.get(lbl, 0) + 1
            body = getattr(n, "body", None)
            if isinstance(body, tuple):
                _count_refs(body)
                raw_close = getattr(n, "raw_close", None)
                if raw_close:
                    for lbl in _VAR_LABEL_PAT.findall(raw_close):
                        refs[lbl] = refs.get(lbl, 0) + 1

    _count_refs(out)
    dead = {lbl for lbl in folded_where if refs.get(lbl, 0) <= 1}
    if not dead:
        return out

    def _drop(ns) -> list[Node]:
        res: list[Node] = []
        for n in ns:
            if isinstance(n, Assign) and n.lhs in dead:
                continue
            body = getattr(n, "body", None)
            if isinstance(body, tuple):
                n = dataclasses.replace(n, body=tuple(_drop(body)))
            res.append(n)
        return res

    return _drop(out)


_VAR_LABEL_PAT = re.compile(r"\bvar_(\w+)")


def fold_views(
    nodes: list[Node],
    adj,
    extra_const_ints: dict[str, int] | None = None,
    struct_locals: dict[str, Any] | None = None,
    struct_arg_arrays_out: dict[str, tuple[str, tuple[str, ...]]] | None = None,
    wrap_field_indices=None,
) -> tuple[list[Node], set[str]]:
    """Fold view aliases through the tree.

    ``extra_const_ints`` lets the caller supply additional const-int locals
    that aren't in ``adj.variables`` — used by the inliner to surface
    inlined constants so slice/view recognition works inside inlined
    bodies.

    ``struct_locals`` carries the inliner's mangled-label -> ``Struct``
    map so constructor calls on inlined struct locals participate in the
    array-field backing pass.

    ``struct_arg_arrays_out``, when provided, is filled with
    ``synthetic_label -> (arg_label, field_path)`` for every ``wp.array``
    field of a struct-typed KERNEL ARG the body touches. The fold rewrites
    those accesses against the synthetic array name (e.g.
    ``qp_arg__points``); the caller must bind a matching array input.

    ``wrap_field_indices(nodes, aliases)`` wraps the negative indices of
    accesses through values loaded from struct-local array fields
    (:func:`wrap_negative_array_indices` with ``field_aliases``).

    Returns ``(rewritten_nodes, skip_decls)`` — local labels whose top-
    level declarations should be suppressed (the slice_t and view
    aliases).
    """
    arg_label_set = {a.label for a in adj.args}
    const_int_vars: dict[str, int] = {}
    for var in adj.variables:
        if var.constant is not None and isinstance(var.constant, int):
            const_int_vars[var.label] = var.constant
    if extra_const_ints:
        const_int_vars.update(extra_const_ints)

    slice_aliases: dict[str, str] = {}
    _collect_slice_aliases(nodes, slice_aliases, const_int_vars)

    view_aliases: dict[str, tuple[str, list[str]]] = {}
    _collect_view_aliases(nodes, view_aliases, slice_aliases, arg_label_set)

    # Struct-local ARRAY fields (``pt.vert = epa_vert``): a store of an
    # array arg (or an already-folded view) into a struct field, followed
    # by ``ptr = &(s.field); local = wp::load(ptr)`` reads that materialise
    # a local array value. The struct-splitting machinery can't represent
    # array fields (they aren't packed into the flat struct buffer), so we
    # resolve the whole chain here: the load target becomes a view alias
    # of the backing array, and the ptr/store/load plumbing lines drop.
    # mujoco_warp's GJK/EPA kernels build their ``Geom``/``Polytope``
    # scratch entirely this way.
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.types import is_array  # noqa: PLC0415  (lazy — annotation args are ``_ArrayAnnotation``)

    array_arg_labels = {a.label for a in adj.args if is_array(a.type)}
    # Struct-typed kernel ARGS seed the backing pass: their array fields
    # have no in-kernel store (the data comes from the host), so accesses
    # resolve to synthetic ``<arg>__<path>`` array inputs instead. Only
    # active when the caller supplied ``struct_arg_arrays_out`` — the
    # rewrites are useless unless the caller binds the synthetic inputs.
    struct_arg_types = (
        {a.label: a.type for a in adj.args if isinstance(a.type, Struct)} if struct_arg_arrays_out is not None else {}
    )
    struct_local_types: dict[str, Any] = {v.label: v.type for v in adj.variables if isinstance(v.type, Struct)}
    if struct_locals:
        struct_local_types.update(struct_locals)
    field_ptr_backing, field_load_aliases = _collect_field_array_aliases(
        nodes,
        view_aliases,
        array_arg_labels,
        struct_arg_types=struct_arg_types,
        struct_local_types=struct_local_types,
        synthetic_out=struct_arg_arrays_out,
    )
    if wrap_field_indices is not None:
        # Synthetic arrays of struct arguments are wrapped after the fold.
        stored = {
            lbl: (view_aliases[lbl][0], len(view_aliases[lbl][1]))
            for lbl in field_load_aliases
            if view_aliases[lbl][0] in array_arg_labels
        }
        if stored:
            # The wrapped index labels are new, so resolve the aliases again.
            return fold_views(
                wrap_field_indices(nodes, stored),
                adj,
                extra_const_ints=extra_const_ints,
                struct_locals=struct_locals,
                struct_arg_arrays_out=struct_arg_arrays_out,
            )
    backed_field_ptrs = set(field_ptr_backing)

    # A view can be taken OF an array-typed struct field — warp.fem's
    # geometry helpers do exactly that
    # (``args.topology.tri_vertex_indices[s.element_index]``). The field
    # only becomes a resolvable array during the pass above, so collect
    # views once more now that it is; this second pass is what composes
    # ``view(<field load>, slice)`` onto the field's backing array.
    _collect_view_aliases(nodes, view_aliases, slice_aliases, arg_label_set)

    skip_decls: set[str] = set(slice_aliases) | set(view_aliases) | backed_field_ptrs
    if not view_aliases and not field_ptr_backing:
        return nodes, skip_decls

    # ``view.shape[k]`` lowers to ``&(var_V.shape)`` + load + extract.
    # Collect the pointer/value locals so the rewrite below can repoint
    # the address at the base array (the flat-side shape-alias pass then
    # handles it like any direct ``arr.shape`` access) and shift the
    # extract index by the number of folded leading dims.
    shape_ptr_shift: dict[str, tuple[str, int]] = {}
    shape_val_shift: dict[str, tuple[str, int]] = {}
    _collect_view_shape_aliases(nodes, view_aliases, shape_ptr_shift, shape_val_shift)
    # ``pt.face.shape[k]`` — same chain but through a backed array-field
    # pointer: ``&(var_P->shape)`` + load + extract.
    _collect_field_ptr_shape_aliases(nodes, field_ptr_backing, shape_ptr_shift, shape_val_shift)

    return (
        _apply_view_rewrites(
            nodes,
            slice_aliases,
            view_aliases,
            shape_val_shift,
            backed_field_ptrs,
            field_load_aliases,
            field_ptr_backing,
        ),
        skip_decls,
    )


def _strip_var_prefix(s: str) -> str | None:
    """``"var_X"`` -> ``"X"``; anything else -> ``None``."""
    if s.startswith("var_"):
        return s[len("var_") :]
    return None


def _collect_pure_load_equiv(nodes: tuple[Node, ...] | list[Node]) -> dict[str, str]:
    """Map each label holding a repeatable ``wp::load(ptr)`` to that ptr.

    Warp's IR is SSA, so ``arr[s.field]`` evaluates ``s.field`` twice and
    binds each result to its own label:

        var_A = wp::load(var_P);
        var_B = wp::load(var_P);          // same value, different label

    Two such labels denote the same value, which lets the slice
    recogniser below see ``slice_t(A, B, 0)`` as the integer index it is.

    Anything the body could write between the two loads disqualifies the
    pointer, because then the labels genuinely differ: a ``wp::store``
    through the pointer itself, or — for a pointer obtained via
    ``wp::address(arr, ...)`` — any store or atomic on ``arr``. This is
    deliberately whole-body and conservative rather than flow-sensitive;
    a missed fold only costs a clear "unsupported statement" error, while
    a wrong one would silently misindex.
    """
    load_of: dict[str, str] = {}
    addr_of: dict[str, str] = {}
    stored_ptrs: set[str] = set()
    stored_arrays: set[str] = set()
    multi: set[str] = set()

    def _walk(ns: tuple[Node, ...] | list[Node]) -> None:
        for n in ns:
            if isinstance(n, Assign):
                if n.lhs in load_of or n.lhs in addr_of or n.lhs in multi:
                    # Reassigned: no longer a single stable definition.
                    multi.add(n.lhs)
                    load_of.pop(n.lhs, None)
                    addr_of.pop(n.lhs, None)
                elif isinstance(n.expr, Builtin):
                    if n.expr.name == "load" and len(n.expr.args) == 1:
                        p = _strip_var_prefix(n.expr.args[0].strip())
                        if p is not None:
                            load_of[n.lhs] = p
                    elif n.expr.name == "address" and n.expr.args:
                        a = _strip_var_prefix(n.expr.args[0].strip())
                        if a is not None:
                            addr_of[n.lhs] = a
                    elif n.expr.name in _ATOMIC_VIEW_OPS and n.expr.args:
                        a = _strip_var_prefix(n.expr.args[0].strip())
                        if a is not None:
                            stored_arrays.add(a)
            elif isinstance(n, VoidCall) and n.args:
                target = _strip_var_prefix(n.args[0].strip())
                if target is not None:
                    if n.op == "store":
                        stored_ptrs.add(target)
                    elif n.op == "array_store" or n.op in _ATOMIC_VIEW_OPS:
                        stored_arrays.add(target)
            if isinstance(n, (If, For, While, _DoWhileZero)):
                _walk(n.body)

    _walk(nodes)
    return {label: p for label, p in load_of.items() if p not in stored_ptrs and addr_of.get(p) not in stored_arrays}


def _collect_slice_aliases(
    nodes: tuple[Node, ...] | list[Node],
    out: dict[str, str],
    const_int_vars: dict[str, int],
    load_equiv: dict[str, str] | None = None,
) -> None:
    """Walk the tree, recording every supported ``wp::slice_t(i, i, 0)`` def.

    The supported pattern is integer-index only: start and stop are the
    same value AND step is a locally-constant zero. "Same value" means the
    same label, or two loads of the same never-written pointer (see
    :func:`_collect_pure_load_equiv`).
    """
    if load_equiv is None:
        load_equiv = _collect_pure_load_equiv(nodes)
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "slice_t":
            args = n.expr.args
            if len(args) == 3:
                start_l = _strip_var_prefix(args[0])
                stop_l = _strip_var_prefix(args[1])
                step_l = _strip_var_prefix(args[2])
                same = start_l is not None and (
                    start_l == stop_l
                    or (stop_l is not None and start_l in load_equiv and load_equiv[start_l] == load_equiv.get(stop_l))
                )
                if same and step_l is not None and const_int_vars.get(step_l) == 0:
                    out[n.lhs] = start_l
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_slice_aliases(n.body, out, const_int_vars, load_equiv)


def _collect_slice_defs(nodes: tuple[Node, ...] | list[Node], out: set[str]) -> set[str]:
    """Labels assigned by any ``wp::slice_t(...)`` call, supported or not."""
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "slice_t":
            out.add(n.lhs)
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_slice_defs(n.body, out)
    return out


def _collect_view_aliases(
    nodes: tuple[Node, ...] | list[Node],
    out: dict[str, tuple[str, list[str]]],
    slice_aliases: dict[str, str],
    arg_label_set: set[str],
    slice_defs: set[str] | None = None,
) -> None:
    """Walk the tree, recording every supported ``wp::view(arr, slice...)``.

    The viewed array is either a kernel arg or an array we have already
    resolved to one — an earlier view, or an array-typed struct field
    registered by :func:`_collect_field_array_aliases`. In the latter two
    cases the index lists compose: the base array's leading indices come
    first, then this view's.
    """
    # Warp >= 1.18 indexes a view with a plain integer (``wp::view(arr, var_i)``)
    # instead of going through a ``wp::slice_t(i, i, 0)`` local; any argument
    # not defined by a ``slice_t`` call is such an integer index.
    if slice_defs is None:
        slice_defs = _collect_slice_defs(nodes, set())

    def _view_index(label):
        if label is None:
            return None
        if label in slice_aliases:
            return slice_aliases[label]
        if label not in slice_defs:
            return label
        return None

    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "view":
            args = n.expr.args
            if len(args) >= 2:
                arr_l = _strip_var_prefix(args[0])
                slice_labels = [_strip_var_prefix(a) for a in args[1:]]
                if arr_l is not None and all(_view_index(s) is not None for s in slice_labels):
                    idx = [_view_index(s) for s in slice_labels]
                    if arr_l in arg_label_set:
                        out[n.lhs] = (arr_l, idx)
                    elif arr_l in out:
                        base_arr, base_idx = out[arr_l]
                        out[n.lhs] = (base_arr, [*base_idx, *idx])
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_view_aliases(n.body, out, slice_aliases, arg_label_set, slice_defs)


def _collect_field_array_aliases(
    nodes: tuple[Node, ...] | list[Node],
    view_aliases: dict[str, tuple[str, list[str]]],
    array_arg_labels: set[str],
    struct_arg_types: dict[str, Any] | None = None,
    struct_local_types: dict[str, Any] | None = None,
    synthetic_out: dict[str, tuple[str, tuple[str, ...]]] | None = None,
) -> tuple[set[str], set[str]]:
    """Resolve struct-local array fields to their backing arrays.

    Recognised chain (labels may come from inlined ``@wp.func`` bodies):

        var_P = &(var_S.field);          # array-typed struct field ptr
        wp::store(var_P, var_SRC);       # SRC: array arg or folded view
        ...
        var_Q = &(var_S.field);
        var_A = wp::load(var_Q);         # A used like an array from here

    Every load target ``A`` is registered in ``view_aliases`` with the
    field's backing ``(arr_name, lead_idx_labels)`` so the standard view
    rewrites (address / array_store / atomics / shape) apply. A field
    assigned two DIFFERENT backings is blacklisted — its chain is left
    untouched so the unsupported-array-field error downstream still
    fires instead of silently picking one backing. The whole collection
    runs to fixpoint because a load alias can itself back another field
    (``pt2.vert = pt.vert``).

    ``struct_arg_types`` seeds a second backing source: array fields of
    struct-typed KERNEL ARGS (and of structs derived from them via
    nested-field pointers, whole-struct loads/copies, and constructor
    calls — resolved with ``struct_local_types``). Those fields have no
    in-kernel store; their backing is a synthetic ``<arg>__<path>`` array
    name recorded in ``synthetic_out`` for the caller to bind at launch.

    Returns ``(backed_field_ptr_labels, load_alias_labels)`` — the ptr
    labels whose ``&(...)`` / ``store`` lines drop, and the load targets
    whose ``wp::load`` lines drop (their declarations are suppressed via
    the caller's ``skip_decls``).
    """
    conflicted: set[tuple[str, str]] = set()
    while True:
        field_ptrs, backing, load_aliases, new_conflicts = _collect_field_aliases_round(
            nodes,
            view_aliases,
            array_arg_labels,
            conflicted,
            struct_arg_types=struct_arg_types,
            struct_local_types=struct_local_types,
            synthetic_out=synthetic_out,
        )
        if not new_conflicts:
            ptr_backing = {p: backing[key] for p, key in field_ptrs.items() if key in backing and key not in conflicted}
            view_aliases.update(load_aliases)
            return ptr_backing, set(load_aliases)
        conflicted |= new_conflicts


_COPY_RHS_PAT = re.compile(r"^var_(\w+)$")


def _collect_field_aliases_round(
    nodes: tuple[Node, ...] | list[Node],
    view_aliases: dict[str, tuple[str, list[str]]],
    array_arg_labels: set[str],
    conflicted: set[tuple[str, str]],
    struct_arg_types: dict[str, Any] | None = None,
    struct_local_types: dict[str, Any] | None = None,
    synthetic_out: dict[str, tuple[str, tuple[str, ...]]] | None = None,
) -> tuple[
    dict[str, tuple[str, str]],
    dict[tuple[str, str], tuple[str, list[str]]],
    dict[str, tuple[str, list[str]]],
    set[tuple[str, str]],
]:
    """One collection round of ``_collect_field_array_aliases`` with the
    given conflict blacklist; returns (field_ptrs, backing, load_aliases,
    new_conflicts)."""
    from warp._src.codegen import Struct  # noqa: PLC0415
    from warp._src.codegen_metal import _is_array_arg_type  # noqa: PLC0415

    field_ptrs: dict[str, tuple[str, str]] = {}
    backing: dict[tuple[str, str], tuple[str, list[str]]] = {}
    load_aliases: dict[str, tuple[str, list[str]]] = {}
    # ``var_X = var_Y;`` copy edges, Y -> {X}. Struct return values
    # come back from the inliner as whole-struct copies, and the
    # per-field copy expansion downstream skips array fields — so
    # array-field backings must propagate along these edges.
    copy_edges: dict[str, set[str]] = {}
    # ``x = wp.where(c, a, b)`` on struct locals, x -> (a, b). Scalar
    # fields expand to per-field ternaries downstream; array fields
    # carry over only when BOTH branches agree on the backing.
    where_edges: dict[str, tuple[str, str]] = {}
    new_conflicts: set[tuple[str, str]] = set()

    # ---- Struct-ARG rooting state (see the caller's docstring) ---------
    # Value labels holding a struct rooted at a struct-typed kernel arg:
    # label -> (root_arg_label, field_path, Struct type at that path).
    struct_paths: dict[str, tuple[str, tuple[str, ...], Any]] = {
        label: (label, (), stype) for label, stype in (struct_arg_types or {}).items()
    }
    # Pointer labels pointing at an arg-rooted struct (``&(var_S.f)`` /
    # ``&(var_P->f)`` chains through STRUCT-kind fields).
    ptr_paths: dict[str, tuple[str, tuple[str, ...], Any]] = {}
    # Constructor propagation: (struct_label, field) of a ctor result whose
    # positional arg was an arg-rooted struct value.
    field_value_paths: dict[tuple[str, str], tuple[str, tuple[str, ...], Any]] = {}
    # Same, but the ctor arg was a plain struct local with its own array
    # backings: loading ``&(var_D.f)`` adds a copy edge from the source.
    field_struct_sources: dict[tuple[str, str], str] = {}
    # Pointers to ctor fields with a plain-struct-local source.
    ptr_sources: dict[str, str] = {}
    struct_locals = struct_local_types or {}

    def _field_type(stype, fname: str):
        v = getattr(stype, "vars", {}).get(fname)
        return None if v is None else v.type

    def _bind(key: tuple[str, str], b: tuple[str, list[str]]) -> bool:
        prev = backing.get(key)
        if prev is None:
            backing[key] = (b[0], list(b[1]))
            return True
        if prev[0] != b[0] or list(prev[1]) != list(b[1]):
            if key in new_conflicts:
                return False
            new_conflicts.add(key)
            return True
        return False

    def _seed_arg_field(key: tuple[str, str], owner: tuple[str, tuple[str, ...], Any], ptr_label: str) -> bool:
        """Handle a field addr on an arg-rooted struct: seed array-field
        backings with a synthetic ``<arg>__<path>`` name; extend the path
        for STRUCT-kind fields."""
        changed = False
        root, path, stype = owner
        ftype = _field_type(stype, key[1])
        if ftype is None:
            return False
        if _is_array_arg_type(ftype):
            if key not in conflicted:
                syn = "__".join((root, *path, key[1]))
                if synthetic_out is not None:
                    synthetic_out[syn] = (root, (*path, key[1]))
                changed |= _bind(key, (syn, []))
        elif isinstance(ftype, Struct):
            new_owner = (root, (*path, key[1]), ftype)
            if ptr_paths.get(ptr_label) != new_owner:
                ptr_paths[ptr_label] = new_owner
                changed = True
        return changed

    def walk(ns: tuple[Node, ...] | list[Node]) -> bool:
        changed = False
        for n in ns:
            if isinstance(n, Assign) and isinstance(n.expr, AddrOf) and n.expr.inner_kind == "field_dot":
                key = (n.expr.inner_target, n.expr.inner_field or "")
                if field_ptrs.get(n.lhs) != key:
                    field_ptrs[n.lhs] = key
                    changed = True
                owner = struct_paths.get(key[0])
                if owner is not None:
                    changed |= _seed_arg_field(key, owner, n.lhs)
                else:
                    fvp = field_value_paths.get(key)
                    if fvp is not None and ptr_paths.get(n.lhs) != fvp:
                        ptr_paths[n.lhs] = fvp
                        changed = True
                    src = field_struct_sources.get(key)
                    if src is not None and ptr_sources.get(n.lhs) != src:
                        ptr_sources[n.lhs] = src
                        changed = True
            elif (
                isinstance(n, Assign)
                and isinstance(n.expr, AddrOf)
                and n.expr.inner_kind == "field_arrow"
                and n.expr.inner_target in ptr_paths
                and n.expr.inner_field != "shape"
            ):
                # Nested chain through an arg-rooted struct pointer:
                # ``var_P = &(var_s.inner); var_Q = &(var_P->vals);``.
                key = (n.expr.inner_target, n.expr.inner_field or "")
                if field_ptrs.get(n.lhs) != key:
                    field_ptrs[n.lhs] = key
                    changed = True
                changed |= _seed_arg_field(key, ptr_paths[key[0]], n.lhs)
            elif (
                isinstance(n, Assign)
                and isinstance(n.expr, AddrOf)
                and n.expr.inner_kind == "field_arrow"
                and n.expr.inner_target in ptr_sources
                and n.expr.inner_field != "shape"
            ):
                # Same nested chain, but the pointer targets a PLAIN struct
                # local rather than an arg-rooted one — i.e. a constructor
                # result that carries its own array-field backings:
                #
                #   var_C = Inner(<array alias>, ...)   # ctor binds the field
                #   var_D = Outer(..., var_C)           # field_struct_sources
                #   var_R = &(var_D.eval_arg)           # -> ptr_sources
                #   var_S = &(var_R->dof_values)        # <-- here
                #
                # ``field_dot`` already resolves against ``ptr_sources``; the
                # arrow form did not, so warp.fem's ``cell_field_eval_arg``
                # (which rebuilds an EvalArg from a struct arg's array field
                # and nests it) left the array unresolvable and the address
                # line raised. Re-key onto the SOURCE struct label so the
                # backing the ctor bound is the one we look up.
                src_struct = ptr_sources[n.expr.inner_target]
                key = (src_struct, n.expr.inner_field or "")
                if field_ptrs.get(n.lhs) != key:
                    field_ptrs[n.lhs] = key
                    changed = True
                # Struct-kind fields chain onward exactly as in ``field_dot``.
                fvp = field_value_paths.get(key)
                if fvp is not None and ptr_paths.get(n.lhs) != fvp:
                    ptr_paths[n.lhs] = fvp
                    changed = True
                nested_src = field_struct_sources.get(key)
                if nested_src is not None and ptr_sources.get(n.lhs) != nested_src:
                    ptr_sources[n.lhs] = nested_src
                    changed = True
            elif isinstance(n, VoidCall) and n.op == "store" and len(n.args) == 2:
                p = _strip_var_prefix(n.args[0].strip())
                s = _strip_var_prefix(n.args[1].strip())
                if p is not None and p in field_ptrs and s is not None:
                    key = field_ptrs[p]
                    if key in conflicted:
                        continue
                    if s in array_arg_labels:
                        b: tuple[str, list[str]] | None = (s, [])
                    else:
                        b = view_aliases.get(s) or load_aliases.get(s)
                    if b is not None:
                        changed |= _bind(key, b)
            elif (
                isinstance(n, Assign)
                and isinstance(n.expr, Builtin)
                and n.expr.name == "load"
                and len(n.expr.args) == 1
            ):
                p = _strip_var_prefix(n.expr.args[0].strip())
                if p is not None and p in field_ptrs:
                    key = field_ptrs[p]
                    if key in backing and key not in conflicted and n.lhs not in load_aliases:
                        load_aliases[n.lhs] = backing[key]
                        changed = True
                if p is not None:
                    # Whole-struct load of an arg-rooted STRUCT-kind field:
                    # the loaded value is itself arg-rooted.
                    if p in ptr_paths and n.lhs not in struct_paths:
                        struct_paths[n.lhs] = ptr_paths[p]
                        changed = True
                    src = ptr_sources.get(p)
                    if src is not None and n.lhs not in copy_edges.setdefault(src, set()):
                        copy_edges[src].add(n.lhs)
                        changed = True
            elif (
                isinstance(n, Assign)
                and isinstance(n.expr, Builtin)
                and n.expr.name == "copy"
                and len(n.expr.args) == 1
            ):
                # ``var_X = wp::copy(var_Y);`` — Warp emits this for
                # whole-struct assignments (``inner = s.inner``). Treat it
                # as a copy edge so arg-rooted paths and array-field
                # backings propagate.
                src = _strip_var_prefix(n.expr.args[0].strip())
                if src is not None and n.lhs not in copy_edges.setdefault(src, set()):
                    copy_edges[src].add(n.lhs)
                    changed = True
            elif isinstance(n, Assign) and isinstance(n.expr, UserCall) and n.lhs in struct_locals:
                # Struct constructor call ``var_D = Name_<hash>(a, b, ...)``
                # — positional args map to fields in declaration order.
                # Array- and struct-typed ctor args propagate backings /
                # arg-rooted paths into the result's fields (the flat-side
                # per-field ctor expansion skips array fields).
                stype = struct_locals[n.lhs]
                if n.expr.name in (getattr(stype, "native_name", ""), getattr(stype, "key", "")):
                    svars = getattr(stype, "vars", {})
                    if len(n.expr.args) == len(svars):
                        for (fname, fvar), a in zip(svars.items(), n.expr.args, strict=True):
                            al = _strip_var_prefix(a.strip())
                            if al is None:
                                continue
                            keyf = (n.lhs, fname)
                            ftype = fvar.type
                            if _is_array_arg_type(ftype):
                                if keyf in conflicted:
                                    continue
                                if al in array_arg_labels:
                                    fb: tuple[str, list[str]] | None = (al, [])
                                else:
                                    fb = view_aliases.get(al) or load_aliases.get(al)
                                if fb is not None:
                                    changed |= _bind(keyf, fb)
                            elif isinstance(ftype, Struct):
                                sp = struct_paths.get(al)
                                if sp is not None:
                                    if field_value_paths.get(keyf) != sp:
                                        field_value_paths[keyf] = sp
                                        changed = True
                                elif field_struct_sources.get(keyf) != al:
                                    field_struct_sources[keyf] = al
                                    changed = True
            elif (
                isinstance(n, Assign)
                and isinstance(n.expr, Builtin)
                and n.expr.name == "where"
                and len(n.expr.args) == 3
            ):
                wa = _strip_var_prefix(n.expr.args[1].strip())
                wb = _strip_var_prefix(n.expr.args[2].strip())
                if wa is not None and wb is not None and n.lhs not in load_aliases:
                    # Array phi ``arr = wp.where(c, a, b)`` — what an
                    # ``if``/``elif`` that binds an array local in each
                    # branch lowers to (mujoco_warp's multiccd picks the
                    # mesh arrays of geom1 or geom2). When both branches
                    # name the same storage the choice is moot and the
                    # result aliases it; different arrays stay unresolved
                    # (a clear error downstream).
                    ba = (wa, []) if wa in array_arg_labels else view_aliases.get(wa) or load_aliases.get(wa)
                    bb = (wb, []) if wb in array_arg_labels else view_aliases.get(wb) or load_aliases.get(wb)
                    if ba is not None and bb is not None and ba[0] == bb[0] and list(ba[1]) == list(bb[1]):
                        load_aliases[n.lhs] = (ba[0], list(ba[1]))
                        changed = True
                if wa is not None and wb is not None and n.lhs not in where_edges:
                    where_edges[n.lhs] = (wa, wb)
                    changed = True
            elif isinstance(n, Assign) and not isinstance(n.expr, (AddrOf, Builtin)):
                m_copy = _COPY_RHS_PAT.match(n.expr.raw.strip())
                if m_copy:
                    src = m_copy.group(1)
                    if n.lhs not in copy_edges.setdefault(src, set()):
                        copy_edges[src].add(n.lhs)
                        changed = True
            if isinstance(n, (If, For, While, _DoWhileZero)):
                changed |= walk(n.body)
        return changed

    while True:
        while walk(nodes):
            pass
        # Propagate field backings along struct-copy edges. Only keys
        # whose struct label has outgoing copies matter; non-struct
        # copy edges are inert (no field key ever names them).
        prop_changed = False
        for (s, f), b in list(backing.items()):
            for dst in copy_edges.get(s, ()):
                key2 = (dst, f)
                if key2 not in conflicted and key2 not in new_conflicts and backing.get(key2) != (b[0], list(b[1])):
                    prop_changed |= _bind(key2, b)
        # Propagate arg-rooted struct paths (and ctor field sources) along
        # copy edges so ``inner = s.inner`` / struct-returning helpers keep
        # their rooting; non-struct edges are inert.
        for label, sp in list(struct_paths.items()):
            for dst in copy_edges.get(label, ()):
                if dst not in struct_paths:
                    struct_paths[dst] = sp
                    prop_changed = True
        for (s, f), sp in list(field_value_paths.items()):
            for dst in copy_edges.get(s, ()):
                if (dst, f) not in field_value_paths:
                    field_value_paths[(dst, f)] = sp
                    prop_changed = True
        for (s, f), src in list(field_struct_sources.items()):
            for dst in copy_edges.get(s, ()):
                if (dst, f) not in field_struct_sources:
                    field_struct_sources[(dst, f)] = src
                    prop_changed = True
        # Where edges: bind fields whose branches agree. A branch with
        # NO recorded backing is a default-constructed struct (native's
        # null ``array_t`` — dereferencing it when selected is UB there
        # too), so a single-sided backing carries over; two DIFFERENT
        # backings stay unresolved (falls through to the clear error).
        fields_by_struct: dict[str, list[str]] = {}
        for s, f in backing:
            fields_by_struct.setdefault(s, []).append(f)
        for dst, (wa, wb) in where_edges.items():
            for f in {*fields_by_struct.get(wa, ()), *fields_by_struct.get(wb, ())}:
                ba = backing.get((wa, f))
                bb = backing.get((wb, f))
                if ba is not None and bb is not None and ba != bb:
                    continue
                chosen = ba if ba is not None else bb
                if chosen is None:
                    continue
                key2 = (dst, f)
                if key2 not in conflicted and key2 not in new_conflicts and backing.get(key2) != chosen:
                    prop_changed |= _bind(key2, chosen)
        if not prop_changed:
            break
    return field_ptrs, backing, load_aliases, new_conflicts


def _collect_view_shape_aliases(
    nodes: tuple[Node, ...] | list[Node],
    view_aliases: dict[str, tuple[str, list[str]]],
    ptr_shift: dict[str, tuple[str, int]],
    val_shift: dict[str, tuple[str, int]],
) -> None:
    """Record ``&(var_V.shape)`` pointers (and their ``wp::load`` values)
    taken on a folded view — ``label -> (base_arr, n_lead_dims)``."""
    for n in nodes:
        if isinstance(n, Assign):
            if isinstance(n.expr, AddrOf) and n.expr.inner_kind == "shape" and n.expr.inner_target in view_aliases:
                arr_name, lead_idx_labels = view_aliases[n.expr.inner_target]
                ptr_shift[n.lhs] = (arr_name, len(lead_idx_labels))
            elif isinstance(n.expr, Builtin) and n.expr.name == "load" and n.expr.args:
                src = _strip_var_prefix(n.expr.args[0])
                if src is not None and src in ptr_shift:
                    val_shift[n.lhs] = ptr_shift[src]
        if isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_view_shape_aliases(n.body, view_aliases, ptr_shift, val_shift)


def _collect_field_ptr_shape_aliases(
    nodes: tuple[Node, ...] | list[Node],
    field_ptr_backing: dict[str, tuple[str, list[str]]],
    ptr_shift: dict[str, tuple[str, int]],
    val_shift: dict[str, tuple[str, int]],
) -> None:
    """``&(var_P->shape)`` + load where ``P`` is a backed array-field ptr.

    Records the shape-pointer and shape-value locals with the backing
    array name and the number of folded lead dims, mirroring
    ``_collect_view_shape_aliases`` so the same extract-shift rewrite
    applies.
    """
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, AddrOf):
            if (
                n.expr.inner_kind == "field_arrow"
                and n.expr.inner_field == "shape"
                and n.expr.inner_target in field_ptr_backing
            ):
                arr_name, leads = field_ptr_backing[n.expr.inner_target]
                ptr_shift[n.lhs] = (arr_name, len(leads))
        elif isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "load" and len(n.expr.args) == 1:
            src = _strip_var_prefix(n.expr.args[0].strip())
            if src is not None and src in ptr_shift:
                val_shift[n.lhs] = ptr_shift[src]
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_field_ptr_shape_aliases(n.body, field_ptr_backing, ptr_shift, val_shift)


# A folded view handed to a ``@wp.func_native`` snippet (the expression built
# by ``codegen_metal._native_array_view_expr``).
_NATIVE_VIEW_EXPR_PAT = re.compile(
    r"wp_native_array<(?P<elem>[^<>]*)>::make\(\s*reinterpret_cast<ulong>\(\s*var_(?P<lbl>\w+)\s*\)\s*,"
    r"\s*(?P<nd>[1-4])\s*(?P<dims>(?:,\s*(?:0|\(int\)\w+_shape\[\d\])\s*){4})\)"
)


def _rewrite_native_views(raw: str, view_aliases: dict[str, tuple[str, list[str]]]) -> str:
    """Address a view of a kernel array inside a native-snippet call.

    ``row = a[w]`` (or an array field of a struct argument) is only an alias
    of its base array; the snippet gets the base's device address plus the
    offset of the leading indices, and the trailing dims of its shape.
    """

    def sub(m: re.Match) -> str:
        alias = view_aliases.get(m.group("lbl"))
        if alias is None:
            return m.group(0)
        base, lead = alias
        elem, nd, n_lead = m.group("elem"), int(m.group("nd")), len(lead)
        offset = "0"
        for k, lbl in enumerate(lead):
            term = f"(long)wp_wrap_index(var_{lbl}, {base}_shape[{k}])"
            offset = term if k == 0 else f"({offset} * (long){base}_shape[{k}] + {term})"
        for k in range(n_lead, n_lead + nd):
            if n_lead:
                offset = f"{offset} * (long){base}_shape[{k}]"
        addr = f"reinterpret_cast<ulong>(var_{base})"
        if n_lead:
            addr += f" + (ulong)({offset}) * sizeof({elem})"
        dims = ", ".join(f"(int){base}_shape[{n_lead + d}]" if d < nd else "0" for d in range(4))
        return f"wp_native_array<{elem}>::make({addr}, {nd}, {dims})"

    return _NATIVE_VIEW_EXPR_PAT.sub(sub, raw)


def _apply_view_rewrites(
    nodes: tuple[Node, ...] | list[Node],
    slice_aliases: dict[str, str],
    view_aliases: dict[str, tuple[str, list[str]]],
    shape_val_shift: dict[str, tuple[str, int]] | None = None,
    backed_field_ptrs: set[str] | None = None,
    field_load_aliases: set[str] | None = None,
    field_ptr_backing: dict[str, tuple[str, list[str]]] | None = None,
) -> list[Node]:
    shape_val_shift = shape_val_shift or {}
    backed_field_ptrs = backed_field_ptrs or set()
    field_load_aliases = field_load_aliases or set()
    field_ptr_backing = field_ptr_backing or {}
    out: list[Node] = []
    for n in nodes:
        # 1. Drop slice_t / view definitions we resolved as aliases.
        if (
            isinstance(n, Assign)
            and n.lhs in slice_aliases
            and isinstance(n.expr, Builtin)
            and n.expr.name == "slice_t"
        ):
            continue
        if isinstance(n, Assign) and n.lhs in view_aliases and isinstance(n.expr, Builtin) and n.expr.name == "view":
            continue
        # 1b. Drop the resolved struct-array-field plumbing (see
        # ``_collect_field_array_aliases``): the ``&(s.field)`` ptr line,
        # the backing ``wp::store``, and the ``wp::load`` that the alias
        # replaces. All array accesses through the load target rewrite via
        # ``view_aliases`` below.
        if isinstance(n, Assign) and isinstance(n.expr, AddrOf) and n.lhs in backed_field_ptrs:
            continue
        # ``&(var_P->shape)`` where ``P`` is a backed array-field ptr —
        # repoint at the backing array; the flat-side shape-alias pass
        # then treats it like a direct arg shape access, and the extract
        # branch below shifts the dim index by the folded lead count.
        if (
            isinstance(n, Assign)
            and isinstance(n.expr, AddrOf)
            and n.expr.inner_kind == "field_arrow"
            and n.expr.inner_field == "shape"
            and n.expr.inner_target in field_ptr_backing
        ):
            arr_name, _leads = field_ptr_backing[n.expr.inner_target]
            indent = _leading_indent(n.raw)
            new_expr_raw = f"&(var_{arr_name}.shape)"
            out.append(
                Assign(
                    raw=f"{indent}var_{n.lhs} = {new_expr_raw};",
                    lhs=n.lhs,
                    expr=AddrOf(raw=new_expr_raw, inner_kind="shape", inner_target=arr_name, inner_field=None),
                )
            )
            continue
        if isinstance(n, VoidCall) and n.op == "store" and len(n.args) == 2:
            p = _strip_var_prefix(n.args[0].strip())
            if p is not None and p in backed_field_ptrs:
                continue
        if (
            isinstance(n, Assign)
            and n.lhs in field_load_aliases
            and isinstance(n.expr, Builtin)
            and n.expr.name in ("load", "where")
        ):
            # ``where``: an array phi whose branches share one backing.
            continue

        # 2. Rewrite address / array_store / atomic_* on a view.
        # ``&(var_V.shape)`` — repoint at the base array; the flat-side
        # shape-alias pass then treats it like a direct arg shape access.
        if isinstance(n, Assign) and isinstance(n.expr, AddrOf) and n.expr.inner_kind == "shape":
            if n.expr.inner_target in view_aliases:
                arr_name, _lead = view_aliases[n.expr.inner_target]
                indent = _leading_indent(n.raw)
                new_expr_raw = f"&(var_{arr_name}.shape)"
                new_raw = f"{indent}var_{n.lhs} = {new_expr_raw};"
                out.append(
                    Assign(
                        raw=new_raw,
                        lhs=n.lhs,
                        expr=AddrOf(raw=new_expr_raw, inner_kind="shape", inner_target=arr_name, inner_field=None),
                    )
                )
                continue
        # ``wp::extract(shape_val, k)`` where the shape came from a view —
        # dim k of the view is dim k + n_lead of the base array.
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "extract" and len(n.expr.args) == 2:
            src = _strip_var_prefix(n.expr.args[0])
            if src is not None and src in shape_val_shift:
                _arr_name, n_lead = shape_val_shift[src]
                if n_lead:
                    idx = n.expr.args[1].strip()
                    indent = _leading_indent(n.raw)
                    new_expr_raw = f"wp::extract(var_{src}, {idx} + {n_lead})"
                    new_raw = f"{indent}var_{n.lhs} = {new_expr_raw};"
                    out.append(
                        Assign(
                            raw=new_raw,
                            lhs=n.lhs,
                            expr=Builtin(raw=new_expr_raw, name="extract", args=(f"var_{src}", f"{idx} + {n_lead}")),
                        )
                    )
                    continue
        # Array truthiness on a resolved alias: ``not s.arr`` lowers to
        # ``wp::unot(var_A)`` and the phi after ``if s.arr:`` / ``else`` to
        # ``wp::where(var_A, x, y)``, where ``A`` is the field load (or a
        # whole-array copy of it). Name the backing array so the flat-side
        # array-truth lowering tests its packed shape; the load itself is
        # dropped above, so the alias would otherwise dangle.
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name in ("unot", "where") and n.expr.args:
            truth_l = _strip_var_prefix(n.expr.args[0].strip())
            if truth_l is not None and truth_l in view_aliases and not view_aliases[truth_l][1]:
                truth_args = (f"var_{view_aliases[truth_l][0]}", *n.expr.args[1:])
                indent = _leading_indent(n.raw)
                new_expr_raw = f"wp::{n.expr.name}({', '.join(truth_args)})"
                out.append(
                    Assign(
                        raw=f"{indent}var_{n.lhs} = {new_expr_raw};",
                        lhs=n.lhs,
                        expr=Builtin(raw=new_expr_raw, name=n.expr.name, args=truth_args),
                    )
                )
                continue
        # ``wp::lower_bound(arr, ...)`` on a resolved alias (struct-arg
        # array field / backed field load) — substitute the backing array
        # name; the flat-side translator appends the shape bounds. Only
        # zero-lead backings apply (a sliced view would need an offset the
        # helper signature can't express).
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "lower_bound" and n.expr.args:
            lb_arr_l = _strip_var_prefix(n.expr.args[0])
            if lb_arr_l is not None and lb_arr_l in view_aliases and not view_aliases[lb_arr_l][1]:
                lb_arr_name = view_aliases[lb_arr_l][0]
                lb_args = (f"var_{lb_arr_name}", *n.expr.args[1:])
                indent = _leading_indent(n.raw)
                new_expr_raw = f"wp::lower_bound({', '.join(lb_args)})"
                out.append(
                    Assign(
                        raw=f"{indent}var_{n.lhs} = {new_expr_raw};",
                        lhs=n.lhs,
                        expr=Builtin(raw=new_expr_raw, name="lower_bound", args=lb_args),
                    )
                )
                continue
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "address":
            view_arr_l = _strip_var_prefix(n.expr.args[0]) if n.expr.args else None
            if view_arr_l is not None and view_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[view_arr_l]
                tail = list(n.expr.args[1:])
                all_indices = [f"var_{l}" for l in lead_idx_labels] + tail
                indent = _leading_indent(n.raw)
                new_raw = f"{indent}var_{n.lhs} = wp::address(var_{arr_name}, {', '.join(all_indices)});"
                out.append(
                    Assign(
                        raw=new_raw,
                        lhs=n.lhs,
                        expr=Builtin(
                            raw=new_raw.strip().rstrip(";").split("=", 1)[1].strip(),
                            name="address",
                            args=(f"var_{arr_name}", *all_indices),
                        ),
                    )
                )
                continue

        # ``wp::adj_view`` is an empty function for every arity upstream (see
        # ``warp/native/array.h``) — a view aliases its base array's storage, so
        # there is no gradient to move. The accesses *through* the view are what
        # carry it, and the rewrite below repoints those at the base array's
        # grad buffer. Dropping is therefore exact, not an approximation.
        if isinstance(n, VoidCall) and n.op == "adj_view":
            continue

        # ``wp::adj_address`` / ``wp::adj_array_store`` / ``wp::adj_atomic_add``
        # (and the tile equivalents) on a resolved alias. A zero-lead backing —
        # a ``wp.array`` field of a struct kernel arg, where the synthetic array
        # *is* the field — only needs the array name swapped. A sliced view
        # (``qp_result = local_result[qp_eval_index]``, which warp.fem's
        # ``dispatch_linear_kernel_fn`` builds) additionally needs the view's
        # leading indices spliced into the index list, exactly as the forward
        # ``wp::address`` rewrite above does. The adjoint index list has to grow
        # in step: the flat emitter derives ``ndim`` from the total arity, so
        # inserting on only one side would silently shift which arguments it
        # reads as indices. The adjoint slots themselves are never read (a slice
        # index is an integer), but they are named honestly.
        if isinstance(n, VoidCall) and n.op in _ADJ_ARRAY_VIEW_OPS:
            adj_arr_l = _strip_var_prefix(n.args[0]) if n.args else None
            if adj_arr_l is not None and adj_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[adj_arr_l]
                extras = _ADJ_ARRAY_VIEW_EXTRAS.get(n.op)
                if not lead_idx_labels:
                    new_args = (f"var_{arr_name}", *n.args[1:])
                elif extras is None:
                    # Unknown argument layout — leave it for the flat emitter to
                    # reject by name rather than guess where the indices sit.
                    out.append(n)
                    continue
                else:
                    n_prim_extra, n_adj_extra = extras
                    ndim2 = len(n.args) - 2 - n_prim_extra - n_adj_extra
                    if ndim2 < 0 or ndim2 % 2 != 0:
                        out.append(n)
                        continue
                    ndim = ndim2 // 2
                    prim_end = 1 + ndim + n_prim_extra
                    adj_idx_start = prim_end + 1
                    lead_prim = [f"var_{lbl}" for lbl in lead_idx_labels]
                    lead_adj = [f"adj_{lbl}" for lbl in lead_idx_labels]
                    new_args = (
                        f"var_{arr_name}",
                        *lead_prim,
                        *n.args[1:prim_end],
                        f"adj_{arr_name}",
                        *lead_adj,
                        *n.args[adj_idx_start:],
                    )
                indent = _leading_indent(n.raw)
                new_raw = f"{indent}wp::{n.op}({', '.join(new_args)});"
                out.append(VoidCall(raw=new_raw, op=n.op, args=new_args, extra=n.extra))
                continue

        if isinstance(n, VoidCall) and n.op == "array_store":
            view_arr_l = _strip_var_prefix(n.args[0]) if n.args else None
            if view_arr_l is not None and view_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[view_arr_l]
                tail = list(n.args[1:])
                lead = [f"var_{l}" for l in lead_idx_labels]
                indent = _leading_indent(n.raw)
                new_args = (f"var_{arr_name}", *lead, *tail)
                new_raw = f"{indent}wp::array_store({', '.join(new_args)});"
                out.append(VoidCall(raw=new_raw, op="array_store", args=new_args, extra=n.extra))
                continue

        # ``wp::tile_load<dt, bc, al, R[, C]>(view, off_0[, off_1])`` with a
        # view of a higher-rank kernel arg. Rewrite to substitute the
        # underlying array name and prepend the leading slice indices —
        # downstream the ``wp::tile_load`` intrinsic regex computes the
        # flat ``base`` offset and ``row_stride`` from the array's shape.
        if (
            isinstance(n, Assign)
            and isinstance(n.expr, Builtin)
            and n.expr.name in ("tile_load", "tile_load_indexed", "tile_atomic_add")
        ):
            view_arr_l = _strip_var_prefix(n.expr.args[0]) if n.expr.args else None
            if view_arr_l is not None and view_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[view_arr_l]
                tail = list(n.expr.args[1:])
                lead = [f"var_{l}" for l in lead_idx_labels]
                new_args = (f"var_{arr_name}", *lead, *tail)
                # ``tile_load_indexed(view, indices, axis, off...)`` takes the
                # same rewrite: the lowering in ``codegen_metal_tiles`` reads
                # the leading slice indices off the front, like tile_load.
                op = n.expr.name
                tpl_match = re.search(rf"wp::{op}\s*(<[^()]*>)", n.expr.raw)
                tpl = tpl_match.group(1) if tpl_match else ""
                indent = _leading_indent(n.raw)
                new_raw = f"{indent}var_{n.lhs} = wp::{op}{tpl}({', '.join(new_args)});"
                out.append(
                    Assign(
                        raw=new_raw,
                        lhs=n.lhs,
                        expr=Builtin(
                            raw=f"wp::{op}{tpl}({', '.join(new_args)})",
                            name=op,
                            args=new_args,
                        ),
                    )
                )
                continue

        # ``wp::tile_store<dt, bc, al>(view, off_0[, off_1], tile)`` — same
        # treatment as tile_load above, but the tile arg sits at the end
        # so we prepend leading indices before it.
        if isinstance(n, VoidCall) and n.op == "tile_store":
            view_arr_l = _strip_var_prefix(n.args[0]) if n.args else None
            if view_arr_l is not None and view_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[view_arr_l]
                tail = list(n.args[1:])
                lead = [f"var_{l}" for l in lead_idx_labels]
                new_args = (f"var_{arr_name}", *lead, *tail)
                tpl_match = re.search(r"wp::tile_store\s*(<[^()]*>)", n.raw)
                tpl = tpl_match.group(1) if tpl_match else ""
                indent = _leading_indent(n.raw)
                new_raw = f"{indent}wp::tile_store{tpl}({', '.join(new_args)});"
                out.append(VoidCall(raw=new_raw, op="tile_store", args=new_args, extra=n.extra))
                continue

        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name in _ATOMIC_VIEW_OPS:
            view_arr_l = _strip_var_prefix(n.expr.args[0]) if n.expr.args else None
            if view_arr_l is not None and view_arr_l in view_aliases:
                arr_name, lead_idx_labels = view_aliases[view_arr_l]
                tail_idx = n.expr.args[1].strip()
                # Everything after the index is a value operand: one for
                # add/sub/min/max/exch, two for cas (compare, value).
                vals = [a.strip() for a in n.expr.args[2:]]
                all_idx = [f"var_{l}" for l in lead_idx_labels] + [tail_idx]
                # Build a flat index without outer parens (the atomic
                # intrinsic regex in codegen_metal disallows them in the
                # index slot).
                if len(all_idx) == 1:
                    flat_idx = all_idx[0]
                else:
                    terms: list[str] = []
                    for k, idx in enumerate(all_idx):
                        if k == len(all_idx) - 1:
                            terms.append(idx)
                        else:
                            stride = " * ".join(f"{arr_name}_shape[{j}]" for j in range(k + 1, len(all_idx)))
                            terms.append(f"{idx} * {stride}")
                    flat_idx = " + ".join(terms)
                indent = _leading_indent(n.raw)
                new_args = (f"var_{arr_name}", flat_idx, *vals)
                new_call = f"wp::{n.expr.name}({', '.join(new_args)})"
                out.append(
                    Assign(
                        raw=f"{indent}var_{n.lhs} = {new_call};",
                        lhs=n.lhs,
                        expr=Builtin(raw=new_call, name=n.expr.name, args=new_args),
                    )
                )
                continue

        if isinstance(n, _RawLine) and "wp_native_array<" in n.raw:
            out.append(_RawLine(raw=_rewrite_native_views(n.raw, view_aliases)))
            continue

        # 3. Recurse into structured bodies.
        if isinstance(n, If):
            # ``if s.arr:`` on a resolved alias: name the backing array (see
            # the truthiness rewrite above).
            cond, raw_open = n.cond, n.raw_open
            m_truth = re.fullmatch(r"\s*(!?)\s*\(?\s*var_(\w+)\s*\)?\s*", cond)
            if m_truth and m_truth.group(2) in view_aliases and not view_aliases[m_truth.group(2)][1]:
                cond = f"{m_truth.group(1)}var_{view_aliases[m_truth.group(2)][0]}"
                raw_open = f"{_leading_indent(n.raw_open)}if ({cond}) {{"
            out.append(
                If(
                    raw=n.raw,
                    cond=cond,
                    body=tuple(
                        _apply_view_rewrites(
                            n.body,
                            slice_aliases,
                            view_aliases,
                            shape_val_shift,
                            backed_field_ptrs,
                            field_load_aliases,
                            field_ptr_backing,
                        )
                    ),
                    raw_open=raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, For):
            out.append(
                For(
                    raw=n.raw,
                    iter_var=n.iter_var,
                    range_var=n.range_var,
                    start=n.start,
                    stop=n.stop,
                    body=tuple(
                        _apply_view_rewrites(
                            n.body,
                            slice_aliases,
                            view_aliases,
                            shape_val_shift,
                            backed_field_ptrs,
                            field_load_aliases,
                            field_ptr_backing,
                        )
                    ),
                    step=n.step,
                )
            )
            continue
        if isinstance(n, While):
            out.append(
                While(
                    raw=n.raw,
                    label_k=n.label_k,
                    body=tuple(
                        _apply_view_rewrites(
                            n.body,
                            slice_aliases,
                            view_aliases,
                            shape_val_shift,
                            backed_field_ptrs,
                            field_load_aliases,
                            field_ptr_backing,
                        )
                    ),
                )
            )
            continue
        if isinstance(n, _DoWhileZero):
            out.append(
                _DoWhileZero(
                    raw=n.raw,
                    body=tuple(
                        _apply_view_rewrites(
                            n.body,
                            slice_aliases,
                            view_aliases,
                            shape_val_shift,
                            backed_field_ptrs,
                            field_load_aliases,
                            field_ptr_backing,
                        )
                    ),
                )
            )
            continue

        out.append(n)
    return out


# ---------------------------------------------------------------------------
# Indexref-write fold (Phase 1.2b)
# ---------------------------------------------------------------------------
# Fold ``address(vec_arr, i, j) + indexref(addr, k) + store(ptr, val)`` into
# a synthetic ``wp::__metal_scalar_store__`` token that the body emitter in
# :mod:`warp._src.codegen_metal` recognises and lowers to a direct flat-
# offset subscript write. Used by kernels that mutate a single vec component
# of an output (``out[i, j][k] = val`` in user code).
#
# Output-equivalent to ``_preprocess_indexref_writes`` from the regex
# pipeline.


_STORE_OPS = ("store", "assign_inplace", "add_inplace", "sub_inplace", "mul_inplace", "div_inplace")
_ATOMIC_OPS = ("atomic_add", "atomic_sub", "atomic_min", "atomic_max")
# Atomics whose array operand may be a view alias or a struct-arg array
# field. ``atomic_cas`` carries two value operands (compare, value) rather
# than one, so the rewrite that substitutes the backing array keeps the
# whole trailing operand list instead of assuming a single value. The
# multi-dim fold below deliberately does NOT cover cas/exch: a multi-dim
# call falls through to the unsupported-intrinsic guard with a clear error
# rather than silently emitting an MSL call with the wrong arity.
_ATOMIC_VIEW_OPS = (*_ATOMIC_OPS, "atomic_cas", "atomic_exch", "atomic_and", "atomic_or", "atomic_xor")
# Scalar-only atomics folded from multi-dim to flat-index form, with the
# number of trailing value operands each carries.
_SCALAR_ATOMIC_VALUE_COUNTS = {"atomic_cas": 2, "atomic_exch": 1, "atomic_and": 1, "atomic_or": 1, "atomic_xor": 1}
# Reverse-mode counterparts that carry an array as their first argument, so
# they participate in the view/struct-field alias rewrite.
_ADJ_ARRAY_VIEW_OPS = (
    "adj_address",
    "adj_array_store",
    "adj_atomic_add",
    "adj_atomic_sub",
    "adj_tile_load",
    "adj_tile_store",
    "adj_tile_atomic_add",
)

# Argument layout of each of the above, as
# ``(primal args after the indices, adjoint args after the adjoint indices)``.
# The full shape is
# ``arr, idx.., <primal extras>, adj_arr, adj_idx.., <adjoint extras>``:
#
#   adj_address:     arr, i..,        adj_arr, adj_i.., adj_ret      -> (0, 1)
#   adj_array_store: arr, i.., value, adj_arr, adj_i.., adj_value    -> (1, 1)
#   adj_atomic_add:  arr, i.., value, adj_arr, adj_i.., adj_value, adj_ret -> (1, 2)
#
# Needed only to splice a sliced view's leading indices in at the right offset.
# The tile trio mirrors this layout with ``dest, off.., t`` in place of
# ``arr, i.., value`` (``warp/native/tile.h``):
#
#   adj_tile_load:       src,  off..,    adj_src,  adj_off.., adj_ret        -> (0, 1)
#   adj_tile_store:      dest, off.., t, adj_dest, adj_off.., adj_t          -> (1, 1)
#   adj_tile_atomic_add: dest, off.., t, adj_dest, adj_off.., adj_t, adj_ret -> (1, 2)
#
# The views folded here are integer-indexed only (``arr[i]``, see
# ``_collect_view_aliases``): the leading indices select a sub-array and the tile
# offsets address its trailing dims, exactly as the forward ``tile_load`` /
# ``tile_store`` rewrite in ``_apply_view_rewrites`` does (featherstone's
# ``wp.tile_store(H[idx], t)`` / ``wp.tile_load(J[idx], ...)`` under a tape).
_ADJ_ARRAY_VIEW_EXTRAS = {
    "adj_address": (0, 1),
    "adj_array_store": (1, 1),
    "adj_atomic_add": (1, 2),
    "adj_atomic_sub": (1, 2),
    "adj_tile_load": (0, 1),
    "adj_tile_store": (1, 1),
    "adj_tile_atomic_add": (1, 2),
}
_ATOMIC_TO_MSL = {
    "atomic_add": "atomic_fetch_add_explicit",
    "atomic_sub": "atomic_fetch_sub_explicit",
    # min/max go through the wp_atomic_* helpers in codegen_metal's
    # ``_MISC_MATH_HELPERS`` — MSL has no float atomic_fetch_min/max, so
    # the helper emulates via compare-exchange for float and dispatches
    # to the native fetch op for int/uint. The helpers accept (and
    # ignore) the trailing memory_order argument these raw lines pass.
    "atomic_min": "wp_atomic_min",
    "atomic_max": "wp_atomic_max",
    # Integer vectors only (Warp has no float bitwise atomics).
    "atomic_and": "atomic_fetch_and_explicit",
    "atomic_or": "atomic_fetch_or_explicit",
    "atomic_xor": "atomic_fetch_xor_explicit",
}
# Atomics Warp applies componentwise to vector / matrix arrays.
_COMPOSITE_ATOMIC_OPS = (*_ATOMIC_OPS, "atomic_and", "atomic_or", "atomic_xor")


def fold_multidim_atomics(
    nodes: list[Node],
    adj,
    vec_arr_info: dict[str, tuple[int, str]],
    mat_arr_info: dict[str, tuple[int, int, str]] | None = None,
    extra_array_labels: set[str] | frozenset[str] = frozenset(),
) -> list[Node]:
    """Flatten multi-dim ``wp::atomic_<op>(arr, i, j, ..., val)`` calls.

    Warp's IR for ``wp.atomic_add(arr2d, i, j, val)`` lowers to a 4-arg
    builtin call (one per index dim plus the value). The downstream
    intrinsic regex in ``codegen_metal`` only handles the 3-arg form
    (``arr, idx, val``); the 4+-arg form ends up as a malformed
    ``atomic_fetch_*_explicit`` call with too many args.

    Two cases:

      - **Scalar-dtype arr**: rewrite to 3-arg form
        ``wp::atomic_<op>(arr, flat_idx, val)`` where ``flat_idx`` is
        ``i * shape[1] * ... + j * shape[N-1] + ...``. The downstream
        regex then translates correctly.

      - **Vec-dtype arr**: MSL has no atomic on vector types, so we
        expand into N component-wise atomic ops emitted as raw
        ``atomic_fetch_<op>_explicit(&arr[idx*N + k], val[k], ...)``
        lines via :class:`_RawLine`. Each component's previous value goes
        to the matching component of the Assign's LHS, as on CPU / CUDA,
        whose composite atomics are componentwise too (each component is
        atomic on its own; the vector as a whole is not).

    Mat-dtype arrays expand the same way, one atomic per element.

    ``extra_array_labels`` names further bound arrays (the synthetic
    ``<arg>__<field>`` labels of struct-held array fields) that lower like
    kernel arguments.
    """
    arg_label_set = {a.label for a in adj.args} | set(extra_array_labels)
    return _apply_multidim_atomics(nodes, vec_arr_info, arg_label_set, mat_arr_info)


_MSL_NATIVE_MAT_N = (2, 3, 4)


def _vec_atomic_lines(
    indent: str,
    msl_name: str,
    arr_label: str,
    flat_idx: str,
    value: str,
    vec_n: int,
    lhs: str,
) -> list[_RawLine]:
    """Expand one vec-dtype atomic into ``vec_n`` scalar atomics.

    Component ``k`` of ``var_<lhs>`` receives the previous value of
    component ``k`` (``wp.atomic_*`` returns the old vector).
    """
    base = f"({flat_idx}) * {vec_n}"
    return [
        _RawLine(
            raw=(
                f"{indent}var_{lhs}[{k}] = "
                f"{msl_name}(&{arr_label}[{base} + {k}], {value}[{k}], memory_order_relaxed);"
            )
        )
        for k in range(vec_n)
    ]


def _mat_atomic_lines(
    indent: str,
    msl_name: str,
    arr_label: str,
    flat_idx: str,
    value: str,
    rows: int,
    cols: int,
    lhs: str,
) -> list[_RawLine]:
    """Expand one mat-dtype atomic into ``rows * cols`` scalar atomics.

    Array storage is row-major (element ``[r][c]`` of item ``i`` lives at
    ``i * rows * cols + r * cols + c``), matching the mat ``array_store``
    scatter in ``codegen_metal``. The *value* side depends on how the mat
    is represented in MSL: square native sizes are column-major matrices
    (so logical ``[r][c]`` is ``value[c][r]``), while every other shape is
    our row-major ``wp_matRxC_<scalar>`` struct (``value.c[r * cols + c]``).
    The previous value of each element goes to the same element of
    ``var_<lhs>`` (the old matrix ``wp.atomic_*`` returns).
    """
    native = rows == cols and rows in _MSL_NATIVE_MAT_N
    stride = rows * cols
    base = f"({flat_idx}) * {stride}"
    lines: list[_RawLine] = []
    for r in range(rows):
        for c in range(cols):
            elem = f"[{c}][{r}]" if native else f".c[{r * cols + c}]"
            lines.append(
                _RawLine(
                    raw=(
                        f"{indent}var_{lhs}{elem} = "
                        f"{msl_name}(&{arr_label}[{base} + {r * cols + c}], {value}{elem}, memory_order_relaxed);"
                    )
                )
            )
    return lines


def _apply_multidim_atomics(
    nodes: tuple[Node, ...] | list[Node],
    vec_arr_info: dict[str, tuple[int, str]],
    arg_label_set: set[str],
    mat_arr_info: dict[str, tuple[int, int, str]] | None = None,
) -> list[Node]:
    mat_arr_info = mat_arr_info or {}
    out: list[Node] = []
    for n in nodes:
        # 3-arg atomic on a vec-typed array: ``wp::atomic_<op>(arr, idx, vec_val)``.
        # MSL has no atomic op on vector types, so this must expand to N
        # per-component scalar atomics regardless of how many user-visible
        # dims the original call had. (Multi-dim calls reach this branch via
        # ``_apply_view_rewrites`` which already pre-flattens the index.)
        if (
            isinstance(n, Assign)
            and isinstance(n.expr, Builtin)
            and n.expr.name in _COMPOSITE_ATOMIC_OPS
            and len(n.expr.args) == 3
        ):
            arr_arg = n.expr.args[0]
            arr_label = _strip_var_prefix(arr_arg)
            if arr_label is not None and arr_label in arg_label_set and arr_label in vec_arr_info:
                vec_n, _ = vec_arr_info[arr_label]
                out.extend(
                    _vec_atomic_lines(
                        _leading_indent(n.raw),
                        _ATOMIC_TO_MSL[n.expr.name],
                        arr_label,
                        n.expr.args[1],
                        n.expr.args[2],
                        vec_n,
                        n.lhs,
                    )
                )
                continue
            # Same treatment for mat-dtype arrays — MSL has no atomic on
            # matrices either. warp.sparse's ``bsr_mm`` accumulates block
            # values this way (a wp.fem system matrix product).
            if (
                arr_label is not None
                and arr_label in arg_label_set
                and arr_label in mat_arr_info
                and n.expr.name in _ATOMIC_OPS
            ):
                rows, cols, _ = mat_arr_info[arr_label]
                out.extend(
                    _mat_atomic_lines(
                        _leading_indent(n.raw),
                        _ATOMIC_TO_MSL[n.expr.name],
                        arr_label,
                        n.expr.args[1],
                        n.expr.args[2],
                        rows,
                        cols,
                        n.lhs,
                    )
                )
                continue

        if (
            isinstance(n, Assign)
            and isinstance(n.expr, Builtin)
            and n.expr.name in _SCALAR_ATOMIC_VALUE_COUNTS
            and len(n.expr.args) > 2 + _SCALAR_ATOMIC_VALUE_COUNTS[n.expr.name]
        ):
            # Multi-dim ``wp::atomic_<cas|exch|and|or|xor>(arr, i, j, ..., vals)``
            # on a scalar array: collapse to the flat-index form the
            # intrinsic patterns lower.
            nvals = _SCALAR_ATOMIC_VALUE_COUNTS[n.expr.name]
            args = n.expr.args
            arr_label = _strip_var_prefix(args[0])
            if (
                arr_label is not None
                and arr_label in arg_label_set
                and arr_label not in vec_arr_info
                and arr_label not in mat_arr_info
            ):
                indices = list(args[1:-nvals])
                values = list(args[-nvals:])
                n_idx = len(indices)
                terms = []
                for k, idx in enumerate(indices):
                    if k == n_idx - 1:
                        terms.append(idx)
                    else:
                        stride = " * ".join(f"{arr_label}_shape[{j}]" for j in range(k + 1, n_idx))
                        terms.append(f"{idx} * {stride}")
                flat_idx = " + ".join(terms)
                call_args = ", ".join((f"var_{arr_label}", flat_idx, *values))
                out.append(
                    Assign(
                        raw=f"{_leading_indent(n.raw)}var_{n.lhs} = wp::{n.expr.name}({call_args});",
                        lhs=n.lhs,
                        expr=Builtin(
                            raw=f"wp::{n.expr.name}({call_args})",
                            name=n.expr.name,
                            args=(f"var_{arr_label}", flat_idx, *values),
                        ),
                    )
                )
                continue

        if (
            isinstance(n, Assign)
            and isinstance(n.expr, Builtin)
            and n.expr.name in _COMPOSITE_ATOMIC_OPS
            and len(n.expr.args) > 3
        ):
            args = n.expr.args
            arr_arg = args[0]
            arr_label = _strip_var_prefix(arr_arg)
            if (
                arr_label is None
                or arr_label not in arg_label_set
                or (n.expr.name not in _ATOMIC_OPS and arr_label not in vec_arr_info)
            ):
                out.append(n)
                continue
            indices = list(args[1:-1])
            value = args[-1]
            indent = _leading_indent(n.raw)

            # Build a flat index — same shape as ``_flat_index_expr`` in
            # codegen_metal, but this module doesn't import that one to
            # avoid a cycle. The ``arr_shape[k]`` references get rewritten
            # later by the ``__shapes_packed`` packer in
            # ``generate_msl_kernel``.
            n_idx = len(indices)
            if n_idx == 1:
                flat_idx = indices[0]
            else:
                terms: list[str] = []
                for k, idx in enumerate(indices):
                    if k == n_idx - 1:
                        terms.append(idx)
                    else:
                        stride = " * ".join(f"{arr_label}_shape[{j}]" for j in range(k + 1, n_idx))
                        terms.append(f"{idx} * {stride}")
                flat_idx = " + ".join(terms)

            if arr_label in vec_arr_info:
                vec_n, _ = vec_arr_info[arr_label]
                out.extend(
                    _vec_atomic_lines(indent, _ATOMIC_TO_MSL[n.expr.name], arr_label, flat_idx, value, vec_n, n.lhs)
                )
                continue

            if arr_label in mat_arr_info:
                rows, cols, _ = mat_arr_info[arr_label]
                out.extend(
                    _mat_atomic_lines(
                        indent, _ATOMIC_TO_MSL[n.expr.name], arr_label, flat_idx, value, rows, cols, n.lhs
                    )
                )
                continue

            # Scalar-dtype arr: collapse to 3-arg form. Downstream regex
            # turns it into the right ``atomic_fetch_*_explicit`` call.
            new_raw = f"{indent}var_{n.lhs} = wp::{n.expr.name}(var_{arr_label}, {flat_idx}, {value});"
            out.append(
                Assign(
                    raw=new_raw,
                    lhs=n.lhs,
                    expr=Builtin(
                        raw=f"wp::{n.expr.name}(var_{arr_label}, {flat_idx}, {value})",
                        name=n.expr.name,
                        args=(f"var_{arr_label}", flat_idx, value),
                    ),
                )
            )
            continue

        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(_apply_multidim_atomics(n.body, vec_arr_info, arg_label_set, mat_arr_info)),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, For):
            out.append(
                For(
                    raw=n.raw,
                    iter_var=n.iter_var,
                    range_var=n.range_var,
                    start=n.start,
                    stop=n.stop,
                    body=tuple(_apply_multidim_atomics(n.body, vec_arr_info, arg_label_set, mat_arr_info)),
                    step=n.step,
                )
            )
            continue
        if isinstance(n, While):
            out.append(
                While(
                    raw=n.raw,
                    label_k=n.label_k,
                    body=tuple(_apply_multidim_atomics(n.body, vec_arr_info, arg_label_set, mat_arr_info)),
                )
            )
            continue
        if isinstance(n, _DoWhileZero):
            out.append(
                _DoWhileZero(
                    raw=n.raw,
                    body=tuple(_apply_multidim_atomics(n.body, vec_arr_info, arg_label_set, mat_arr_info)),
                )
            )
            continue
        out.append(n)
    return out


def fold_indexref_writes(
    nodes: list[Node],
    adj,
    vec_arr_info: dict[str, tuple[int, str]],
) -> tuple[list[Node], set[str]]:
    """Fold the address/indexref/store chain into a synthetic scalar store.

    Returns ``(rewritten_nodes, skip_decls)``.
    """
    arg_label_set = {a.label for a in adj.args}

    # 1. Find ``var_X = wp::address(vec_arr, idx_args...)`` for vec-typed args.
    addr_aliases: dict[str, tuple[str, list[str]]] = {}
    _collect_vec_address_aliases(nodes, addr_aliases, arg_label_set, vec_arr_info)

    # 2. Find ``var_Y = wp::indexref(var_X, var_idx)`` whose source is a
    #    recorded vec-address alias.
    indexref_aliases: dict[str, tuple[str, list[str], str]] = {}
    referenced_addr_locals: set[str] = set()
    _collect_indexref_aliases(nodes, indexref_aliases, referenced_addr_locals, addr_aliases)

    if not indexref_aliases:
        return nodes, set()

    skip_decls = set(referenced_addr_locals) | set(indexref_aliases)
    return (
        _apply_indexref_rewrites(nodes, indexref_aliases, referenced_addr_locals, vec_arr_info),
        skip_decls,
    )


def _collect_vec_address_aliases(
    nodes: tuple[Node, ...] | list[Node],
    out: dict[str, tuple[str, list[str]]],
    arg_label_set: set[str],
    vec_arr_info: dict[str, tuple[int, str]],
) -> None:
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "address":
            args = n.expr.args
            if len(args) >= 2:
                arr_l = _strip_var_prefix(args[0])
                if arr_l is not None and arr_l in arg_label_set and arr_l in vec_arr_info:
                    idx_labels = [_strip_var_prefix(a) for a in args[1:]]
                    if all(s is not None for s in idx_labels):
                        out[n.lhs] = (arr_l, list(idx_labels))  # type: ignore[arg-type]
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_vec_address_aliases(n.body, out, arg_label_set, vec_arr_info)


def _collect_indexref_aliases(
    nodes: tuple[Node, ...] | list[Node],
    out: dict[str, tuple[str, list[str], str]],
    referenced_addr_locals: set[str],
    addr_aliases: dict[str, tuple[str, list[str]]],
) -> None:
    for n in nodes:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "indexref":
            args = n.expr.args
            if len(args) == 2:
                addr_l = _strip_var_prefix(args[0])
                comp_l = _strip_var_prefix(args[1])
                if addr_l is not None and addr_l in addr_aliases and comp_l is not None:
                    arr_name, idx_labels = addr_aliases[addr_l]
                    out[n.lhs] = (arr_name, idx_labels, comp_l)
                    referenced_addr_locals.add(addr_l)
        elif isinstance(n, (If, For, While, _DoWhileZero)):
            _collect_indexref_aliases(n.body, out, referenced_addr_locals, addr_aliases)


def _apply_indexref_rewrites(
    nodes: tuple[Node, ...] | list[Node],
    indexref_aliases: dict[str, tuple[str, list[str], str]],
    referenced_addr_locals: set[str],
    vec_arr_info: dict[str, tuple[int, str]],
) -> list[Node]:
    out: list[Node] = []
    for n in nodes:
        # Drop the address def whose only purpose was to feed an indexref.
        if (
            isinstance(n, Assign)
            and n.lhs in referenced_addr_locals
            and isinstance(n.expr, Builtin)
            and n.expr.name == "address"
        ):
            continue
        # Drop the indexref def itself.
        if (
            isinstance(n, Assign)
            and n.lhs in indexref_aliases
            and isinstance(n.expr, Builtin)
            and n.expr.name == "indexref"
        ):
            continue
        # Replace the store-through-the-indexref-pointer with the synthetic
        # token.
        if isinstance(n, VoidCall) and n.op in _STORE_OPS and len(n.args) == 2:
            ref_l = _strip_var_prefix(n.args[0])
            if ref_l is not None and ref_l in indexref_aliases:
                arr_name, idx_labels, comp_label = indexref_aliases[ref_l]
                val = n.args[1]
                vec_n, _ = vec_arr_info[arr_name]
                idx_vars = [f"var_{lbl}" for lbl in idx_labels]
                if len(idx_vars) == 1:
                    elem_idx = idx_vars[0]
                else:
                    terms: list[str] = []
                    for k, idx in enumerate(idx_vars):
                        if k == len(idx_vars) - 1:
                            terms.append(idx)
                        else:
                            stride = " * ".join(f"{arr_name}_shape[{j}]" for j in range(k + 1, len(idx_vars)))
                            terms.append(f"{idx} * {stride}")
                    elem_idx = " + ".join(terms)
                flat_idx = f"({elem_idx}) * {vec_n} + var_{comp_label}"
                # The existing preprocessor emits this token at fixed
                # 4-space indent; mirror that for output equivalence.
                new_raw = f"    wp::__metal_scalar_store__(var_{arr_name}, {n.op}, {flat_idx}, {val});"
                out.append(
                    VoidCall(
                        raw=new_raw,
                        op="__metal_scalar_store__",
                        args=(f"var_{arr_name}", n.op, flat_idx, val),
                        extra=(),
                    )
                )
                continue

        # Recurse.
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(
                        _apply_indexref_rewrites(n.body, indexref_aliases, referenced_addr_locals, vec_arr_info)
                    ),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        if isinstance(n, For):
            out.append(
                For(
                    raw=n.raw,
                    iter_var=n.iter_var,
                    range_var=n.range_var,
                    start=n.start,
                    stop=n.stop,
                    body=tuple(
                        _apply_indexref_rewrites(n.body, indexref_aliases, referenced_addr_locals, vec_arr_info)
                    ),
                    step=n.step,
                )
            )
            continue
        if isinstance(n, While):
            out.append(
                While(
                    raw=n.raw,
                    label_k=n.label_k,
                    body=tuple(
                        _apply_indexref_rewrites(n.body, indexref_aliases, referenced_addr_locals, vec_arr_info)
                    ),
                )
            )
            continue
        if isinstance(n, _DoWhileZero):
            out.append(
                _DoWhileZero(
                    raw=n.raw,
                    body=tuple(
                        _apply_indexref_rewrites(n.body, indexref_aliases, referenced_addr_locals, vec_arr_info)
                    ),
                )
            )
            continue

        out.append(n)
    return out


def _rewrite_while_body(body: list[Node], k_suffix: str) -> list[Node]:
    """Rewrite this loop's break/continue/cond-test into structural forms.

    Recurses into nested :class:`If` bodies. Inner :class:`For` and
    :class:`While` nodes have already had their own labels resolved by
    their own fold pass; their bodies aren't re-traversed here.
    """
    start_target = f"start_while_{k_suffix}"
    end_target = f"end_while_{k_suffix}"
    out: list[Node] = []
    for n in body:
        if isinstance(n, Goto) and n.target == start_target:
            out.append(Continue(raw=f"{_leading_indent(n.raw)}continue;"))
            continue
        if isinstance(n, Goto) and n.target == end_target:
            out.append(Break(raw=f"{_leading_indent(n.raw)}break;"))
            continue
        if isinstance(n, WhileCondTest) and n.end_label == end_target:
            out.append(
                WhileCondBreak(
                    raw=f"{_leading_indent(n.raw)}if (!var_{n.cond_var}) {{ break; }}",
                    cond_var=n.cond_var,
                )
            )
            continue
        if isinstance(n, If):
            out.append(
                If(
                    raw=n.raw,
                    cond=n.cond,
                    body=tuple(_rewrite_while_body(list(n.body), k_suffix)),
                    raw_open=n.raw_open,
                    raw_close=n.raw_close,
                )
            )
            continue
        out.append(n)
    return out


# ---------------------------------------------------------------------------
# Negative array indices
# ---------------------------------------------------------------------------
# Native Warp wraps a negative index once (``array.h`` ``index()``:
# ``if (i < 0) i += arr.shape[k]``), so ``arr[-1]`` is the last element.
# Newton relies on it: global entities carry ``world == -1`` and read
# ``gravity[world]``. The Metal translators build flat offsets straight from
# the index locals, so without this pass ``arr[-1]`` reads out of bounds.
#
# The pass rewrites every index operand of an array access on a kernel array
# argument to a fresh local ``var_<i>__wrapN = wp_wrap_index(var_<i>,
# <arr>_shape[k]);`` declared just before the access. ``<arr>_shape[k]`` is
# folded into ``__shapes_packed`` downstream. Indices known to be
# non-negative (thread ids, non-negative constants, ``for`` induction
# variables counting up from a non-negative start, unsigned locals) are left
# alone.

# op -> (fixed extra args, index-count multiplier): the full arity is
# ``fixed + mult * ndim`` and the first ``ndim`` operands after the array are
# the indices. Calls with any other arity (e.g. atomics already flattened to
# one index) are left alone. ``view`` takes 1..ndim-1 leading indices.
_WRAP_INDEX_OPS: dict[str, tuple[int, int]] = {
    "address": (1, 1),
    "view": (1, 1),
    "array_store": (2, 1),
    "adj_address": (3, 2),
    "adj_array_store": (4, 2),
    **{f"atomic_{op}": (2, 1) for op in ("add", "sub", "min", "max", "and", "or", "xor", "exch")},
    "atomic_cas": (3, 1),
    **{f"adj_atomic_{op}": (5, 2) for op in ("add", "sub", "min", "max")},
}
_WRAP_INDEX_NAME = re.compile(r"^&?\s*var_(\w+)$")
_WRAP_NONNEG_LITERAL = re.compile(r"^\(?\s*\d+[uU]?[lL]*\s*\)?$")
# Signed MSL index types a wrap applies to; unsigned locals cannot be negative.
_WRAP_SIGNED_MSL = frozenset({"int", "long", "short", "char"})
# Void calls that only read their operands (no local is written through them).
_WRAP_READONLY_VOID_OPS = frozenset({"printf", "print"}) | set(_WRAP_INDEX_OPS)
_WRAP_SEQ = [0]


def _wrap_call_span(raw: str, name: str) -> tuple[int, int] | None:
    """``(open, close)`` paren indices of the ``wp::<name>[<..>](...)`` call."""
    m = re.search(rf"\bwp::{name}\s*(?:<[^()]*>)?\s*\(", raw)
    if m is None:
        return None
    open_i = m.end() - 1
    depth = 0
    for k in range(open_i, len(raw)):
        if raw[k] == "(":
            depth += 1
        elif raw[k] == ")":
            depth -= 1
            if depth == 0:
                return open_i, k
    return None


def _nonneg_locals(nodes: list[Node], const_ints: dict[str, int]) -> set[str]:
    """Locals provably non-negative on every definition (greatest fixpoint).

    Seeds: thread ids, ``block_dim``, non-negative constants, ``for``
    counters with non-negative start and step. Propagates through copies,
    ``+``, ``*``, ``/``, ``%`` (sign of the dividend), ``min``/``max``,
    ``&`` and ``>>``. A local with any other definition -- a subtraction, a
    negation, a load, a kernel scalar argument, an in-place update or an
    unrecognised raw line -- may be negative.
    """
    defs: dict[str, list[tuple[str, Any]]] = {}

    def add(label: str, kind: str, payload: Any = None) -> None:
        defs.setdefault(label, []).append((kind, payload))

    def collect(seq) -> None:
        for n in seq:
            if isinstance(n, (If, While, _DoWhileZero)):
                collect(n.body)
            elif isinstance(n, For):
                add(n.iter_var, "for", (n.start, n.step))
                collect(n.body)
            elif isinstance(n, Tid):
                for t in n.targets:
                    add(t, "nonneg")
            elif isinstance(n, Assign):
                if n.raw.lstrip().startswith("adj_"):
                    continue
                if n.expr.raw.startswith(("builtin_tid", "builtin_block_dim")):
                    add(n.lhs, "nonneg")
                else:
                    add(n.lhs, "expr", n.expr)
            elif isinstance(n, VoidCall):
                if n.op == "assign" and len(n.args) == 2:
                    m = _WRAP_INDEX_NAME.match(n.args[0].strip())
                    if m:
                        add(m.group(1), "expr", _parse_rhs(n.args[1]))
                elif n.op == "user_call":
                    for a in n.args:
                        m = _WRAP_INDEX_NAME.match(a.strip())
                        if m:
                            add(m.group(1), "raw")
                elif n.op not in _WRAP_READONLY_VOID_OPS and n.args:
                    # In-place updates, stores through a local's address, ...
                    m = _WRAP_INDEX_NAME.match(n.args[0].strip())
                    if m:
                        add(m.group(1), "raw")
            elif isinstance(n, _RawLine):
                for m in re.finditer(r"\bvar_(\w+)\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)", n.raw):
                    add(m.group(1), "raw")

    collect(nodes)

    def operand(text: str, cur: set[str]) -> bool:
        t = text.strip()
        if _WRAP_NONNEG_LITERAL.match(t):
            return True
        m = _WRAP_INDEX_NAME.match(t)
        if m is None:
            return False
        lbl = m.group(1)
        if lbl in const_ints:
            return const_ints[lbl] >= 0
        return lbl in cur

    def expr(e, cur: set[str]) -> bool:
        if isinstance(e, Var):
            return operand(e.raw, cur)
        if isinstance(e, Const):
            return bool(_WRAP_NONNEG_LITERAL.match(e.raw))
        if isinstance(e, Builtin):
            a = e.args
            if e.name in ("copy", "int", "int32", "int64", "uint32", "uint64") and len(a) == 1:
                return operand(a[0], cur)
            if e.name in ("add", "mul", "div", "floordiv", "min") and len(a) == 2:
                return operand(a[0], cur) and operand(a[1], cur)
            if e.name in ("mod", "rshift") and len(a) == 2:
                return operand(a[0], cur)
            if e.name in ("max", "bit_and") and len(a) == 2:
                return operand(a[0], cur) or operand(a[1], cur)
            return e.name in ("block_dim",)
        return False

    cur = set(defs) - {lbl for lbl in defs if lbl in const_ints and const_ints[lbl] < 0}
    changed = True
    while changed:
        changed = False
        for lbl in list(cur):
            ok = True
            for kind, payload in defs[lbl]:
                if kind == "nonneg":
                    continue
                if kind == "for":
                    ok = operand(payload[0], cur) and operand(payload[1], cur)
                elif kind == "expr":
                    ok = expr(payload, cur)
                else:
                    ok = False
                if not ok:
                    break
            if not ok:
                cur.discard(lbl)
                changed = True
    return cur | {lbl for lbl, c in const_ints.items() if c >= 0}


_ASSIGN_TARGET = re.compile(r"^\s*wp::assign\s*\(\s*var_(\w+)\s*,")


def snapshot_view_indices(nodes: list[Node], var_msl_types: dict[str, str]) -> list[Node]:
    """Copy the index of a row view (``r = m[k]``) when ``k`` is a mutable local.

    Natively ``r`` holds the address of row ``k`` at the time of the view. The
    view fold replaces ``r`` by ``m`` and the *label* of ``k`` in every later
    access, which is another row once ``k`` moved on (``wp::assign`` at the
    end of a dynamic loop's body). Loop variables and single-assignment locals
    keep their value for as long as the view can be used.
    """
    mutable: set[str] = set()

    def scan(seq) -> None:
        for n in seq:
            body = getattr(n, "body", None)
            if isinstance(body, tuple):
                scan(body)
                continue
            m = _ASSIGN_TARGET.match(n.raw)
            if m and m.group(1) in var_msl_types:
                mutable.add(m.group(1))

    scan(nodes)
    if not mutable:
        return nodes

    def walk(seq) -> list[Node]:
        from dataclasses import replace as _dc_replace  # noqa: PLC0415

        out: list[Node] = []
        for n in seq:
            body = getattr(n, "body", None)
            if isinstance(body, tuple):
                out.append(_dc_replace(n, body=tuple(walk(body))))
                continue
            span = (
                _wrap_call_span(n.raw, "view")
                if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name == "view"
                else None
            )
            if span is None:
                out.append(n)
                continue
            open_i, close_i = span
            args = [a.strip() for a in _split_top_level_args(n.raw[open_i + 1 : close_i])]
            changed = False
            for d, a in enumerate(args[1:], 1):
                mi = _WRAP_INDEX_NAME.match(a)
                if mi is None or mi.group(1) not in mutable or var_msl_types[mi.group(1)] is None:
                    continue
                label = mi.group(1)
                _WRAP_SEQ[0] += 1
                tmp = f"{label}__vidx{_WRAP_SEQ[0]}"
                out.append(_RawLine(raw=f"{_leading_indent(n.raw)}{var_msl_types[label]} var_{tmp} = var_{label};"))
                var_msl_types[tmp] = var_msl_types[label]
                args[d] = f"var_{tmp}"
                changed = True
            out.append(parse_line(f"{n.raw[: open_i + 1]}{', '.join(args)}{n.raw[close_i:]}") if changed else n)
        return out

    return walk(nodes)


def wrap_negative_array_indices(
    nodes: list[Node],
    arr_ndims: dict[str, int],
    var_msl_types: dict[str, str],
    const_ints: dict[str, int],
    field_aliases: dict[str, tuple[str, int]] | None = None,
) -> list[Node]:
    """Wrap negative indices into ``[0, shape)`` the way native Warp does.

    ``arr_ndims`` maps array labels (kernel array args, flattened struct-arg
    array fields) to their ndim; views of them (``wp::view``) are tracked so
    a view's indices wrap against the right base dimension. ``var_msl_types``
    maps local labels to their MSL scalar type so each temporary keeps the
    index's own width (an ``int64`` index is not truncated). ``const_ints``
    maps constant locals to their values.

    ``field_aliases`` (label -> (array, leading dims already indexed)) limits
    the pass to accesses through these labels: values read back from array
    fields the kernel itself assigned (``s.a = arr; s.a[-1]``), which only
    :func:`fold_views` can trace to their array.
    """
    nonneg = _nonneg_locals(nodes, const_ints)
    views: dict[str, tuple[str, int]] = dict(field_aliases or {})

    def rewrite(n: Node) -> list[Node]:
        if isinstance(n, Assign) and isinstance(n.expr, Builtin) and n.expr.name in _WRAP_INDEX_OPS:
            name = n.expr.name
        elif isinstance(n, VoidCall) and n.op in _WRAP_INDEX_OPS:
            name = n.op
        else:
            return [n]
        span = _wrap_call_span(n.raw, name)
        if span is None:
            return [n]
        open_i, close_i = span
        args = _split_top_level_args(n.raw[open_i + 1 : close_i])
        m = _WRAP_INDEX_NAME.match(args[0].strip()) if args else None
        arr = m.group(1) if m else ""
        if arr in arr_ndims and field_aliases is None:
            base, dim0 = arr, 0
        elif arr in views:
            base, dim0 = views[arr]
        else:
            return [n]
        ndim = arr_ndims[base] - dim0
        if name == "view":
            nidx = len(args) - 1
            if not isinstance(n, Assign) or not 1 <= nidx < ndim:
                return [n]
            views[n.lhs] = (base, dim0 + nidx)
        else:
            fixed, mult = _WRAP_INDEX_OPS[name]
            if len(args) != fixed + mult * ndim:
                return [n]
            nidx = ndim
        indent = _leading_indent(n.raw)
        new_args = list(args)
        decls: list[Node] = []
        for d in range(nidx):
            mi = _WRAP_INDEX_NAME.match(args[1 + d].strip())
            if mi is None:
                continue  # literal indices are emitted as constant locals
            label = mi.group(1)
            if label in nonneg:
                continue
            msl_t = var_msl_types.get(label, "int")
            if msl_t not in _WRAP_SIGNED_MSL:
                continue
            _WRAP_SEQ[0] += 1
            tmp = f"{label}__wrap{_WRAP_SEQ[0]}"
            decls.append(
                _RawLine(raw=f"{indent}{msl_t} var_{tmp} = wp_wrap_index(var_{label}, {base}_shape[{dim0 + d}]);")
            )
            new_args[1 + d] = f"var_{tmp}"
        if not decls:
            return [n]
        return [*decls, parse_line(f"{n.raw[: open_i + 1]}{', '.join(a.strip() for a in new_args)}{n.raw[close_i:]}")]

    def walk(seq) -> list[Node]:
        from dataclasses import replace as _dc_replace  # noqa: PLC0415

        out: list[Node] = []
        for n in seq:
            if isinstance(n, (If, For, While, _DoWhileZero)):
                out.append(_dc_replace(n, body=tuple(walk(n.body))))
            else:
                out.extend(rewrite(n))
        return out

    return walk(nodes)
