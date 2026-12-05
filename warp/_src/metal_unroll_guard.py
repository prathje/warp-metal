# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Work around Apple Metal shader compiler miscompiles of private arrays (Metal only).

Apple's compiler (seen on macOS 26.6.1 / M3 Max, every MSL language version,
optimization level, fast-math setting and ``maxTotalThreadsPerThreadgroup``)
silently miscompiles kernels with private (thread address space) arrays of 32
or more scalars. No error is reported and the command buffer completes
normally. Two shapes, both reproduced in plain MSL without Warp
(``metal-port/r15_tchol/probes``):

1. Arrays split into registers (loops fully unrolled) that spill. This kernel
   writes zeros to ``x`` for ``N`` in 51-53, 57-59, 61, 62, 67-69, 71, 73, 74,
   76, 79, 82, 83, 86, 87, 89, 92-94 (``min_apple.py``)::

       float b[N], o[N];
       for (i) b[i] = g[i];
       for (i) o[i] = b[i];
       float s0 = 0; for (i) s0 += o[i] * b[i];
       s[0] = s0;
       for (i) x[i] = -o[i];

   Warp's per-lane tile model is exactly this shape (``(N, 1)`` tiles are
   ``float c[N]`` structs, ``tile_reduce`` + store + ``tile_map``): a
   ``tile_cholesky_solve`` kernel returned zeros for ~half of ``N`` in 49..94.
   It needs an array of 32+ scalars and roughly 100+ live array scalars.

2. Arrays kept in addressable memory (loops not fully unrolled, or run-time
   trip counts) read at a constant index after a loop has read them: the load
   returns 0 for every array of 33 floats or more (``stack_const.py``)::

       float b[N]; for (i < n) b[i] = g[i];
       float t = 0; for (i < n) t += b[i];
       x[0] = b[3];   // 0

   A Warp kernel with ``wp.zeros(shape=33)`` local array hits it, and so did
   ``tile_extract`` from a 30x30 tile once its loops were kept rolled.

Both go away when no access to the array has a compile-time constant index.
For sources holding such an array :func:`guard` therefore indexes every
subscript of every private array / array-holding struct of 128 bytes or more
through an opaque zero (``x.c[(i) + __wp_oz]``, ``__wp_oz`` loaded once per
function from a ``volatile`` local). Random kernels of both shapes: 25-30%
wrong by default, 0 of 600 with the transform; the Warp tile sweeps
(cholesky / solves / matmul / fft, forward and backward, N 2..128) match CPU.
Warp's own matrix / vector structs (``wp_mat66`` ...) are not counted.

Functions with a hand-written ``#pragma unroll`` are left as written (the
author keeps those arrays in registers on purpose). A hand-written source can
also opt out with a ``warp-metal-unroll-guard: exempt``
comment once its build has been compared with a rolled one (``force``);
``WARP_METAL_UNROLL_GUARD_EXEMPT=<entry substrings>`` does the same from the
environment.

``WARP_METAL_UNROLL_GUARD``: ``auto`` (default) applies the rule above,
``all`` guards every source, ``force`` instead disables unrolling of every
loop of every source (explicit hints replaced), ``off`` disables the
workaround (``all`` / ``force`` / ``off`` are for diagnostics).
``WARP_METAL_UNROLL_GUARD_LOG=<file>`` appends one census line per compiled
source, ``WARP_METAL_UNROLL_GUARD_ONLY=<entry substrings>`` restricts the
guard to those kernels (bisecting).
"""

from __future__ import annotations

import os
import re

# A private array / tile of at least this many bytes (32 floats) can be
# miscompiled: arrays of 33+ floats in addressable memory (stale constant-offset
# loads), arrays of 32+ floats split into registers once ~100 scalars are live.
GUARD_MIN_AGGREGATE_BYTES = 128

_PRAGMA = '_Pragma("clang loop unroll(disable)") '
_FOR = re.compile(r"\bfor\s*\(")
# A loop hint right before a ``for``: ``#pragma unroll [N]``, ``#pragma clang
# loop ...`` on the preceding line or a ``_Pragma("...")`` operator.
_HINT_BEFORE = re.compile(
    r"(?:^[ \t]*#[ \t]*pragma[ \t]+(?:unroll|nounroll|clang[ \t]+loop)\b[^\n]*\n[ \t]*"
    r"|_Pragma\(\s*\"[^\"]*\"\s*\)\s*)\Z",
    re.MULTILINE,
)
_HINT_LINE = re.compile(r"(?m)^[ \t]*#[ \t]*pragma[ \t]+(?:unroll|nounroll|clang[ \t]+loop)\b[^\n]*\n")

_STRUCT_DEF = re.compile(r"\bstruct\s+(\w+)\s*\{([^{}]*)\}\s*;")
# The name of an array member ``T name[N]...;`` inside a struct body.
_ARRAY_MEMBER = re.compile(r"\w+\s+(\w+)\s*\[\s*\d+\s*\]")
_MEMBER = re.compile(r"(\w+)\s+\w+\s*((?:\[\s*\d+\s*\]\s*)*);")
# A local declaration: ``T name;``, ``T name = ...;``, ``T name[N]...;`` at the
# start of a line or after another statement / brace on the same line.
# Address-space-qualified (threadgroup / device / constant) and ``static``
# declarations are not private, ``return x;`` / ``auto`` are not declarations.
_DECL = re.compile(
    r"(?:^|(?<=[;{}]))[ \t]*(?:const\s+)?(?:thread\s+)?(?!(?:threadgroup|constant|device|static|return|auto|using|typedef|struct|const)\b)"
    r"(?P<type>[A-Za-z_]\w*)\s+(?P<name>[A-Za-z_]\w*)\s*(?P<dims>(?:\[\s*\d+\s*\]\s*)*)(?:=[^;]*)?;",
    re.MULTILINE,
)
_SCALAR_BYTES = {
    "float": 4,
    "int": 4,
    "uint": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "bool": 1,
    "half": 2,
    "short": 2,
    "ushort": 2,
    "char": 1,
    "uchar": 1,
    "int8_t": 1,
    "uint8_t": 1,
    "int16_t": 2,
    "uint16_t": 2,
    "long": 8,
    "ulong": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "double": 8,
}
_NATIVE_VEC = re.compile(r"(float|int|uint|half|short|ushort|char|uchar|bool|long|ulong)([234])(?:x([234]))?$")


def _mode() -> str:
    mode = os.environ.get("WARP_METAL_UNROLL_GUARD", "auto").strip().lower() or "auto"
    if mode not in ("auto", "all", "force", "off"):
        raise ValueError(f"WARP_METAL_UNROLL_GUARD={mode!r}: expected 'auto', 'all', 'force' or 'off'")
    return mode


def _scalar_type_bytes(name: str, structs: dict[str, tuple[int, bool]]) -> tuple[int, bool] | None:
    """``(bytes, is_aggregate)`` of a type, ``None`` when unknown."""
    b = _SCALAR_BYTES.get(name)
    if b is not None:
        return b, False
    m = _NATIVE_VEC.match(name)
    if m:
        return _SCALAR_BYTES[m.group(1)] * int(m.group(2)) * int(m.group(3) or 1), False
    return structs.get(name)


def _dims_count(dims: str) -> int:
    n = 1
    for d in re.findall(r"\d+", dims):
        n *= int(d)
    return n


# Warp's matrix / vector structs (``wp_mat66_float`` ...) are left out of the
# rule: their helpers are straight-line or fully unrolled code, Kamino keeps
# several ``wp_mat66`` live in its hot kernels, and none of the experiments
# (r15_tchol/NOTES.md) failed with them.
_SMALL_MATH_STRUCT = re.compile(r"wp_(?:mat\d+(?:x\d+)?|vec\d+|quat|spatial|transform)\w*$")


def _struct_sizes(source: str) -> dict[str, tuple[int, bool]]:
    """Byte size of every ``struct`` defined in ``source`` and whether it
    holds an array member (an aggregate the compiler splits like an array;
    Warp's matrix / vector structs never count as one)."""
    structs: dict[str, tuple[int, bool]] = {}
    for m in _STRUCT_DEF.finditer(source):
        total, has_array = 0, False
        for mm in _MEMBER.finditer(m.group(2)):
            t = _scalar_type_bytes(mm.group(1), structs)
            if t is None:
                continue
            count = _dims_count(mm.group(2)) if mm.group(2) else 1
            total += t[0] * count
            has_array = has_array or bool(mm.group(2)) or t[1]
        structs[m.group(1)] = (total, has_array and not _SMALL_MATH_STRUCT.match(m.group(1)))
    return structs


def private_aggregates(source: str) -> tuple[int, int]:
    """``(largest, total)`` bytes of the private arrays / array-holding struct
    locals declared anywhere in ``source`` (helpers included: they are inlined
    into the kernel, so this errs on the large side)."""
    structs = _struct_sizes(source)
    body = _STRUCT_DEF.sub("", source)
    largest = total = 0
    for m in _DECL.finditer(body):
        t = _scalar_type_bytes(m.group("type"), structs)
        if t is None:
            continue
        size, aggregate = t
        if m.group("dims"):
            size *= _dims_count(m.group("dims"))
            aggregate = True
        if not aggregate:
            continue
        largest = max(largest, size)
        total += size
    return largest, total


def needs_guard(source: str) -> bool:
    largest, _total = private_aggregates(source)
    return largest >= GUARD_MIN_AGGREGATE_BYTES


def disable_unrolling(source: str, override_hints: bool = False) -> str:
    """Put ``unroll(disable)`` on every ``for`` loop of ``source`` that has no
    loop hint of its own. A hand-written ``#pragma unroll`` is the author's
    choice and is kept (adding a second hint is a compile error);
    ``override_hints`` (``WARP_METAL_UNROLL_GUARD=force``, diagnostics)
    replaces those hints as well."""
    if override_hints:
        source = _HINT_LINE.sub("", source)

    def repl(m: re.Match[str]) -> str:
        if _HINT_BEFORE.search(source[max(0, m.start() - 512) : m.start()]):
            return m.group(0)
        return _PRAGMA + m.group(0)

    return _FOR.sub(repl, source)


def _log(name: str, source: str, guarded: bool) -> None:
    """Append one census line per compiled source to ``WARP_METAL_UNROLL_GUARD_LOG``."""
    path = os.environ.get("WARP_METAL_UNROLL_GUARD_LOG")
    if not path:
        return
    largest, total = private_aggregates(source)
    with open(path, "a") as f:
        f.write(f"{name}\t{largest}\t{total}\t{int(guarded)}\n")


# A hand-written source whose unrolled build has been checked against a rolled
# one (``WARP_METAL_UNROLL_GUARD=force``) can opt out with this comment.
EXEMPT_MARKER = "warp-metal-unroll-guard: exempt"


def _selected(name: str, source: str, force: bool) -> bool:
    """Whether the guard may touch this source: not opted out by
    :data:`EXEMPT_MARKER` or ``WARP_METAL_UNROLL_GUARD_EXEMPT=a,b`` (entry-point
    substrings), and, when ``WARP_METAL_UNROLL_GUARD_ONLY=a,b`` is set
    (diagnostics: bisecting which kernel a change comes from), named there."""
    if not force:
        if EXEMPT_MARKER in source:
            return False
        exempt = os.environ.get("WARP_METAL_UNROLL_GUARD_EXEMPT")
        if exempt and any(part and part in name for part in exempt.split(",")):
            return False
    only = os.environ.get("WARP_METAL_UNROLL_GUARD_ONLY")
    return not only or any(part and part in name for part in only.split(","))


def _apply(source: str, mode: str) -> str:
    if mode == "force":
        return disable_unrolling(source, override_hints=True)
    return opaque_indices(source)


def guard(source: str, name: str = "") -> str:
    """Return the source to hand to Apple's compiler (see module docstring)."""
    mode = _mode()
    guarded = mode in ("all", "force") or (mode == "auto" and needs_guard(source))
    guarded = guarded and _selected(name, source, mode == "force")
    _log(name, source, guarded)
    return _apply(source, mode) if guarded else source


def guard_parts(header: str, source: str, name: str = "") -> tuple[str, str]:
    """:func:`guard` for a kernel given as separate helper header and body
    (the MLX ``metal_kernel`` path); the rule looks at both together."""
    mode = _mode()
    guarded = mode in ("all", "force") or (mode == "auto" and needs_guard(header + "\n" + source))
    guarded = guarded and _selected(name, header + "\n" + source, mode == "force")
    _log(name, header + "\n" + source, guarded)
    if not guarded:
        return header, source
    if mode == "force":
        return disable_unrolling(header, True), disable_unrolling(source, True)
    # MLX wraps the body into its own kernel function: transform both parts
    # as one text, then split them again.
    sep = "\n//__WP_MLX_BODY__\n"
    both = opaque_indices(header + sep + "void __wp_mlx_body() {\n" + source + "\n}\n")
    h, _, b = both.partition(sep)
    b = b[b.index("{\n") + 2 : b.rstrip().rindex("}")]
    return h, b


# ---------------------------------------------------------------------------
# Opaque indexing
# ---------------------------------------------------------------------------

OPAQUE_ZERO = "__wp_oz"
_OPAQUE_HELPER = (
    "static inline __attribute__((always_inline)) int __wp_opaque_zero() {\n"
    "    volatile int z = 0;\n"
    "    return z;\n"
    "}\n"
)
_HAND_UNROLL = re.compile(r"(?m)^[ \t]*#[ \t]*pragma[ \t]+unroll\b")
# Floating-point pragmas at the start of a function body (they must open the
# compound statement; loop pragmas must stay attached to their loop).
_LEADING_PRAGMAS = re.compile(
    r"(?:[ \t]*\n)*(?:[ \t]*#[ \t]*pragma[ \t]+(?:clang[ \t]+fp|STDC)\b[^\n]*\n(?:[ \t]*\n)*)+"
)
_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "catch", "do", "else"}


def _match_bracket(source: str, open_idx: int) -> int:
    """Index of the ``]`` closing the ``[`` at ``open_idx`` (-1 if unbalanced)."""
    depth = 0
    for i in range(open_idx, len(source)):
        ch = source[i]
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth -= 1
            if depth == 0:
                return i if ch == "]" else -1
    return -1


def _rewrite_subscripts(
    source: str,
    pattern: re.Pattern[str],
    type_names: set[str] | None = None,
    decl_starts: set[int] | None = None,
) -> str:
    """Replace ``<match>[expr]`` by ``<match>[(expr) + __wp_oz]``; ``pattern``
    must end right before the ``[`` (whitespace allowed). A match starting at
    one of ``decl_starts`` (the names of declarations ``T name[N]``) or, with
    ``type_names``, preceded by one of those words is a declaration and is
    skipped. Subscripts nested inside ``expr`` (``b[a[3]]``) are rewritten as
    well."""
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(source):
        start = m.end()
        while start < len(source) and source[start] in " \t":
            start += 1
        if m.start() < pos or start >= len(source) or source[start] != "[":
            continue
        if decl_starts is not None and m.start() in decl_starts:
            continue
        if type_names is not None:
            prev = re.search(r"([A-Za-z_]\w*)\s*&?\s*$", source[max(0, m.start() - 80) : m.start()])
            if prev and prev.group(1) in type_names:
                continue
        end = _match_bracket(source, start)
        if end < 0:
            continue
        inner = _rewrite_subscripts(source[start + 1 : end], pattern, type_names)
        out.append(source[pos:start])
        out.append(f"[({inner}) + {OPAQUE_ZERO}]")
        pos = end + 1
    out.append(source[pos:])
    return "".join(out)


def _function_bodies(source: str) -> list[tuple[int, int, int]]:
    """``(params_open, body_open, body_close)`` indices (the ``(`` of the
    parameter list and the braces of the body) of the top-level function
    definitions in ``source``."""
    bodies: list[tuple[int, int, int]] = []
    depth = 0
    i = 0
    n = len(source)
    open_at = -1
    params_at = -1
    line_start = True
    while i < n:
        ch = source[i]
        if line_start and ch == "#":
            # preprocessor line (with continuations)
            while i < n and not (source[i] == "\n" and source[i - 1] != "\\"):
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            j = source.find("*/", i + 2)
            i = n if j < 0 else j + 2
            continue
        if ch == '"':
            j = i + 1
            while j < n and source[j] != '"':
                j += 2 if source[j] == "\\" else 1
            i = j + 1
            continue
        if ch == "\n":
            line_start = True
            i += 1
            continue
        if not ch.isspace():
            line_start = False
        if ch == "{":
            if depth == 0:
                k = i - 1
                while k >= 0 and source[k].isspace():
                    k -= 1
                is_func = False
                j = -1
                if k >= 0 and source[k] == ")":
                    # identifier before the matching "("
                    d = 0
                    j = k
                    while j >= 0:
                        if source[j] == ")":
                            d += 1
                        elif source[j] == "(":
                            d -= 1
                            if d == 0:
                                break
                        j -= 1
                    before = source[max(0, j - 200) : j]
                    w = re.search(r"([A-Za-z_]\w*)\s*$", before)
                    is_func = (bool(w) and w.group(1) not in _KEYWORDS) or bool(
                        re.search(r"\boperator\s*[^\w\s(]+\s*$", before)
                    )
                open_at = i if is_func else -1
                params_at = j
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and open_at >= 0:
                bodies.append((params_at, open_at, i))
                open_at = -1
        i += 1
    return bodies


def opaque_indices(source: str, min_bytes: int = GUARD_MIN_AGGREGATE_BYTES) -> str:
    """Index every private aggregate of ``min_bytes`` or more through an
    opaque zero (a ``volatile`` load), so that no access has a compile-time
    constant index: the compiler keeps such arrays in addressable private
    memory with run-time addressing, which it compiles correctly, instead of
    splitting them into registers (spill bug) or mixing run-time stores with
    constant-offset loads (stale-load bug).

    Works per top-level function: the aggregates are that function's
    parameters and locals (arrays, array-holding structs of ``min_bytes`` or
    more, ``auto`` copies of them), only that body is rewritten, and the
    body gets its own ``__wp_oz``."""
    structs = _struct_sizes(source)
    big_types = {t for t, (size, has_array) in structs.items() if has_array and size >= min_bytes}
    types_pat = (
        re.compile(
            r"\b(?:" + "|".join(sorted(map(re.escape, big_types), key=len, reverse=True)) + r")\s*&?\s*"
            r"(?!operator\b)([A-Za-z_]\w*)\s*(?=[;=,)\[])"
        )
        if big_types
        else None
    )
    # Array members of those structs: Warp's tiles / vectors use ``c``,
    # hand-written structs may name them anything.
    member_names = {"c"}
    for m in _STRUCT_DEF.finditer(source):
        if m.group(1) in big_types:
            member_names |= set(_ARRAY_MEMBER.findall(m.group(2)))
    members = "|".join(sorted(map(re.escape, member_names), key=len, reverse=True))
    type_names = set(_SCALAR_BYTES) | set(structs) | {"thread", "const", "volatile"}
    type_names |= {
        f"{b}{n}{m}"
        for b in ("float", "int", "uint", "half", "short", "ushort", "char", "uchar", "bool")
        for n in "234"
        for m in ("", "x2", "x3", "x4")
    }
    pieces: list[str] = []
    pos = 0
    changed = False
    for params_at, open_at, close_at in _function_bodies(source):
        params = source[params_at:open_at] if params_at >= 0 else ""
        body = source[open_at + 1 : close_at]
        if _HAND_UNROLL.search(body):
            # Hand-written ``#pragma unroll`` (Warp's codegen never emits it):
            # the author keeps these arrays in registers on purpose. Kamino's
            # fused PADMM kernel rewritten this way ran run-to-run
            # nondeterministic in dr_legs, while unguarded it is deterministic
            # and bitwise equal to a fully rolled build (r15_tchol/NOTES.md).
            continue
        struct_vars: set[str] = set()
        if types_pat is not None:
            struct_vars = {m.group(1) for m in types_pat.finditer(params + "\n" + body)}
            grow = True
            while grow:
                grow = False
                for m in re.finditer(r"\bauto\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*;", body):
                    if m.group(2) in struct_vars and m.group(1) not in struct_vars:
                        struct_vars.add(m.group(1))
                        grow = True
        array_vars: set[str] = set()
        for m in _DECL.finditer(body):
            if not m.group("dims"):
                continue
            t = _scalar_type_bytes(m.group("type"), structs)
            if t is not None and t[0] * _dims_count(m.group("dims")) >= min_bytes:
                array_vars.add(m.group("name"))
        if not struct_vars and not array_vars:
            continue
        new_body = body
        if struct_vars:
            names = "|".join(sorted(map(re.escape, struct_vars), key=len, reverse=True))
            new_body = _rewrite_subscripts(new_body, re.compile(rf"(?<![\w.>])(?:{names})\s*\.\s*(?:{members})\b"))
        if array_vars:
            names = "|".join(sorted(map(re.escape, array_vars), key=len, reverse=True))
            # not the declaration ``T name[N]`` (its name position, or a type
            # name right before)
            decl_starts = {m.start("name") for m in _DECL.finditer(new_body) if m.group("dims")}
            new_body = _rewrite_subscripts(
                new_body, re.compile(rf"(?<![\w.>])(?:{names})\b(?=\s*\[)"), type_names, decl_starts
            )
        if new_body == body:
            continue
        changed = True
        # After leading pragma lines: ``#pragma clang fp ...`` must stay at
        # the start of the compound statement.
        lead = _LEADING_PRAGMAS.match(new_body)
        k = lead.end() if lead else 0
        pieces.append(source[pos : open_at + 1])
        pieces.append(new_body[:k])
        pieces.append(f"\n    const int {OPAQUE_ZERO} = __wp_opaque_zero();")
        pieces.append(new_body[k:])
        pos = close_at
    if not changed:
        return source
    pieces.append(source[pos:])
    out = "".join(pieces)
    marker = "using namespace metal;\n"
    k = out.find(marker)
    if k >= 0:
        return out[: k + len(marker)] + _OPAQUE_HELPER + out[k + len(marker) :]
    return _OPAQUE_HELPER + out
