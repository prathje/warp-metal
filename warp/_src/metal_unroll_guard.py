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

3. The same stale load in a copy. After a run-time loop has read a struct with
   an array, using the struct as a whole (``Q r = q;``, a by-value argument, a
   return value) gives zeros: a plain copy and vector-wide loads
   (``((thread float4*)b)[0]``) from 17 floats on, an inlined call from 33 on.
   Warp's tile kernels did this: ``wp.tile_store`` of a tile that a run-time
   loop had read stored zeros.

4. Shape 1 with many small arrays instead of a large one, e.g. 15 private 3x3
   tiles (540 bytes, none above 36) in one kernel; two of about 830 random
   tile kernels. See :data:`CROWD_MIN_TOTAL_BYTES`.

All go away when no access to the array has a compile-time constant offset.
For sources holding such an array :func:`guard` therefore indexes every
subscript of every private array / array-holding struct of 128 bytes or more
through an opaque zero (``x.c[(i) + __wp_oz]``, ``__wp_oz`` loaded once per
function from a ``volatile`` local). Random kernels of both shapes: 25-30%
wrong by default, 0 of 600 with the transform; the Warp tile sweeps
(cholesky / solves / matmul / fft, forward and backward, N 2..128) match CPU.

An array that decays to a pointer (helper arguments, aliases, pointer
arithmetic) carries the opaque offset along, ``(b + __wp_oz)``; accesses that
cannot be followed (``&b``, array references of deduced type, macros or member
functions that index or declare the array) raise ``MetalCodegenError``. A struct
used as a whole is handed on as ``__wp_opaque_ref(q, __wp_oz)``, a reference
offset by the opaque zero in bytes. Warp's own vector /
matrix structs are read through by-value helpers, which compile correctly, so
only direct subscripts of them outside those helpers are rewritten.

In functions with a hand-written ``#pragma unroll``, arrays of up to 32
elements are left as written (the author keeps them in registers on purpose;
Kamino's fused PADMM kernel); larger ones are guarded. A hand-written source can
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
# Many small arrays split into registers fail like one large one: kernels with
# seven to fifteen 3x3 tiles (252 to 540 bytes) or seven 4x4 tiles (448 bytes)
# lost an element written just before the tile was stored, also with a (guarded)
# large array next to them. Sources with at least this many bytes in small
# private arrays (16 to 127 bytes each) have those guarded, too. The total is an
# empirical margin below the smallest known failure, not a known compiler limit.
CROWD_MIN_ARRAY_BYTES = 16
CROWD_MIN_TOTAL_BYTES = 144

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
    "size_t": 8,
    "ptrdiff_t": 8,
    "unsigned": 4,
}
_NATIVE_VEC = re.compile(
    r"(?:packed_)?(float|int|uint|half|short|ushort|char|uchar|bool|long|ulong)([234])(?:x([234]))?$"
)
_VEC_TEMPLATE = re.compile(r"^(?:metal\s*::\s*)?(?:vec|packed_vec)\s*<\s*(\w+)\s*,\s*([234])\s*>$")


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


def _small_arrays_crowded(source: str) -> bool:
    """Whether the small private arrays / array-holding structs of ``source``
    add up to :data:`CROWD_MIN_TOTAL_BYTES`."""
    structs = _struct_sizes(source)
    total = 0
    for m in _DECL.finditer(_STRUCT_DEF.sub("", source)):
        t = _scalar_type_bytes(m.group("type"), structs)
        if t is None:
            continue
        size, aggregate = t
        if m.group("dims"):
            size *= _dims_count(m.group("dims"))
            aggregate = True
        if aggregate and CROWD_MIN_ARRAY_BYTES <= size < GUARD_MIN_AGGREGATE_BYTES:
            total += size
    return total >= CROWD_MIN_TOTAL_BYTES


def _guard_min_bytes(mode: str, source: str) -> int:
    """Size from which private arrays of ``source`` are guarded, 0 for none."""
    if mode == "off":
        return 0
    if _small_arrays_crowded(source):
        return CROWD_MIN_ARRAY_BYTES
    return GUARD_MIN_AGGREGATE_BYTES if mode in ("all", "force") or needs_guard(source) else 0


def needs_guard(source: str) -> bool:
    largest, _total = private_aggregates(source)
    if largest >= GUARD_MIN_AGGREGATE_BYTES:
        return True
    # Declarations the simple census does not see (nested structs, several
    # declarators, macro sizes, ...) and Warp math structs indexed in place.
    clean = _strip_comments(source)
    types = _Types(clean)
    big = types.aggregates(GUARD_MIN_AGGREGATE_BYTES)
    math = types.large_math()
    copied = types.copied()
    if any(types.size(typ) * types.count(dims) >= GUARD_MIN_AGGREGATE_BYTES for _a, _n, typ, dims in types.inline_vars):
        return True
    for m in re.finditer(r"(?m)^[ \t]*#[ \t]*define[ \t]+\w+(?:\([^)]*\))?((?:[^\n]*\\\n)*[^\n]*)", clean):
        text = m.group(1).replace("\\", " ").strip().rstrip(";") + ";"
        if any(types.size(t) * types.count(d) >= _HAND_UNROLL_MIN_BYTES for t, d in _body_arrays(types, text).values()):
            return True
    for func, _params, open_at, close_at in _functions(clean):
        body = clean[open_at + 1 : close_at]
        if _struct_vars(big, body):
            return True
        if _stale_copies(types, copied, "" if _WARP_HELPER.match(func) else body):
            return True
        for name in _struct_vars([] if _WARP_HELPER.match(func) else math, body):
            if re.search(rf"(?<![\w.>]){name}\s*\.\s*\w+\s*\[", body):
                return True
        if any(types.size(t) >= GUARD_MIN_AGGREGATE_BYTES for t in _std_arrays(body).values()):
            return True
        arrays = _body_arrays(types, body)
        if any(types.size(t) * types.count(dims) >= GUARD_MIN_AGGREGATE_BYTES for t, dims in arrays.values()):
            return True
        if _wide_casts(types, body, arrays):
            return True
    return False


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


def _apply(source: str, mode: str, min_bytes: int = GUARD_MIN_AGGREGATE_BYTES) -> str:
    if mode == "force":
        return disable_unrolling(source, override_hints=True)
    return opaque_indices(source, min_bytes)


def guard(source: str, name: str = "") -> str:
    """Return the source to hand to Apple's compiler (see module docstring)."""
    mode = _mode()
    min_bytes = _guard_min_bytes(mode, source)
    guarded = min_bytes > 0 and _selected(name, source, mode == "force")
    _log(name, source, guarded)
    return _apply(source, mode, min_bytes) if guarded else source


def guard_parts(header: str, source: str, name: str = "") -> tuple[str, str]:
    """:func:`guard` for a kernel given as separate helper header and body
    (the MLX ``metal_kernel`` path); the rule looks at both together."""
    mode = _mode()
    min_bytes = _guard_min_bytes(mode, header + "\n" + source)
    guarded = min_bytes > 0 and _selected(name, header + "\n" + source, mode == "force")
    _log(name, header + "\n" + source, guarded)
    if not guarded:
        return header, source
    if mode == "force":
        return disable_unrolling(header, True), disable_unrolling(source, True)
    # MLX wraps the body into its own kernel function: transform both parts
    # as one text, then split them again.
    sep = "\n//__WP_MLX_BODY__\n"
    both = opaque_indices(header + sep + "void __wp_mlx_body() {\n" + source + "\n}\n", min_bytes)
    h, _, b = both.partition(sep)
    b = b[b.index("{\n") + 2 : b.rstrip().rindex("}")]
    return h, b


# ---------------------------------------------------------------------------
# Opaque indexing
# ---------------------------------------------------------------------------

OPAQUE_ZERO = "__wp_oz"
_OPAQUE_HELPER = (
    "static inline __attribute__((always_inline)) int __wp_opaque_zero() {\n    volatile int z = 0;\n    return z;\n}\n"
)
_REF_HELPER = "".join(
    f"template <typename T>\nstatic inline __attribute__((always_inline)) {q}thread T& __wp_opaque_ref({q}thread T& x, int z) {{\n"
    f"    return *({q}thread T*)(({q}thread uchar*)(&x) + z);\n}}\n"
    for q in ("", "const ")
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


# Braces, and the text in which a brace does not count (comments, strings,
# preprocessor lines with continuations).
_BRACE_TOKEN = re.compile(
    r"//[^\n]*|/\*.*?(?:\*/|\Z)|\"(?:\\.|[^\"\\])*\"|^[ \t]*#(?:\\.|[^\n\\])*|[{}]", re.DOTALL | re.MULTILINE
)


def _function_bodies(source: str) -> list[tuple[int, int, int]]:
    """``(params_open, body_open, body_close)`` indices (the ``(`` of the
    parameter list and the braces of the body) of the top-level function
    definitions in ``source``."""
    bodies: list[tuple[int, int, int]] = []
    depth = 0
    open_at = params_at = -1
    for m in _BRACE_TOKEN.finditer(source):
        token = m.group(0)
        if token == "{":
            if depth == 0:
                params_at = _parameters_before(source, m.start())
                open_at = m.start() if params_at >= 0 else -1
            depth += 1
        elif token == "}":
            depth -= 1
            if depth == 0 and open_at >= 0:
                bodies.append((params_at, open_at, m.start()))
                open_at = -1
    return bodies


def _parameters_before(source: str, brace: int) -> int:
    """Index of the ``(`` of the parameter list if ``brace`` opens a function body, else -1."""
    k = brace - 1
    while k >= 0 and source[k].isspace():
        k -= 1
    if k < 0 or source[k] != ")":
        return -1
    depth = 0
    while k >= 0:
        if source[k] == ")":
            depth += 1
        elif source[k] == "(":
            depth -= 1
            if depth == 0:
                break
        k -= 1
    before = source[max(0, k - 200) : k]
    word = re.search(r"([A-Za-z_]\w*)\s*$", before)
    if (word and word.group(1) not in _KEYWORDS) or re.search(r"\boperator\s*[^\w\s(]+\s*$", before):
        return k
    return -1


# ---------------------------------------------------------------------------
# Access analysis
# ---------------------------------------------------------------------------
# Apple's bug does not care how the constant index is spelled, so the rewrite
# follows an aggregate through nested structs, pointers and references:
# subscripts of the object itself are rewritten in place, and an array that
# decays to a pointer (``f(b, 3)``, ``p = b``, ``*(b + 3)``) becomes
# ``(b + __wp_oz)``, which makes every later constant offset from it run-time
# as well. What cannot be followed raises (:func:`_refuse`).

# In a function with a hand-written ``#pragma unroll``, arrays up to this size
# (32 floats, not affected by the stale-load bug) stay in registers as the
# author intended; larger ones are guarded like everywhere else.
_HAND_UNROLL_MIN_BYTES = 132
# A struct copy reads stale values from 17 32-bit elements on (vector loads at
# constant offsets), scalar loads only from 33 on.
_COPY_MIN_BYTES = 68
# Array sizes that cannot be resolved (template parameter, unknown macro).
_UNKNOWN_COUNT = 1 << 16

_STRUCT_HEAD = re.compile(r"\b(?:struct|class|union)\s+(\w+)\s*(?::[^;{(]*)?\{")
# ``typedef T X[N];`` / ``using X = T[N];`` (also ``template <..> using``).
_ALIAS = re.compile(
    r"\btypedef\s+(?P<t1>[A-Za-z_][\w:]*(?:\s*<[^<>;{}]*>)?(?:\s+int)?)\s+(?P<n1>\w+)\s*(?P<d1>(?:\[[^\[\]]*\]\s*)*);"
    r"|\busing\s+(?P<n2>\w+)\s*=\s*(?P<t2>[A-Za-z_][\w:]*(?:\s*<[^<>;{}]*>)?(?:\s+int)?)\s*(?P<d2>(?:\[[^\[\]]*\]\s*)*);"
)
_NAMESPACE = re.compile(r"\bnamespace\b[^;{}()]*\{")
_STD_ARRAY = re.compile(r"^(?:metal::)?array\s*<\s*(.+?)\s*,\s*([^,<>]+)>$")
_CONST_DEF = re.compile(
    r"(?m)^[ \t]*#[ \t]*define[ \t]+(\w+)[ \t]+([^\n]+)$"
    r"|\b(?:constant|constexpr|const)\s+(?:constant\s+|constexpr\s+|const\s+|static\s+)*(?:int|uint|size_t|short|ushort)\s+"
    r"(\w+)\s*=\s*([^;,]+);"
)
# Any declaration statement with at least one ``name[...]`` or std-style
# ``array<T, N>`` declarator that ``_DECL`` may not understand: several
# declarators, namespaced types, sizes that are not plain numbers, references.
_WIDE_DECL = re.compile(
    r"(?:^|(?<=[;{}(]))[ \t]*(?P<quals>(?:(?:const|thread|volatile|threadgroup|constant|device|static|constexpr)\s+)*)"
    r"(?!(?:return|using|typedef|struct|else|goto|case|if|for|while|do|switch|delete|new|template|public|private)\b)"
    r"(?P<type>[A-Za-z_]\w*(?:\s*::\s*\w+)*(?:\s*<[^;<>{}()]*>)?)\s*(?P<rest>[\s(&]\s*[&A-Za-z_(][^;{}]*(?:\{[^;{}]*\}[^;{}]*)*);",
    re.MULTILINE,
)
_DECLARATOR = re.compile(r"^\s*(?P<name>[A-Za-z_]\w*)\s*(?P<dims>(?:\[[^\[\]]*\]\s*)*)(?:=.*|\{.*)?$", re.DOTALL)
_ARRAY_REF = re.compile(r"(?P<type>[A-Za-z_][\w:]*)\s*\(\s*&\s*(?P<name>\w+)\s*\)\s*(?P<dims>(?:\[[^\[\]]*\]\s*)+)")
# Functions of Warp's own MSL runtime (``wp_mat_mul_...``, operators).
_WARP_HELPER = re.compile(r"(?:adj_)?wp_|operator\b|$")
_NOT_PRIVATE = re.compile(r"\b(?:threadgroup|constant|device|static)\b")


def _refuse(what: str):
    from warp._src.codegen_metal import MetalCodegenError  # noqa: PLC0415

    raise MetalCodegenError(
        f"Metal shader source: {what}. Apple's compiler silently returns wrong values for private arrays of more "
        "than 32 32-bit elements accessed at constant indices, and Warp cannot rewrite this access to avoid it "
        "(see warp/_src/metal_unroll_guard.py). Index the array directly in the function that declares it, make it "
        f"smaller, or opt the source out with a '{EXEMPT_MARKER}' comment after checking its results."
    )


def _strip_comments(text: str) -> str:
    """``text`` with comments blanked out and a few spellings the patterns below
    do not know replaced (same length and offsets)."""

    def blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))

    if "//" in text or "/*" in text:
        text = re.sub(r"//[^\n]*|/\*.*?\*/", blank, text, flags=re.DOTALL)
    if "unsigned" in text:
        text = re.sub(r"\bunsigned\s+(?:int|char|short|long)\b", _unsigned, text)
    if "switch" in text:  # a declaration may follow a label
        text = re.sub(r"\b(?:default|case\s+(?:\w|::)+)\s*:(?!:)", lambda m: m.group(0)[:-1] + ";", text)
    return text


def _unsigned(m: re.Match[str]) -> str:
    return ("u" + m.group(0).split()[-1]).ljust(len(m.group(0)))


def _split_top(text: str) -> list[str]:
    """Split at commas outside brackets."""
    out, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            out.append(text[start:i])
            start = i + 1
    out.append(text[start:])
    return out


class _Struct:
    """Members of a struct: name -> (type, array dims or "")."""

    def __init__(self, members: dict[str, tuple[str, str]], indexed_in_method: str | None):
        self.members = members
        self.indexed_in_method = indexed_in_method


class _Types:
    """Sizes and members of the types of one (comment-free) source."""

    def __init__(self, source: str):
        self.consts: dict[str, str] = {}
        for m in _CONST_DEF.finditer(source):
            self.consts[m.group(1) or m.group(3)] = (m.group(2) or m.group(4)).strip()
        self.structs: dict[str, _Struct] = {}
        for m in _STRUCT_HEAD.finditer(source):
            end = _match_brace(source, m.end() - 1)
            if end > 0 and m.group(1) not in self.structs:
                self.structs[m.group(1)] = self._parse_struct(source[m.end() : end])
        self.aliases: dict[str, tuple[str, str]] = {}
        for m in _ALIAS.finditer(source):
            name, typ, dims = (m.group(k + ("1" if m.group("n1") else "2")) for k in "ntd")
            if name != typ and name not in self.structs:
                self.aliases[name] = (typ, dims.strip())
        self._sizes: dict[str, int] = {}
        # Variables declared together with their struct (``struct { .. } q;``).
        self.inline_vars: list[tuple[int, str, str, str]] = []  # offset, name, type, dims
        for m in re.finditer(r"\b(?:struct|class|union)\s*(\w*)\s*\{", source):
            end = _match_brace(source, m.end() - 1)
            after = re.match(r"[ \t\n]*([A-Za-z_][^;(){}]*);", source[end + 1 :]) if end > 0 else None
            if after is None:
                continue
            name = m.group(1) or f"__wp_anonymous_{m.start()}"
            self.structs.setdefault(name, self._parse_struct(source[m.end() : end]))
            typedef = re.search(r"\btypedef\s+$", source[max(0, m.start() - 40) : m.start()])
            for part in _split_top(after.group(1)):
                d = _DECLARATOR.match(part)
                if d is None:
                    continue
                if typedef:
                    self.aliases[d.group("name")] = (name, d.group("dims").strip())
                else:
                    self.inline_vars.append((end, d.group("name"), name, d.group("dims").strip()))

    @staticmethod
    def _parse_struct(body: str) -> _Struct:
        methods: list[str] = []
        flat: list[str] = []
        pos = 0
        while True:
            k = body.find("{", pos)
            end = _match_brace(body, k) if k >= 0 else -1
            if end < 0:
                flat.append(body[pos:])
                break
            nested = _STRUCT_HEAD.search(body, pos, k + 1)
            if nested is not None and nested.end() == k + 1:
                # ``struct A { ... } a;``: the declarators follow the brace.
                flat.append(body[pos : nested.start()] + ";" + nested.group(1) + " ")
            else:
                flat.append(body[pos:k] + ";")
                methods.append(body[k + 1 : end])
            pos = end + 1
        members: dict[str, tuple[str, str]] = {}
        text = re.sub(r"\balignas\s*\([^()]*\)|\b(?:public|private|protected)\s*:", "", "".join(flat))
        for stmt in map(str.strip, re.sub(r"\b(?:unsigned|signed)\s+int\b", "int", text).split(";")):
            m = re.match(r"^(?:const\s+)?([A-Za-z_][\w:]*(?:\s*<[^<>]*>)?)\s+(?=[A-Za-z_])([^()&*]*)$", stmt, re.DOTALL)
            if m is None:
                continue
            for part in _split_top(m.group(2)):
                d = _DECLARATOR.match(part)
                if d is not None:
                    members[d.group("name")] = (m.group(1), d.group("dims").strip())
        arrays = [n for n, (_t, dims) in members.items() if dims]
        hit = None
        if arrays:
            pat = re.compile(r"(?<![\w.])(?:this\s*->\s*)?(" + "|".join(map(re.escape, arrays)) + r")\s*\[")
            hit = next((m.group(1) for b in methods for m in pat.finditer(b)), None)
        return _Struct(members, hit)

    def count(self, dims: str) -> int:
        n = 1
        for d in re.findall(r"\[([^\[\]]*)\]", dims):
            n *= self._int(d.strip())
        return n

    def _int(self, expr: str, depth: int = 0) -> int:
        for _ in range(8):
            new = re.sub(
                r"[A-Za-z_]\w*",
                lambda m: f"({self.consts[m.group(0)]})" if m.group(0) in self.consts else m.group(0),
                expr,
            )
            if new == expr:
                break
            expr = new
        if not re.fullmatch(r"[\d\s()+*/%<>-]+", expr) or "**" in expr or len(expr) > 200:
            return _UNKNOWN_COUNT
        try:
            return int(eval(expr.replace("/", "//"), {"__builtins__": {}}))  # digits and operators only
        except Exception:
            return _UNKNOWN_COUNT

    def base(self, name: str) -> str:
        """The name a type is known by: aliases resolved, namespaces and the
        arguments of template structs dropped."""
        for _ in range(8):
            if "<" not in name:
                name = re.sub(r"\s+", "", name).rsplit("::", 1)[-1]
            else:
                name = re.sub(r"\s+", " ", name).strip()
                head = name.split("<", 1)[0].strip().rsplit("::", 1)[-1]
                if head in self.structs or head in self.aliases:
                    name = head
            alias = self.aliases.get(name)
            if alias is None or alias[1]:
                break
            name = alias[0]
        return name

    def array_alias(self, name: str) -> tuple[str, str] | None:
        """``(element type, dims)`` if ``name`` is an alias of an array type."""
        alias = self.aliases.get(self.base(name))
        return alias if alias is not None and alias[1] else None

    def size(self, name: str, seen: tuple[str, ...] = ()) -> int:
        """Bytes of a type; an unknown one counts as one 32-bit scalar."""
        name = self.base(name)
        known = _scalar_type_bytes(name, {})
        if known is not None:
            return known[0]
        m = _VEC_TEMPLATE.match(name)
        if m is not None:
            return self.size(m.group(1), seen) * int(m.group(2))
        m = _STD_ARRAY.match(name)
        if m is not None:
            return self.size(m.group(1), seen) * self._int(m.group(2).strip())
        if name in self.aliases and name not in seen:
            typ, dims = self.aliases[name]
            return self.size(typ, (*seen, name)) * self.count(dims)
        if name not in self.structs or name in seen:
            return 4
        if name not in self._sizes:
            self._sizes[name] = sum(
                self.size(t, (*seen, name)) * self.count(dims) for t, dims in self.structs[name].members.values()
            )
        return self._sizes[name]

    def aggregates(self, min_bytes: int) -> list[str]:
        """Array-holding structs of at least ``min_bytes``."""
        return [t for t in (*self.structs, *self.aliases) if self.size(t) >= min_bytes and self.holds_array(t)]

    def large_math(self) -> list[str]:
        """Warp vector / matrix structs of more than 32 32-bit elements."""
        return [t for t in self.structs if _SMALL_MATH_STRUCT.match(t) and self.size(t) >= _HAND_UNROLL_MIN_BYTES]

    def copied(self) -> list[str]:
        """Structs with arrays (Warp's math structs too) large enough for a stale copy."""
        return [
            t
            for t in (*self.structs, *self.aliases)
            if self.size(t) >= _COPY_MIN_BYTES and (_SMALL_MATH_STRUCT.match(t) or self.holds_array(t))
        ]

    def holds_array(self, name: str, seen: tuple[str, ...] = ()) -> bool:
        """Whether a type is (or contains) an array, Warp's math structs aside."""
        name = self.base(name)
        if _STD_ARRAY.match(name) or self.array_alias(name):
            return True
        if name not in self.structs or name in seen or _SMALL_MATH_STRUCT.match(name):
            return False
        return any(dims or self.holds_array(t, (*seen, name)) for t, dims in self.structs[name].members.values())


def _match_brace(source: str, open_idx: int) -> int:
    depth = 0
    for m in re.compile(r"[{}]").finditer(source, open_idx):
        depth += 1 if m.group(0) == "{" else -1
        if depth == 0:
            return m.start()
    return -1


def _body_arrays(types: _Types, body: str) -> dict[str, tuple[str, str]]:
    """Private arrays declared in ``body`` (comment-free): name -> (type, dims).

    Array references ``T (&r)[N] = b`` count as arrays of their own."""
    found: dict[str, tuple[str, str]] = {}
    for m in _DECL.finditer(body):
        if m.group("dims"):
            found[m.group("name")] = (m.group("type"), m.group("dims"))
    for m in _WIDE_DECL.finditer(body):
        if _NOT_PRIVATE.search(m.group("quals")) or "[" not in m.group("rest"):
            continue
        for part in _split_top(m.group("rest")):
            d = _DECLARATOR.match(part)
            if d is not None and d.group("dims"):
                found.setdefault(d.group("name"), (m.group("type"), d.group("dims")))
    for m in _ARRAY_REF.finditer(body):
        if not re.search(r"\b(?:threadgroup|constant|device)\b[^;{},]*$", body[: m.start()][-80:]):
            found.setdefault(m.group("name"), (m.group("type"), m.group("dims")))
    return found


# ``(thread float4*)b``, ``(thread Q*)&b[0]``, ``reinterpret_cast<thread float4*>(b)``
_CAST = re.compile(
    r"(?:\(\s*(?:const\s+)?thread\s+(?:const\s+)?(?P<t1>\w+)\s*\*\s*\)|<\s*(?:const\s+)?thread\s+(?P<t2>\w+)\s*\*\s*>)"
    r"[\s(]*(?P<addr>&?)\s*(?P<name>[A-Za-z_]\w*)\b"
)


def _wide_casts(types: _Types, body: str, arrays: dict[str, tuple[str, str]]) -> list[tuple[int, int, bool]]:
    """Where ``body`` casts an array of 17+ 32-bit elements to a pointer to a
    type wider than a scalar: such loads go stale from 17 elements on, not 33.
    ``(name start, name end, is ``&name[..]``)``"""
    out = []
    for m in _CAST.finditer(body):
        typ, dims = arrays.get(m.group("name"), ("", ""))
        if dims and types.size(typ) * types.count(dims) >= _COPY_MIN_BYTES:
            target = m.group("t1") or m.group("t2")
            if _SCALAR_BYTES.get(target) is None:
                out.append((m.start("name"), m.end("name"), bool(m.group("addr"))))
    return out


def _stale_copies(types: _Types, structs: list[str], body: str) -> dict[str, str]:
    """Locals of the types ``structs`` that ``body`` indexes at run time and also
    uses as a whole (copy, by-value argument, ...): name -> type."""
    out = {}
    for name, (typ, pointer) in _struct_vars(structs, body).items():
        if pointer or not re.search(rf"(?<![\w.>]){name}\s*(?:\.\s*\w+\s*)+\[(?!\s*\w*\d\s*\])", body):
            continue
        if _SMALL_MATH_STRUCT.match(types.base(typ)):
            # Their by-value helpers compile correctly, only plain copies do not.
            if re.search(rf"(?<![=!<>])=\s*{name}\s*;", body):
                out[name] = typ
            continue
        for m in re.finditer(rf"(?<![\w.>]){name}\b(?!\s*(?:\.|\[|->|=(?!=)))", body):
            if not _is_declarator(body, m.start(), m.end()):
                out[name] = typ
                break
    return out


def _std_arrays(text: str) -> dict[str, str]:
    """Variables of type ``metal::array<T, N>``: name -> type."""
    pat = r"((?:metal::)?\barray\s*<[^<>;]*>)\s*&?\s*(\w+)\s*(?=[;={,)])"
    return {m.group(2): m.group(1) for m in re.finditer(pat, text)}


def _scalar_names(body: str) -> set[str]:
    """Names ``body`` (comment-free) also declares without array dims."""
    names: set[str] = set()
    for m in _WIDE_DECL.finditer(body):
        for part in _split_top(m.group("rest")):
            d = _DECLARATOR.match(part.lstrip("&* \t\n"))
            if d is not None and not d.group("dims"):
                names.add(d.group("name"))
    return names


def _struct_vars(names: list[str], text: str) -> dict[str, tuple[str, bool]]:
    """Variables / parameters of the struct types ``names`` in ``text``:
    name -> (type, is_pointer). Other address spaces are left out."""
    if not names:
        return {}
    pat = re.compile(
        r"(?P<quals>(?:\b(?:const|thread|threadgroup|device|constant|static)\s+)*)"
        r"\b(?P<type>"
        + "|".join(sorted(map(re.escape, names), key=len, reverse=True))
        + r")\b(?:\s*<[^<>;{}()]*>)?(?P<post>(?:\s*\b(?:const|thread|threadgroup|device|constant)\b)*)\s*(?P<ptr>[&*]?)\s*"
        r"(?!operator\b)(?P<name>[A-Za-z_]\w*)\s*(?=[;=,){]|\[|$)(?P<more>(?:\s*,\s*[A-Za-z_]\w*\s*(?=[;,]))*)"
    )
    out: dict[str, tuple[str, bool]] = {}
    for m in pat.finditer(text):
        if _NOT_PRIVATE.search(m.group("quals") + m.group("post")):
            continue
        for name in [m.group("name"), *re.findall(r"\w+", m.group("more"))]:
            out[name] = (m.group("type"), m.group("ptr") == "*")
    grow = bool(out)
    while grow:
        grow = False
        for m in re.finditer(r"\bauto\s*&?\s*([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*;", text):
            if m.group(2) in out and m.group(1) not in out:
                out[m.group(1)] = out[m.group(2)]
                grow = True
    return out


class _BodyRewriter:
    """Collects the edits of one function body (see the section comment)."""

    def __init__(
        self,
        types: _Types,
        callees: dict[str, list[list[str]]],
        body: str,
        min_bytes: int,
    ):
        self.types = types
        self.callees = callees
        self.text = _strip_comments(body)
        self.source = body
        self.min_bytes = min_bytes
        self.shadowed: set[str] = set()
        self.edits: dict[int, tuple[int, str]] = {}  # start -> (end, replacement), zero-width inserts included

    def insert(self, at: int, text: str) -> None:
        old = self.edits.get(at)
        self.edits[at] = (at, (old[1] if old else "") + text)

    def subscript(self, open_idx: int) -> None:
        end = _match_bracket(self.text, open_idx)
        if end >= 0:
            self.insert(open_idx + 1, "(")
            self.insert(end, f") + {OPAQUE_ZERO}")

    def _skip_space(self, i: int) -> int:
        while i < len(self.text) and self.text[i].isspace():
            i += 1
        return i

    def _call_of(self, at: int) -> tuple[str, int] | None:
        """``(callee, argument index)`` if ``at`` starts a call argument."""
        depth, arg, i = 0, 0, at - 1
        while i >= 0 and self.text[i] not in ";{}":
            ch = self.text[i]
            if ch in ")]":
                depth += 1
            elif ch in "([":
                if depth == 0:
                    if ch == "[":
                        return None
                    m = re.search(r"([A-Za-z_]\w*)\s*(?:<[^<>;]*>)?\s*$", self.text[max(0, i - 200) : i])
                    return (m.group(1), arg) if m and m.group(1) not in _KEYWORDS else None
                depth -= 1
            elif ch == "," and depth == 0:
                arg += 1
            i -= 1
        return None

    def decay(self, start: int, end: int, name: str, size: int) -> None:
        """An array of ``size`` bytes used without a subscript: a pointer from here on."""
        # Up to 32 elements a constant index reads correctly: leave as is.
        refuse = _refuse if size >= _HAND_UNROLL_MIN_BYTES else (lambda what: None)
        if name in self.shadowed:
            return refuse(f"uses '{name}' both for a private array and for another variable of the same function")
        before = self.text[:start].rstrip()
        if re.search(r"\bsizeof\s*\(?$", before):
            return None
        if before.endswith("&") and not before.endswith("&&"):
            return refuse(f"takes the address of the whole private array '{name}'")
        if re.search(r"&\s*\(?\s*\w+\s*\)?\s*(?:\[[^\[\]]*\]\s*)*=$", before):
            if re.search(r"&\s*\w+\s*\)\s*(?:\[[^\[\]]*\]\s*)+=$", before):
                return None  # ``T (&r)[N] = b``: r is guarded as an array itself
            return refuse(f"binds a reference to the private array '{name}'")
        call = self._call_of(start)
        if call is not None and re.fullmatch(r"\s*[,)].*", self.text[end : end + 40], re.DOTALL):
            params = [p[call[1]] for p in self.callees.get(call[0], ()) if len(p) > call[1]]
            refs = [p for p in params if "&" in p]
            if refs:
                if len(refs) != len(params) or not all(_ARRAY_REF.search(p) for p in refs):
                    return refuse(f"passes the private array '{name}' by reference to '{call[0]}'")
                return None  # ``T (&p)[N]``: guarded inside the callee
        self.insert(start, "(")
        self.insert(end, f" + {OPAQUE_ZERO})")
        return None

    def whole(self, start: int, end: int, typ: str) -> None:
        """A struct of ``typ`` used as a whole: copied, passed, returned, address taken.

        The compiler lowers a copy to constant-offset vector loads, stale from
        17 32-bit elements on, and forwards the original address into inlined
        callees. ``__wp_opaque_ref`` adds the opaque zero to that address in
        bytes; indexing the object (``&q + __wp_oz``) is not enough, because the
        compiler may assume the index of a single object to be zero."""
        if self.types.size(typ) < _COPY_MIN_BYTES:
            return
        before = self.text[:start].rstrip()
        after = self.text[end : end + 40].lstrip()
        if re.search(r"\bsizeof\s*\(?$", before) or re.match(r"=(?!=)", after):
            return
        if (not before or before[-1] in ";{}") and after.startswith(";"):
            return  # a bare ``q;`` statement
        call = self._call_of(start) if after[:1] in (",", ")") else None
        if call is not None:
            params = [p[call[1]] for p in self.callees.get(call[0], ()) if len(p) > call[1]]
            if params and all("&" in p and self.types.base(typ) in re.findall(r"\w+", p) for p in params):
                return  # by reference to a function that is guarded itself (BVH traversals stay in registers)
        self.insert(start, "__wp_opaque_ref(")
        self.insert(end, f", {OPAQUE_ZERO})")

    def chain(self, start: int, pos: int, name: str, typ: str, dims: str, pointer: bool) -> None:
        """Follow ``name[..].member[..]`` from ``pos`` to the first array it indexes."""
        while True:
            pos = self._skip_space(pos)
            ch = self.text[pos : pos + 1]
            if ch == "[":
                if dims or pointer or _STD_ARRAY.match(self.types.base(typ)):
                    self.subscript(pos)
                    end = _match_bracket(self.text, pos) + 1
                    if dims.count("[") <= 1 and end and self.types.base(typ) in self.types.structs:
                        rest = self.text[self._skip_space(end) :][:1]
                        if rest in (",", ")", ";") and not _SMALL_MATH_STRUCT.match(self.types.base(typ)):
                            self.whole(start, end, typ)
                return
            if ch == ".":
                pos += 1
            elif self.text.startswith("->", pos):
                pos += 2
            else:
                if dims:
                    end = len(self.text[:pos].rstrip())
                    self.decay(start, end, name, self.types.size(typ) * self.types.count(dims))
                elif not pointer:
                    self.whole(start, len(self.text[:pos].rstrip()), typ)
                return
            m = re.compile(r"\s*(\w+)").match(self.text, pos)
            struct = self.types.structs.get(self.types.base(typ))
            if m is None or struct is None or m.group(1) not in struct.members:
                return
            pos = m.end()
            name = f"{name}.{m.group(1)}"
            typ, dims = struct.members[m.group(1)]
            alias = self.types.array_alias(typ)
            if alias is not None:
                typ, dims = alias[0], dims + alias[1]
            pointer = False
            if self.types.size(typ) < _COPY_MIN_BYTES and not dims:
                return

    def result(self) -> str:
        if not self.edits:
            return self.source
        out, pos = [], 0
        for at in sorted(self.edits):
            out.append(self.source[pos:at])
            out.append(self.edits[at][1])
            pos = at
        out.append(self.source[pos:])
        return "".join(out)


def _functions(source: str) -> list[tuple[str, str, int, int]]:
    """``(name, parameters, body_open, body_close)`` of the functions at namespace scope."""
    out = []
    if "namespace" in source:
        for m in _NAMESPACE.finditer(_strip_comments(source)):
            end = _match_brace(source, m.end() - 1)
            if end > 0:  # same length: offsets stay valid
                source = source[: m.end() - 1] + ";" + source[m.end() : end] + ";" + source[end + 1 :]
    for params_at, open_at, close_at in _function_bodies(source):
        m = re.search(r"([A-Za-z_]\w*)\s*$", source[max(0, params_at - 200) : params_at]) if params_at >= 0 else None
        params = source[params_at:open_at] if params_at >= 0 else ""
        out.append((m.group(1) if m else "", params, open_at, close_at))
    return out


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
    body gets its own ``__wp_oz``. Arrays that reach other functions or
    pointers carry the opaque offset with them. Raises ``MetalCodegenError``
    for the accesses that cannot be rewritten."""
    clean = _strip_comments(source)
    types = _Types(clean)
    functions = _functions(source)
    callees: dict[str, list[list[str]]] = {}
    for name, params, _open, _close in functions:
        callees.setdefault(name, []).append(_split_top(params.strip()[1:-1]))
    macros = [
        (m.group(1), m.group(2))
        for m in re.finditer(r"(?m)^[ \t]*#[ \t]*define[ \t]+(\w+(?:\([^)]*\))?)((?:[^\n]*\\\n)*[^\n]*)", clean)
    ]
    math_structs = types.large_math()
    copied = types.copied()
    # Smaller structs (Warp's tiles of 17 to 31 elements) are guarded, too, once
    # a function indexes one at run time and copies it. All of them and in every
    # function: an object that is guarded at some places only can go stale at the others.
    struct_bytes = min_bytes
    if min_bytes > _COPY_MIN_BYTES:
        small = [t for t in copied if not _SMALL_MATH_STRUCT.match(t)]
        if any(_stale_copies(types, small, clean[open_at + 1 : close_at]) for _f, _p, open_at, close_at in functions):
            struct_bytes = _COPY_MIN_BYTES
    hand_unrolled = types.aggregates(max(min_bytes, _HAND_UNROLL_MIN_BYTES))
    guarded = types.aggregates(struct_bytes)
    _refuse_macro_arrays(types, macros, functions, clean)
    pieces: list[str] = []
    pos = 0
    for func, params, open_at, close_at in functions:
        body = source[open_at + 1 : close_at]
        low = max(min_bytes, _HAND_UNROLL_MIN_BYTES) if _HAND_UNROLL.search(body) else min_bytes
        rw = _BodyRewriter(types, callees, body, low)
        clean_params = _strip_comments(params)
        variables: dict[str, tuple[str, str, bool]] = {}
        for var, (declared_type, pointer) in _struct_vars(
            guarded if low == min_bytes else hand_unrolled, clean_params + "\n" + rw.text
        ).items():
            alias = types.array_alias(declared_type)
            if alias is not None and not pointer:
                variables[var] = (alias[0], alias[1], False)
                continue
            typ = types.base(declared_type)
            variables[var] = (typ, "", pointer)
            hit = types.structs[typ].indexed_in_method if typ in types.structs else None
            if (
                hit is not None
                and types.size(types.structs[typ].members[hit][0]) * types.count(types.structs[typ].members[hit][1])
                >= _HAND_UNROLL_MIN_BYTES
            ):
                _refuse(f"a member function of 'struct {typ}' indexes its array '{hit}'")
        # Warp's math structs are read through by-value helpers, which compile
        # correctly (and must stay cheap: Kamino's hot kernels are full of
        # them). Kernels and hand-written functions that subscript such a
        # local directly are at risk like any other array.
        for var, (typ, pointer) in _struct_vars([] if _WARP_HELPER.match(func) else math_structs, rw.text).items():
            if not pointer:
                variables.setdefault(var, (typ, "", False))
        for at, var, typ, dims in types.inline_vars:
            if open_at < at < close_at and types.size(typ) * types.count(dims) >= low:
                variables[var] = (typ, dims, False)
        arrays = _body_arrays(types, rw.text)
        for m in _ARRAY_REF.finditer(clean_params):
            if not re.search(r"\b(?:threadgroup|constant|device)\b[^,(]*$", clean_params[: m.start()]):
                arrays.setdefault(m.group("name"), (m.group("type"), m.group("dims")))
        for var, typ in _std_arrays(clean_params + "\n" + rw.text).items():
            if types.size(typ) >= low:
                variables.setdefault(var, (typ, "", False))
        for var, (typ, dims) in arrays.items():
            if types.size(typ) * types.count(dims) >= low:
                variables[var] = (typ, dims, False)
        for start, end, address in _wide_casts(types, rw.text, arrays):
            if rw.text[start:end] in variables:
                continue  # followed below
            if address:
                rw.subscript(rw._skip_space(end))
            else:
                rw.insert(start, "(")
                rw.insert(end, f" + {OPAQUE_ZERO})")
        for var, typ in _stale_copies(types, copied, "" if _WARP_HELPER.match(func) else rw.text).items():
            variables.setdefault(var, (types.base(typ), "", False))
        if not variables and not rw.edits:
            continue
        for macro, text in macros:
            if not re.search(rf"\b{re.escape(macro.split('(')[0])}\b", rw.text):
                continue
            for var, (typ, dims, _p) in variables.items():
                if types.size(typ) * (types.count(dims) if dims else 1) < _HAND_UNROLL_MIN_BYTES:
                    continue
                if re.search(rf"(?<![\w.>]){re.escape(var)}\s*(?:\[|\.|->)", text):
                    _refuse(f"macro '{macro}' indexes the private array '{var}'")
        rw.shadowed = _scalar_names(rw.text) & {var for var, (_t, dims, _p) in variables.items() if dims}
        declared = {m.start("name") for m in _DECL.finditer(rw.text)}
        names = "|".join(sorted(map(re.escape, variables), key=len, reverse=True)) or r"(?!)"
        for m in re.finditer(rf"(?<![\w.>])(?:{names})\b", rw.text):
            var = m.group(0)
            typ, dims, pointer = variables[var]
            before = rw.text[: m.start()].rstrip()
            word = re.search(r"([A-Za-z_]\w*|[>&*,(])$", before[-64:])
            if m.start() in declared or _is_declarator(rw.text, m.start(), m.end()):
                continue
            end = m.end()
            if word and word.group(1) == "*" and before[:-1].rstrip().endswith("(") and pointer:
                close = rw._skip_space(end)  # ``(*p).member``
                end = close + 1 if rw.text[close : close + 1] == ")" else end
                pointer = False
            rw.chain(m.start(), end, var, typ, dims, pointer)
        new_body = rw.result()
        if new_body == body:
            continue
        # After leading pragma lines: ``#pragma clang fp ...`` must stay at
        # the start of the compound statement.
        lead = _LEADING_PRAGMAS.match(new_body)
        k = lead.end() if lead else 0
        pieces.append(source[pos : open_at + 1])
        pieces.append(new_body[:k])
        pieces.append(f"\n    const int {OPAQUE_ZERO} = __wp_opaque_zero();")
        pieces.append(new_body[k:])
        pos = close_at
    if not pieces:
        return source
    pieces.append(source[pos:])
    out = "".join(pieces)
    helpers = _OPAQUE_HELPER + (_REF_HELPER if "__wp_opaque_ref(" in out else "")
    marker = "using namespace metal;\n"
    k = out.find(marker)
    if k >= 0:
        return out[: k + len(marker)] + helpers + out[k + len(marker) :]
    return helpers + out


def _refuse_macro_arrays(
    types: _Types, macros: list[tuple[str, str]], functions: list[tuple[str, str, int, int]], clean: str
) -> None:
    """Raise for a function that declares a large private array through a macro."""
    for macro, text in macros:
        for typ, dims in _body_arrays(types, text.replace("\\", " ").strip().rstrip(";") + ";").values():
            if types.size(typ) * types.count(dims) >= _HAND_UNROLL_MIN_BYTES and any(
                re.search(rf"\b{re.escape(macro.split('(')[0])}\b", clean[o:c]) for _f, _p, o, c in functions
            ):
                _refuse(f"macro '{macro}' declares a private array")


def _is_declarator(text: str, start: int, end: int) -> bool:
    """Whether the name at ``start:end`` is being declared here."""
    if re.search(r"\(\s*&\s*$", text[max(0, start - 16) : start]) and re.match(r"\s*\)\s*\[", text[end : end + 8]):
        return True  # ``T (&name)[N]``
    stmt = max(text.rfind(c, 0, start) for c in ";{}") + 1
    m = _WIDE_DECL.match(text, stmt) if stmt else None
    m = m or _WIDE_DECL.search(text, stmt, text.find(";", end) + 1 or len(text))
    if m is None or not m.start("rest") <= start < m.end("rest"):
        return False
    offset = m.start("rest")
    for part in _split_top(m.group("rest")):
        d = _DECLARATOR.match(part)
        if d is not None and offset + d.start("name") == start:
            return True
        offset += len(part) + 1
    return False
