# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Work around an Apple Metal shader compiler miscompile of private arrays (Metal only).

Apple's compiler (seen on macOS 26.6.1 / M3 Max, every MSL language version,
optimization level, fast-math setting and ``maxTotalThreadsPerThreadgroup``)
silently miscompiles kernels that keep several private (thread address space)
arrays live across a store when it fully unrolls the loops over them. This
reduced kernel writes zeros to ``x`` for ``N`` in 51-53, 57-59, 61, 62,
67-69, 71, 73, 74, 76, 79, 82, 83, 86, 87, 89, 92-94 and is right for every
other ``N`` (``metal-port/r15_tchol/probes/min_apple.py``)::

    float b[N], o[N];
    for (i) b[i] = g[i];
    for (i) o[i] = b[i];
    float s0 = 0; for (i) s0 += o[i] * b[i];
    s[0] = s0;
    for (i) x[i] = -o[i];

No error is reported and the command buffer completes normally. Warp's
per-lane tile model is exactly this shape (``(N, 1)`` tiles are ``float
c[N]`` structs, ``tile_reduce`` + store + ``tile_map``), which is how a
``tile_cholesky_solve`` kernel returned zeros for ~half of ``N`` in 49..94.

What the experiments (``r15_tchol/probes``) show:

- It needs at least one private aggregate of 32 or more scalars (K arrays of
  31 floats never failed, up to K = 14); arrays of 32+ fail from about 100
  live scalars in total (three arrays of 33, two of 51, one of 35 next to six
  of 16). Live scalars and native vectors alone did not trigger it.
- Keeping the loops rolled (``#pragma clang loop unroll(disable)``, or a
  partial ``unroll_count``) makes every case right: 0 of 450 random kernels
  failed versus 25% with the compiler's default unrolling, and the Warp
  tile Cholesky kernel is right for every ``N`` in 2..100.

So for sources that hold such aggregates :func:`guard` disables unrolling of
every ``for`` loop. Without unrolling the arrays stay addressable private
memory instead of being split into registers, which is slower, so the
threshold keeps small-matrix kernels (``wp_mat33``/``mat44``/``vec6``...)
unchanged.

Loops that carry their own hint (``#pragma unroll``, ``#pragma clang loop
...``) are left alone: hand-written kernels (Kamino's fused PADMM, mujoco_warp's
register kernels) unroll on purpose, and a second hint is a compile error.

A hand-written source can opt out with a ``warp-metal-unroll-guard: exempt``
comment once its unrolled build has been compared with the rolled one
(``force``); ``WARP_METAL_UNROLL_GUARD_EXEMPT=<entry substrings>`` does the
same from the environment.

``WARP_METAL_UNROLL_GUARD``: ``auto`` (default) applies the rule above,
``all`` guards every source, ``force`` guards every source and replaces
explicit hints too, ``off`` disables the workaround (``all`` / ``force`` /
``off`` are for diagnostics).
"""

from __future__ import annotations

import os
import re

# A private aggregate of at least this many bytes (32 floats) can trigger the
# miscompile ...
GUARD_MIN_AGGREGATE_BYTES = 128
# ... once the private aggregates of the source add up to this many bytes.
# The smallest failing total seen is 99 floats (396 B); this leaves margin.
GUARD_MIN_TOTAL_BYTES = 256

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


def _struct_sizes(source: str) -> dict[str, tuple[int, bool]]:
    """Byte size of every ``struct`` defined in ``source`` and whether it
    holds an array member (an aggregate the compiler splits like an array)."""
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
        structs[m.group(1)] = (total, has_array)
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
    largest, total = private_aggregates(source)
    return largest >= GUARD_MIN_AGGREGATE_BYTES and total >= GUARD_MIN_TOTAL_BYTES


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


def guard(source: str, name: str = "") -> str:
    """Return the source to hand to Apple's compiler (see module docstring)."""
    mode = _mode()
    guarded = mode in ("all", "force") or (mode == "auto" and needs_guard(source))
    guarded = guarded and _selected(name, source, mode == "force")
    _log(name, source, guarded)
    return disable_unrolling(source, mode == "force") if guarded else source


def guard_parts(header: str, source: str, name: str = "") -> tuple[str, str]:
    """:func:`guard` for a kernel given as separate helper header and body
    (the MLX ``metal_kernel`` path); the rule looks at both together."""
    mode = _mode()
    guarded = mode in ("all", "force") or (mode == "auto" and needs_guard(header + "\n" + source))
    guarded = guarded and _selected(name, header + "\n" + source, mode == "force")
    _log(name, header + "\n" + source, guarded)
    if not guarded:
        return header, source
    return disable_unrolling(header, mode == "force"), disable_unrolling(source, mode == "force")
