# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Direct Metal-API dispatcher for Warp kernels.

Bypasses ``mx.fast.metal_kernel`` so kernels write in-place into Warp-owned
``MTLBuffer``s, matching CUDA's "kernel writes into user-allocated memory"
semantics. The MLX path always allocates fresh outputs and forces a host
memcpy per launch; this dispatcher eliminates both.

Prototype scope (Phase 2a):
    * Compile MSL via ``MTLDevice newLibraryWithSource``.
    * Cache ``MTLLibrary`` + ``MTLComputePipelineState`` by source hash.
    * Allocate ``MTLBuffer``s via ``MTLDevice newBufferWithLength`` (shared
      storage so the host pointer is the same as the GPU's view).
    * Encode dispatches into a per-frame ``MTLCommandBuffer`` and commit at
      sync points or when explicitly flushed.

Not yet wired into ``launch_metal_kernel`` — Phase 2b. This module is
importable on its own so the standalone tests in
``test_metal_dispatch.py`` can exercise the API.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import re
import struct
import threading
from typing import Any

_dispatcher_singleton: MetalDispatcher | None = None
_dispatcher_lock = threading.Lock()

# Built-in compute kernels for host-op equivalents (fill / copy / pattern
# tile). Dispatched through the ordinary :meth:`MetalDispatcher.dispatch`
# path, so unlike blit-encoder ops they can be recorded into an
# MTLIndirectCommandBuffer and replayed as part of a captured graph.
# ``dispatchThreads`` grids are exact (no partial-threadgroup overrun), so
# the kernels need no bounds check — every thread maps 1:1 to an element.
_DEVICE_OPS_SOURCE = """
#include <metal_stdlib>
using namespace metal;

kernel void wp_fill4(device uint* dst [[buffer(0)]],
                     constant uint& value [[buffer(1)]],
                     constant uint& off [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[off + tid] = value;
}

kernel void wp_fill1(device uchar* dst [[buffer(0)]],
                     constant uint& value [[buffer(1)]],
                     constant uint& off [[buffer(2)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[off + tid] = uchar(value);
}

kernel void wp_copy4(device const uint* src [[buffer(0)]],
                     device uint* dst [[buffer(1)]],
                     constant uint& src_off [[buffer(2)]],
                     constant uint& dst_off [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[dst_off + tid] = src[src_off + tid];
}

kernel void wp_copy1(device const uchar* src [[buffer(0)]],
                     device uchar* dst [[buffer(1)]],
                     constant uint& src_off [[buffer(2)]],
                     constant uint& dst_off [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[dst_off + tid] = src[src_off + tid];
}

kernel void wp_tile4(device const uint* pat [[buffer(0)]],
                     device uint* dst [[buffer(1)]],
                     constant uint& patlen [[buffer(2)]],
                     constant uint& off [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[off + tid] = pat[tid % patlen];
}

kernel void wp_tile1(device const uchar* pat [[buffer(0)]],
                     device uchar* dst [[buffer(1)]],
                     constant uint& patlen [[buffer(2)]],
                     constant uint& off [[buffer(3)]],
                     uint tid [[thread_position_in_grid]]) {
    dst[off + tid] = pat[tid % patlen];
}

// Conditional replay programs (``capture_if`` / ``capture_while`` on Metal):
// every gated run of graph commands executes through
// ``executeCommandsInBuffer:indirectBuffer:`` from a ``WpExecRange`` that a
// control op writes on the GPU timeline -- the full range when every
// enclosing condition holds, length 0 otherwise. A condition is the int32 at
// a flag address (nonzero = true), inverted when its ``negmask`` bit is set
// (the else-branch of a capture_if); nested conditionals pass the chain of
// enclosing conditions (up to WP_ICB_MAX_CONDS). Snapshots latch a flag into
// a graph-owned word at the start of a region / loop iteration, so kernels
// inside it that rewrite the condition do not change which of its later
// runs execute (CUDA evaluates a conditional node's condition once per
// entry). A loop-budget check records whether an unrolled capture_while was
// still running when its iteration budget ran out.
struct WpExecRange { uint location; uint length; };
#define WP_ICB_MAX_CONDS 8

// All control ops of a conditional replay program in one kernel, driven by a
// per-op descriptor (see ``MetalDispatcher._encode_control_ops``) so replay
// binds one buffer offset per op instead of a pipeline plus every flag
// buffer. Kinds: 0 gate, 1 snapshot, 2 snapshot then gate (a loop
// iteration's prologue; the latched word is one of the gate's flags),
// 3 loop-budget check. Pointers are buffer gpuAddresses.
struct WpCtrlOp {
    uint kind; uint nflags; uint negmask; uint pad;
    ulong flags[WP_ICB_MAX_CONDS];
    ulong ranges; ulong full; ulong src; ulong dst;
};
kernel void wp_icb_ctrl(const device WpCtrlOp& op [[buffer(0)]],
                        uint tid [[thread_position_in_grid]]) {
    if (op.kind == 1u || op.kind == 2u) {
        *reinterpret_cast<device int*>(op.dst) = *reinterpret_cast<const device int*>(op.src);
        if (op.kind == 1u) { return; }
    }
    bool hold = true;
    for (uint k = 0; k < op.nflags; ++k) {
        bool c = *reinterpret_cast<const device int*>(op.flags[k]) != 0;
        if ((op.negmask >> k) & 1u) { c = !c; }
        if (!c) { hold = false; break; }
    }
    if (op.kind == 3u) {
        if (hold) { *reinterpret_cast<device int*>(op.dst) = 1; }
        return;
    }
    WpExecRange r = *reinterpret_cast<const device WpExecRange*>(op.full);
    if (!hold) { r.length = 0u; }
    *reinterpret_cast<device WpExecRange*>(op.ranges) = r;
}

"""


# Replay-program opcodes (see ``MetalDispatcher._build_program``).
# Flat graphs replay as one ``executeCommandsInBuffer`` range with ICB command barriers at
# the dependency-chunk boundaries (``WARP_METAL_FLAT_SINGLE_RANGE=0``: one range plus an
# encoder barrier per chunk, the previous behaviour).
_FLAT_SINGLE_RANGE = os.environ.get("WARP_METAL_FLAT_SINGLE_RANGE", "1") not in ("0", "false", "False", "off")

_OP_EXEC = 0
_OP_GATE = 1
_OP_EXEC_IND = 2
_OP_SNAPSHOT = 3
_OP_LOOP_CHECK = 4
_OP_SNAP_GATE = 5
_OP_CTRL = 6
# Build-time only: loop-execution begin / end markers, stripped by
# ``_build_program`` into ``MetalGraph._loop_spans``.
_OP_MARK = 7
# ``(_OP_DIRECT, spec)``: a direct (non-ICB) dispatch of a kernel whose
# private memory is too large for an indirect command buffer (see
# ``_large_private_memory``). ``spec`` is ``(pso, [(buffer, offset, slot)...],
# grid, threadgroup, name, MTLSize grid, MTLSize threadgroup)``. Inside a
# gated region the PSO is a variant that returns early when the
# ``WpExecRange`` its gate op wrote has length 0.
_OP_DIRECT = 8
# Replay keeps at most this many committed-but-unfinished command buffers
# of a program while inside an unrolled loop, so it can see a loop latch
# false and stop encoding iterations that would all be skipped.
_REPLAY_MAX_INFLIGHT = 3
# ``WpCtrlOp`` layout: 4 x uint32, 8 flag addresses, ranges, full, src, dst.
_CTRL_OP_FMT = "<4I8Q4Q"
_CTRL_OP_SIZE = struct.calcsize(_CTRL_OP_FMT)
# Replay commits the command buffer every this many program ops, so the GPU
# starts on a long (unrolled ``capture_while``) program while the rest is
# still being encoded instead of after all of it.
_REPLAY_COMMIT_OPS = 512


def _ctrl_op_buffers(op) -> tuple:
    """MTLBuffers a control op reaches through descriptor addresses."""
    code = op[0]
    if code == _OP_SNAPSHOT:
        return (op[1], op[3])
    bufs = [buf for buf, _off, _neg in op[1]]
    bufs.append(op[3])
    if code != _OP_LOOP_CHECK:
        bufs.append(op[4])
    if code == _OP_SNAP_GATE:
        bufs.extend((op[5], op[7]))
    return tuple(bufs)


def _autoflush_from_env() -> int:
    """Launch batch size from ``WARP_METAL_AUTOFLUSH`` (default 64)."""
    raw = os.environ.get("WARP_METAL_AUTOFLUSH", "").strip()
    if not raw:
        return 64
    try:
        return max(1, int(raw))
    except ValueError:
        import warnings  # noqa: PLC0415

        warnings.warn(f"Ignoring WARP_METAL_AUTOFLUSH={raw!r}: expected a positive integer; using 64.", stacklevel=2)
        return 64


def _u32(value: int) -> tuple[bytes, int]:
    """Pack an int as a 4-byte setBytes binding tuple."""
    return ((value & 0xFFFFFFFF).to_bytes(4, "little"), 4)


# Per-thread private storage above which a kernel's PSO is kept out of
# indirect command buffers (see ``MetalDispatcher.compile``). Measured on
# Apple M1: a 16 KiB private tile replays from an ICB after it has run, 24 KiB
# fails. Metal exposes no query for a pipeline's private memory size, so the
# estimate comes from the MSL source.
_LARGE_PRIVATE_BYTES = 16 * 1024
_TILE_DECL_PAT = re.compile(r"^\s*wp_tile_(\d+)x(\d+)_(?:vec(\d+)_)?(\w+?)\s+var_\w+\s*;", re.MULTILINE)
# ``T name[N][M] = {};`` thread-local arrays (``wp.zeros`` in a kernel, see
# ``codegen_metal_locals``) and ``wp_vecN_T`` / ``wp_matRxC_T`` locals.
# Address-space-qualified declarations (threadgroup / constant / device)
# are not private memory and are skipped.
_ARRAY_DECL_PAT = re.compile(
    r"^\s*(?!(?:threadgroup|constant|device|static|return)\b)(?:thread\s+)?(?P<type>[A-Za-z_]\w*)\s+\w+\s*(?P<dims>(?:\[\s*\d+\s*\]\s*)+)(?:=[^;]*)?;",
    re.MULTILINE,
)
_VECMAT_DECL_PAT = re.compile(
    r"^\s*(?:thread\s+)?wp_(?:vec(?P<n>\d+)|mat(?P<r>\d+)x(?P<c>\d+))_(?P<scalar>\w+?)\s+\w+\s*(?:=[^;]*)?;",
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
    "double": 8,
    "long": 8,
    "ulong": 8,
    "int64_t": 8,
    "uint64_t": 8,
}
_VECMAT_TYPE_PAT = re.compile(r"wp_(?:vec(\d+)|mat(\d+)x(\d+))_(\w+)$")


def _type_bytes(name: str) -> int:
    """Size of an MSL scalar / ``wp_vecN_T`` / ``wp_matRxC_T`` type (8 for unknown types)."""
    b = _SCALAR_BYTES.get(name)
    if b is not None:
        return b
    m = _VECMAT_TYPE_PAT.match(name)
    if m:
        n = int(m.group(1)) if m.group(1) else int(m.group(2)) * int(m.group(3))
        return n * _SCALAR_BYTES.get(m.group(4), 8)
    vm = re.match(r"(float|int|uint|half|short|ushort|char|uchar|bool)(\d)(?:x(\d))?$", name)
    if vm:
        return _SCALAR_BYTES[vm.group(1)] * int(vm.group(2)) * int(vm.group(3) or 1)
    return 8


def _private_memory_bytes(source: str) -> int:
    """Estimate of the per-thread private memory a kernel's locals need.

    Sums the ``wp_tile_RxC_<scalar>`` tile locals the Metal codegen declares,
    fixed-size thread-local arrays and ``wp_vec`` / ``wp_mat`` locals,
    anywhere in the source (helpers are inlined into the kernel, so counting
    their locals errs on the large side). Scalars, native vectors and
    compiler temporaries are not counted.
    """
    total = 0
    for m in _TILE_DECL_PAT.finditer(source):
        rows, cols, vec, scalar = int(m.group(1)), int(m.group(2)), int(m.group(3) or 1), m.group(4)
        total += rows * cols * vec * _SCALAR_BYTES.get(scalar, 8)
    # Arrays and vec/mat locals: only the kernel itself and ``noinline``
    # helpers (own stack frames). The always-inline library helpers declare
    # one result local per overload, mostly unused by any given kernel.
    k = source.find("[[kernel]]")
    parts = [source[k:]] if k >= 0 else [source]
    for m in re.finditer(r"__attribute__\(\(noinline\)\)", source[: max(k, 0)]):
        end = source.find("\n}", m.end())
        parts.append(source[m.end() : end if end >= 0 else len(source)])
    scan = "\n".join(parts)
    for m in _ARRAY_DECL_PAT.finditer(scan):
        count = 1
        for d in re.findall(r"\d+", m.group("dims")):
            count *= int(d)
        total += count * _type_bytes(m.group("type"))
    for m in _VECMAT_DECL_PAT.finditer(scan):
        n = int(m.group("n")) if m.group("n") else int(m.group("r")) * int(m.group("c"))
        total += n * _SCALAR_BYTES.get(m.group("scalar"), 8)
    return total


def _large_private_memory(source: str) -> bool:
    """Whether the kernel's estimated private memory (see
    :func:`_private_memory_bytes`) exceeds ``_LARGE_PRIVATE_BYTES``."""
    return _private_memory_bytes(source) > _LARGE_PRIVATE_BYTES


class MetalGraph:
    """Replayable graph of Metal compute dispatches.

    Captured by :meth:`MetalDispatcher.begin_record` /
    :meth:`MetalDispatcher.end_record`, replayed by
    :meth:`MetalDispatcher.replay`.

    The captured form is an :class:`MTLIndirectCommandBuffer` with N
    pre-encoded commands (one per ``dispatch()`` call made during
    recording). Each command has its PSO + bindings + grid +
    threadgroup baked in, so replay skips Warp's entire per-launch
    Python path and Metal's encoder-level state-set calls — only a
    sequence of ``executeCommandsInBuffer`` calls hit the GPU driver.

    Replay correctness for data-dependent kernel chains
    --------------------------------------------------
    Apple's compute ICB commands run **concurrently** by design
    (``MTLIndirectCommandType.ConcurrentDispatchThreads`` — there is
    no serial type for compute, verified against the SDK header). To
    serialise commands that have read-after-write dependencies on the
    same buffer, :meth:`MetalDispatcher.replay` splits the ICB into
    one-command ranges and inserts a ``memoryBarrierWithScope:`` on
    the outer encoder between every pair. That keeps semantics
    identical to per-launch direct dispatch while still skipping the
    Python launch path — measured at ~8 µs per "launch" vs ~52 µs
    for direct ``dispatcher.dispatch`` (6.5× faster).
    """

    __slots__ = (
        "_chunks",
        "_count",
        "_icb",
        "_loop_checks",
        "_loop_spans",
        "_names",
        "_owned_buffers",
        "_program",
        "_refresh",
        "_refresh_keep",
        "_resources",
        "_signature",
        "__weakref__",
    )

    def __init__(
        self,
        icb,
        count: int,
        resources: list,
        owned_buffers: list,
        signature: Any = None,
        chunks: list[tuple[int, int]] | None = None,
        program: list[tuple] | None = None,
        names: list[str] | None = None,
        loop_checks: list[tuple] | None = None,
    ):
        self._icb = icb
        self._count = count
        # Host hooks run (after a sync) before every replay, e.g. to rewrite
        # the pointer tables of struct-array array fields from the element
        # records as they are then; ``_refresh_keep`` holds what they need
        # (see ``MetalDispatcher.add_record_refresh``).
        self._refresh: list = []
        self._refresh_keep: list = []
        # ``(start, end, snap_addr)`` per unrolled ``capture_while``
        # execution in ``program`` (see ``_build_program``); set by
        # ``end_record``.
        self._loop_spans = None
        # MTLBuffers referenced by the recorded commands. The replay
        # encoder must call ``useResource:usage:`` on each so Metal
        # makes them resident before the dispatch starts. Bindings are
        # baked into the ICB itself, but ``useResource`` is the only
        # way the parent encoder learns which resources the indirect
        # commands touch.
        self._resources = resources
        # Small MTLBuffers we allocated to hold ``setBytes``-style
        # data (scalar args, packed shape ints, etc.) on behalf of the
        # recorded launches. Keep refs alive for the graph's lifetime
        # — the ICB doesn't retain them, but they're referenced by
        # the GPU on every replay.
        self._owned_buffers = owned_buffers
        # Opaque caller-supplied tag (used by higher layers, e.g. a
        # Warp graph wrapper, to invalidate the cache when the source
        # workload changes). Untouched by the dispatcher.
        self._signature = signature
        # Dependency-aware chunking: each entry is ``(start, length)``
        # of consecutive ICB commands with no internal R/W dependency
        # on the same buffer. Replay executes each chunk as a single
        # concurrent ``executeCommandsInBuffer`` range and only emits
        # ``memoryBarrierWithScope:`` BETWEEN chunks (not after every
        # command). When ``chunks`` is ``None`` the replay falls back
        # to per-command ranges with barriers (safe but slow).
        self._chunks = chunks
        # GPU-conditional structure (see ``begin_gated_region`` /
        # ``begin_loop``). ``None`` for a graph without conditionals;
        # otherwise the flattened replay program -- a list of ops built by
        # ``_build_program``: ``(_OP_EXEC, start, length)`` executes a
        # command run, ``(_OP_CTRL, desc_buf, offset)`` dispatches
        # ``wp_icb_ctrl`` on one ``WpCtrlOp`` descriptor (gate a run into its
        # range word, latch a condition, check a loop budget), and
        # ``(_OP_EXEC_IND, ranges_buf, offset)`` executes a gated run through
        # ``executeCommandsInBuffer:indirectBuffer:``.
        self._program = program
        # ``(overflow_buf, overflow_addr, max_iters)`` per unrolled loop;
        # :meth:`MetalDispatcher.replay` polls the host-visible word to
        # warn when a capture_while hit its iteration budget.
        self._loop_checks = loop_checks
        # Per-command kernel entry names, parallel to the ICB slots.
        # Only used for diagnostics (``replay_timed`` attribution);
        # ``None`` for graphs recorded before names were tracked.
        self._names = names

    @property
    def count(self) -> int:
        return self._count

    @property
    def signature(self) -> Any:
        return self._signature


def get_dispatcher() -> MetalDispatcher:
    """Return the process-wide :class:`MetalDispatcher`, creating it on first call."""
    global _dispatcher_singleton
    if _dispatcher_singleton is None:
        with _dispatcher_lock:
            if _dispatcher_singleton is None:
                _dispatcher_singleton = MetalDispatcher()
    return _dispatcher_singleton


class MetalDispatchError(RuntimeError):
    """Raised on Metal API failure (compile, dispatch, allocate)."""


class MetalCaptureWhileOverflowError(RuntimeError):
    """A replayed Metal graph's ``capture_while`` loop needed more
    iterations than its unrolled budget (raised at the next sync point)."""


class BufferSlice:
    """An ``MTLBuffer`` plus a byte offset, for use as a ``dispatch`` binding.

    A Warp array can be a view into the middle of another array's
    allocation (``scratch[1]``, ``a[2:]``), so its data pointer is an
    interior address rather than an allocation base. Binding such an
    argument needs the containing buffer *and* the offset within it,
    which Metal supports natively via ``setBuffer:offset:atIndex:``.
    """

    __slots__ = ("buffer", "offset")

    def __init__(self, buffer, offset: int):
        self.buffer = buffer
        self.offset = int(offset)


def _binding_buffer(entry):
    """Return the ``MTLBuffer`` a binding entry references, or ``None`` for
    ``setBytes`` payloads. Offsets are irrelevant to identity-based
    bookkeeping (residency, dependency chunking, canary lookups), so
    callers that only need the buffer use this."""
    if isinstance(entry, tuple):
        return None
    if isinstance(entry, BufferSlice):
        return entry.buffer
    return entry


# Metal object-creation selectors the backend calls. Cocoa's naming rule says
# a ``new*`` method hands the caller a +1 reference, and PyObjC normally adopts
# that reference instead of retaining again. For the Metal device's private
# ``AGX*`` classes the rule is NOT applied (PyObjC 12.1, macOS 26): a fresh
# ``MTLBuffer`` reports ``retainCount() == 2``, so when the Python proxy dies
# the buffer keeps one reference forever. Every freed ``wp.array`` leaked its
# storage — ``fem/example_kelvin_helmholtz`` grew by ~700 MB per frame until
# the OS killed it. Declaring the return values ``already_retained`` restores
# the +1 adoption; ``MTLDevice.currentAllocatedSize`` then drops on free.
_PYOBJC_NEW_SELECTORS: tuple[bytes, ...] = (
    # Only selectors WITHOUT an ``error:`` out-parameter: registering retval
    # metadata replaces the selector's argument metadata, which would break
    # the ``(result, error)`` tuple unpacking of ``newLibraryWithSource:...``
    # and friends. Those objects are cached for the process lifetime anyway.
    b"newCommandQueue",
    b"newBufferWithLength:options:",
    b"newBufferWithBytes:length:options:",
    b"newFunctionWithName:",
    b"newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
    b"newFence",
    b"newHeapWithDescriptor:",
    b"newEvent",
    b"newSharedEvent",
)
_pyobjc_metadata_registered = False


def _register_pyobjc_ownership_metadata() -> None:
    global _pyobjc_metadata_registered
    if _pyobjc_metadata_registered:
        return
    import objc  # noqa: PLC0415

    for sel in _PYOBJC_NEW_SELECTORS:
        objc.registerMetaDataForSelector(b"NSObject", sel, {"retval": {"already_retained": True}})
    _pyobjc_metadata_registered = True


class MetalDispatcher:
    """Encapsulates the Apple Metal API state Warp needs for direct dispatch.

    Owns the ``MTLDevice``, the command queue, and the pipeline caches.
    Compiles MSL on demand, hands back ``MTLComputePipelineState``
    instances, and dispatches encoded compute passes onto a
    lazily-created ``MTLCommandBuffer``.
    """

    def __init__(self) -> None:
        # Lazy import — keeps a non-macOS install of Warp from failing at
        # module load when this file is imported through the package.
        import Metal  # noqa: PLC0415

        _register_pyobjc_ownership_metadata()
        self._Metal = Metal
        device = Metal.MTLCreateSystemDefaultDevice()
        if device is None:
            raise MetalDispatchError("MTLCreateSystemDefaultDevice returned None — no Metal GPU available")
        if not device.hasUnifiedMemory():
            # Warp's Metal path assumes unified memory so the buffer's
            # CPU pointer aliases the GPU view. A discrete Metal device
            # would need an explicit blit pass, which we don't support.
            raise MetalDispatchError(f"Metal device {device.name()!r} does not have unified memory")
        self._device = device
        self._command_queue = device.newCommandQueue()
        if self._command_queue is None:
            raise MetalDispatchError("MTLDevice newCommandQueue returned None")
        # Storage mode for ``newBufferWithLength`` — ``MTLResourceStorageModeShared``
        # gives us a CPU-addressable pointer via ``buffer.contents()`` that
        # the GPU sees too. The integer constant matches Apple's headers
        # so we don't have to look it up via PyObjC every call.
        self._shared_storage = Metal.MTLResourceStorageModeShared
        # PSO and library caches keyed by source SHA-256 (full source +
        # entry-point name). MSL compilation is the slow step — ~50-500ms
        # per unique kernel — so caching is critical.
        self._library_cache: dict[str, Any] = {}
        self._pipeline_cache: dict[tuple[str, str], Any] = {}
        # Lazily-created command buffer + a single live compute encoder
        # shared across dispatches between sync points. Many launches
        # encode through the same encoder; we only call ``endEncoding`` +
        # ``commit`` at :meth:`flush` / :meth:`sync`. Each ObjC call has
        # fixed PyObjC overhead, so collapsing encoder lifecycle from
        # per-dispatch to per-batch is a measurable win.
        self._cmd_buf: Any = None
        self._encoder: Any = None
        # Refs to MTLBuffers bound to the current cmd buffer — must stay
        # alive until the buffer completes. The completion handler hands
        # ownership to the GPU command-buffer lifecycle so we can drop
        # them eagerly at :meth:`flush` (no host-side blocking).
        self._inflight_refs: list = []
        # All in-flight (fire-and-forget) command buffers committed via
        # :meth:`flush`. :meth:`sync` must wait on every one of these
        # before returning. Apple's docs say command buffers on a single
        # ``MTLCommandQueue`` *commit* in order, but execution can
        # overlap — waiting on the newest does NOT imply prior ones have
        # finished writing to shared-storage buffers. Without explicit
        # waits on each, the host reads land 1-2 steps behind reality
        # (observed empirically on mujoco_warp's ~683-dispatch step,
        # which autoflushes ~3x and leaves the older two cmd buffers
        # in flight at sync time).
        self._pending_commits: list = []
        # ``(cmd_buf, refs)`` pairs pinning per-launch transient buffers
        # until their command buffer completes. Pruned opportunistically
        # on each ``flush``/``sync`` by polling ``status()`` — NOT via
        # ``addCompletedHandler_``: a Python-level completion handler
        # fires on a non-Python dispatch queue, and if a buffer completes
        # while the interpreter is finalizing (a script exiting with GPU
        # work still in flight), PyObjC's ``PyGILState_Ensure`` kills the
        # calling thread mid-callout and the process dies with SIGKILL
        # (observed: example_tile_nbody headless, 1000 un-synced frames).
        self._inflight_refs_by_buf: list = []
        # Auto-flush threshold. ``launch_metal_kernel_native`` enqueues
        # per-launch transient buffers (packed shapes / ints / floats /
        # struct args) into ``_inflight_refs``; if a workload runs many
        # launches without an explicit sync, these would accumulate
        # unbounded (a single G1 step issues ~700K). Flushing the
        # command buffer mid-stream commits the queued work, drops the
        # refs via the completion handler, and starts a fresh cmd
        # buffer — bounded memory at the cost of one ``commit`` per
        # ``_AUTOFLUSH_EVERY`` launches.
        self._dispatch_count = 0
        # Per-dispatch commit is empirically faster than batched
        # commits with intra-encoder ``memoryBarrierWithScope``: on a
        # G1 step (~1000 launches) we measured 493 ms/step at
        # ``autoflush=1`` vs 629-842 ms/step at 16-256. Apple's
        # implicit cross-cmd-buffer hazard tracking pipelines
        # non-dependent launches better than serial in-encoder
        # barriers do. Keep the barrier code (used when batching is
        # enabled by future workloads) but default to 1.
        #
        # That per-dispatch policy degrades badly when the GPU is busy
        # (another process, or this one queueing faster than the GPU drains):
        # every command buffer is scheduled on its own, and with a shared GPU
        # we measured 1.5 ms per tiny launch at ``autoflush=1`` against 70 us
        # at 64 (Newton's Featherstone pendulum: 146k launches, 180 s in
        # dispatch). So commit immediately only while the previous command
        # buffer has already completed (GPU idle: keeps the latency of the
        # per-launch policy), and otherwise keep encoding into the open one
        # until ``_autoflush_every`` dispatches.
        # ``WARP_METAL_AUTOFLUSH=<n>`` overrides the batch size;
        # ``WARP_METAL_AUTOFLUSH=1`` restores the strict per-launch commit.
        self._autoflush_every = _autoflush_from_env()
        # ``id()``s of MTLBuffers shared with another framework (exported via
        # ``wp.to_torch`` / DLPack, or imported from Torch / DLPack). Work
        # binding one is committed when the launch returns, as with
        # ``autoflush=1``, so the other framework's later work can be ordered
        # after it. Metal does not order command buffers across queues, so
        # with Torch, Warp also moves onto Torch's queue (see
        # ``metal_torch_sync`` and ``_torch_mode`` below).
        self._shared_ids: set[int] = set()
        # Ordering against Torch's MPS queue (see ``metal_torch_sync``):
        # resolved on the first buffer shared while Torch has an MPS device.
        # ``"gpu"`` = Warp encodes on Torch's queue and commits Torch's
        # pending command buffer before each of its own that touches a
        # shared buffer; ``"cpu"`` = CPU fences around those command
        # buffers; ``"off"`` / ``None`` = commit shared launches at once only.
        self._torch_mode: str | None = None
        self._torch_stream = None
        # Whether the open command buffer holds work on a shared buffer.
        self._cb_shared = False
        # ``> 0`` inside :meth:`begin_torch_batch`: shared launches stay
        # batched until the batch ends.
        self._torch_batch_depth = 0
        # Cache the NSRange constructor — avoids one PyObjC lookup per
        # batch-bind.
        self._NSMakeRange = Metal.NSMakeRange
        # Cache the buffer-scope barrier value — used between every
        # dispatch in the same encoder when batching is enabled.
        self._barrier_scope_buffers = Metal.MTLBarrierScopeBuffers
        # GPU-resident resources: MTLBuffers reached only through
        # descriptor-embedded ``gpuAddress``es (BVH node / item arrays,
        # descriptor buffers — see ``warp/_src/metal_bvh.py``). They are
        # never bound to an encoder slot, so every compute encoder must
        # declare them via ``useResource:usage:`` before work that
        # dereferences them. ``_resident_applied``/``_resident_encoder``
        # track how many entries the *current* encoder has seen so the
        # per-dispatch cost is one identity check.
        self._resident_resources: list = []
        self._resident_ids: set[int] = set()
        self._resident_applied = 0
        self._resident_encoder: Any = None
        self._usage_read_write = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite
        # ``WARP_METAL_CANARY=1`` enables OOB-write detection: alloc
        # fills the guard region with a sentinel pattern and stores
        # ``buf -> (data_nbytes, guard_nbytes)`` here. After a sync we
        # scan every recorded buffer for sentinel violations.
        self._canaries: dict = {}
        self._lock = threading.Lock()
        # ------------------------------------------------------------
        # MTLBinaryArchive on-disk PSO cache.
        #
        # Mirrors Warp's CUDA path: ``warp.config.kernel_cache_dir`` is
        # a versioned directory; we write one ``metal_pso_archive``
        # binary archive into it. On first use of each PSO, Apple's
        # back-end compile populates the archive; subsequent process
        # starts skip the back-end compile entirely (single-PSO probe
        # showed ~57 ms cold vs ~0.1 ms warm). Without this every
        # ``MetalDispatcher`` start re-paid the full PSO build cost
        # — for mjlab G1 that's ~700 unique kernels × ~50 ms each
        # = ~40 s of compile time on every process launch.
        #
        # The archive holds *compiled* PSOs only — the front-end
        # ``newLibraryWithSource_options_error_`` still parses MSL each
        # time. In practice that step is ~25× cheaper than PSO
        # construction on a real kernel, and Metal's in-process library
        # cache handles repeated-source compiles within one run.
        self._archive_path = None
        self._archive = None
        self._archive_dirty = False
        try:
            self._init_binary_archive()
        except Exception as exc:
            # Don't let cache setup failures take down the dispatcher —
            # fall back to in-memory only.
            import warnings  # noqa: PLC0415

            warnings.warn(
                f"MetalDispatcher: binary archive disabled ({exc!r}); PSOs will be re-compiled every run.",
                stacklevel=2,
            )
        if self._archive is not None:
            # Persist on interpreter shutdown so the next process gets a
            # warm cache. ``atexit`` runs handlers in LIFO order, after
            # the main script returns but before Python tears down
            # extension state, so PyObjC bridges are still alive.
            atexit.register(self._serialize_archive_if_dirty)
        # Drain in-flight GPU work before the interpreter finalizes — a
        # script that exits right after fire-and-forget launches would
        # otherwise tear down Python while Metal is still executing.
        # Registered after the archive handler so LIFO runs it first.
        atexit.register(self._drain_at_exit)

        # ------------------------------------------------------------
        # Indirect-command-buffer recording state.
        #
        # When :meth:`begin_record` has been called, every subsequent
        # :meth:`dispatch` writes its PSO + bindings + grid + threadgroup
        # into the next slot of ``_record_icb`` instead of issuing live
        # encoder commands. :meth:`end_record` rolls those slots up into
        # a :class:`MetalGraph` that callers can replay cheaply.
        #
        # Holds either ``None`` (not recording) or a small dict with the
        # in-flight recording state.
        self._record_state: dict | None = None
        # Recording suspended by ``pause_record`` (``wp.capture_pause``).
        self._paused_record_state: dict | None = None
        # Loop-overflow words of replayed graphs, checked at the next sync
        # (``addr -> (buf, addr, max_iters)``).
        self._armed_loop_checks: dict = {}
        # Host callbacks run after every completed :meth:`sync` (see
        # :meth:`add_sync_callback`), and the re-entrancy guard for them.
        self._sync_callbacks: list = []
        self._in_sync_callbacks = False
        # Cached descriptor used to allocate new ICBs. We reuse it
        # across captures (mutating the slot count per call) to avoid
        # the PyObjC alloc/init overhead on every record session.
        self._icb_desc = None
        # DEBUG: per-kernel dispatch profiling. Disabled by default
        # (one branch + dict lookup per dispatch is cheap but not free).
        # ``WARP_METAL_PROFILE_DISPATCH=1`` turns it on from the
        # environment; ``enable_dispatch_profile()`` toggles at runtime.
        self._profile_dispatch = bool(int(os.environ.get("WARP_METAL_PROFILE_DISPATCH", "0") or "0"))
        self._pso_name: dict[int, str] = {}
        # Direct-only PSO id -> (estimated private bytes, source, entry point).
        # These are never encoded into an ICB; graph capture records them as
        # direct dispatches in the replay program (see ``_record_direct``).
        self._direct_only: dict[int, tuple[int, str, str]] = {}
        # Source hash -> whether ``compile(icb=None)`` may use an ICB PSO.
        # Memoizes the private-memory scan, which costs ~50x the hash and
        # would otherwise run on every device op (fill / zero / copy).
        self._icb_ok: dict[str, bool] = {}
        # entry_point -> [count, total_ns, total_grid]
        self._dispatch_stats: dict[str, list] = {}
        # PSO id -> (PSO, maxTotalThreadsPerThreadgroup), see ``_check_threadgroup``.
        self._pso_max_tpt: dict[int, tuple[Any, int]] = {}
        # Allocation guard / canary settings — read once here rather than
        # per ``alloc()`` call (os.environ lookups on the hot allocation
        # path are measurable at mujoco_warp's allocation counts). See
        # :meth:`alloc` for what they do.
        self._guard_bytes = int(os.environ.get("WARP_METAL_ALLOC_GUARD_BYTES", "4096") or "0")
        self._canary_enabled = bool(int(os.environ.get("WARP_METAL_CANARY", "0") or "0"))

    @property
    def device(self):
        """The wrapped :class:`MTLDevice` (PyObjC proxy)."""
        return self._device

    # ------------------------------------------------------------------
    # Compilation
    # ------------------------------------------------------------------

    def compile(self, source: str, entry_point: str, icb: bool | None = None):
        """Return a ``MTLComputePipelineState`` for ``entry_point`` in ``source``.

        ``icb`` selects whether the PSO may be encoded into an indirect
        command buffer (graph capture). ``None`` decides from the source:
        kernels with large per-thread private tiles (see
        :func:`_large_private_memory`) get a direct-dispatch PSO only, and
        graph capture records them as direct dispatches in the replay
        program (see :meth:`_record_direct`). An ICB holding such a kernel
        fails with "Insufficient Memory", and once an ICB-capable PSO with
        that much private memory has run the Apple GPU driver fails every
        later indirect-command-buffer execution in the process.

        Caches the compiled library and pipeline state — subsequent
        compiles with the same source are O(dict lookup).

        Builds the PSO via ``MTLComputePipelineDescriptor`` so we can
        attach the on-disk binary archive: PSOs already serialized into
        the archive reload in ~0.1 ms instead of paying ~20 ms back-end
        compile each time.
        """
        if icb is None:
            h = self._hash(source)
            icb = self._icb_ok.get(h)
            if icb is None:
                icb = self._icb_ok[h] = not _large_private_memory(source)
            if not icb:
                pso = self.compile(source, entry_point, icb=False)
                if id(pso) not in self._direct_only:
                    self._direct_only[id(pso)] = (_private_memory_bytes(source), source, entry_point)
                return pso
        key = (self._hash(source), entry_point) if icb else (self._hash(source), entry_point, "direct")
        cached = self._pipeline_cache.get(key)
        if cached is not None:
            return cached
        with self._lock:
            cached = self._pipeline_cache.get(key)
            if cached is not None:
                return cached
            Metal = self._Metal
            lib = self._library_cache.get(key[0])
            if lib is None:
                # Match MLX's compile options as closely as we can.
                # MLX disables fast-math by default (so ``normalize((0,0,0))``
                # returns ``0`` instead of ``NaN`` per IEEE 0/0 rules), which
                # mujoco_warp's ``quat_integrate`` depends on for the
                # ``angle = 0`` corner case to integrate cleanly.
                opts = Metal.MTLCompileOptions.alloc().init()
                opts.setFastMathEnabled_(False)
                # Apple's compiler miscompiles some kernels with large
                # private arrays when it unrolls their loops (silent wrong
                # results); see ``metal_unroll_guard``.
                from warp._src.metal_unroll_guard import guard  # noqa: PLC0415

                lib, err = self._device.newLibraryWithSource_options_error_(guard(source, entry_point), opts, None)
                if lib is None:
                    raise MetalDispatchError(f"MSL compilation failed for entry point {entry_point!r}: {err}")
                self._library_cache[key[0]] = lib
            if "wp_a64_lock_lo" in source:
                # Kernels with lock-emulated 64-bit atomics reach the lock
                # table through its GPU address, passed as two function
                # constants (see ``codegen_metal._wide_atomic_helpers``).
                from warp._src.codegen_metal import (  # noqa: PLC0415
                    WIDE_ATOMIC_LOCK_FC_HI,
                    WIDE_ATOMIC_LOCK_FC_LO,
                )

                addr = self.wide_atomic_lock_table().gpuAddress()
                lo = ctypes.c_uint32(addr & 0xFFFFFFFF)
                hi = ctypes.c_uint32(addr >> 32)
                fcv = Metal.MTLFunctionConstantValues.alloc().init()
                fcv.setConstantValue_type_atIndex_(ctypes.addressof(lo), Metal.MTLDataTypeUInt, WIDE_ATOMIC_LOCK_FC_LO)
                fcv.setConstantValue_type_atIndex_(ctypes.addressof(hi), Metal.MTLDataTypeUInt, WIDE_ATOMIC_LOCK_FC_HI)
                fn, err = lib.newFunctionWithName_constantValues_error_(entry_point, fcv, None)
                if fn is None:
                    raise MetalDispatchError(f"Failed to specialize {entry_point!r}: {err}")
            else:
                fn = lib.newFunctionWithName_(entry_point)
            if fn is None:
                raise MetalDispatchError(f"MSL library has no function named {entry_point!r}")
            pso_desc = Metal.MTLComputePipelineDescriptor.alloc().init()
            pso_desc.setComputeFunction_(fn)
            # Allow the PSO to be encoded into a ``MTLIndirectCommandBuffer``
            # (see :class:`MetalGraph` later in this file). Without this
            # flag, ``indirectComputeCommand.setComputePipelineState:``
            # silently produces an invalid command and the GPU crashes
            # on execute. Apple's docs warn the flag may marginally hurt
            # runtime perf for kernels that never end up in an ICB; we
            # measured no observable regression on the existing
            # ``test_metal_*`` suite, so enable it unconditionally.
            pso_desc.setSupportIndirectCommandBuffers_(icb)
            if self._archive is not None:
                pso_desc.setBinaryArchives_([self._archive])
            pso, err = self._device.newComputePipelineStateWithDescriptor_error_(pso_desc, None)
            if pso is None:
                raise MetalDispatchError(f"newComputePipelineStateWithDescriptor failed for {entry_point!r}: {err}")
            if self._archive is not None:
                # If this PSO wasn't already in the archive, add it so the
                # next process start can reload it without a back-end
                # compile. ``addComputePipelineFunctionsWithDescriptor_``
                # returns False when the entry is already present — that's
                # a no-op, not an error, so we just track whether *any*
                # add succeeded to decide whether to re-serialize.
                added, _ = self._archive.addComputePipelineFunctionsWithDescriptor_error_(pso_desc, None)
                if added:
                    self._archive_dirty = True
            self._pipeline_cache[key] = pso
            self._pso_name[id(pso)] = entry_point
            return pso

    def wide_atomic_lock_table(self):
        """Zeroed table of 32-bit lock words for lock-emulated 64-bit
        atomics, resident in every encoder (kernels address it through
        its ``gpuAddress``). Created on first use."""
        table = getattr(self, "_wide_atomic_locks", None)
        if table is None:
            from warp._src.codegen_metal import WIDE_ATOMIC_LOCK_COUNT  # noqa: PLC0415

            nbytes = 4 * WIDE_ATOMIC_LOCK_COUNT
            table, addr = self.alloc(nbytes)
            ctypes.memset(addr, 0, nbytes)
            self.add_resident_resource(table)
            self._wide_atomic_locks = table
        return table

    # ------------------------------------------------------------------
    # MTLBinaryArchive helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _archive_salt() -> str:
        """Content hash of the Metal codegen + dispatch sources.

        The archive filename embeds this salt so a codegen change starts
        a FRESH archive instead of appending to the old one. Without the
        salt every codegen iteration re-added its full PSO set to one
        ever-growing file — observed at 4.1 GB after a few iterations,
        at which point Apple's ``serializeToURL:`` segfaulted the
        interpreter at shutdown.
        """
        import warp._src.codegen_metal as _cg  # noqa: PLC0415
        import warp._src.codegen_metal_ast as _cga  # noqa: PLC0415

        h = hashlib.sha256()
        for mod_file in (_cg.__file__, _cga.__file__, __file__):
            with open(mod_file, "rb") as f:
                h.update(f.read())
        return h.hexdigest()[:16]

    @staticmethod
    def _reap_gpu_archiver_cache() -> None:
        """Bound Apple's ``com.apple.gpuarchiver`` cache.

        Every distinct ``MTLBinaryArchive`` identity leaves a directory
        behind in the per-user Darwin cache, sized by the PSOs it holds
        (~2 GB for a mujoco_warp G1 module set). macOS never reaps it, and
        :meth:`_archive_salt` is a content hash of the Metal codegen — so
        each edit-and-run cycle during development strands another
        multi-GB entry. One working tree reached 254 GB across 3911
        entries this way, filling the volume.

        Deletes entries by age, then count, then total size, using the
        first cap that bites. Entries touched within the last hour are
        always kept so a concurrently running process keeps its own.
        Every limit is configurable; ``WARP_METAL_GPU_ARCHIVER_MAX_MB=0``
        disables reaping entirely.
        """
        import shutil  # noqa: PLC0415
        import time  # noqa: PLC0415

        max_mb = int(os.environ.get("WARP_METAL_GPU_ARCHIVER_MAX_MB", "8192") or "0")
        if max_mb <= 0:
            return
        max_age_days = float(os.environ.get("WARP_METAL_GPU_ARCHIVER_MAX_AGE_DAYS", "3") or "0")
        max_entries = int(os.environ.get("WARP_METAL_GPU_ARCHIVER_MAX_ENTRIES", "16") or "0")

        cache_root = os.environ.get("DARWIN_USER_CACHE_DIR")
        if not cache_root:
            # ``tempfile.gettempdir()`` is DARWIN_USER_TEMP_DIR (``.../T``);
            # the cache dir is its sibling ``.../C``.
            import tempfile  # noqa: PLC0415

            tmp = tempfile.gettempdir().rstrip(os.sep)
            if os.path.basename(tmp) != "T":
                return
            cache_root = os.path.join(os.path.dirname(tmp), "C")
        arch_dir = os.path.join(cache_root, "com.apple.gpuarchiver")
        if not os.path.isdir(arch_dir):
            return

        now = time.time()
        entries = []
        with os.scandir(arch_dir) as it:
            for e in it:
                if not e.name.startswith("gpuarchiver-"):
                    continue
                try:
                    mtime = e.stat().st_mtime
                except OSError:
                    continue
                if now - mtime < 3600:
                    continue  # possibly live in another process
                entries.append((mtime, e.path))
        entries.sort()  # oldest first

        def _drop(path: str) -> None:
            shutil.rmtree(path, ignore_errors=True)

        # 1) Age cap.
        if max_age_days > 0:
            cutoff = now - max_age_days * 86400
            fresh = []
            for mtime, path in entries:
                if mtime < cutoff:
                    _drop(path)
                else:
                    fresh.append((mtime, path))
            entries = fresh
        # 2) Count cap (cheap, and bounds the size walk below).
        if max_entries > 0 and len(entries) > max_entries:
            for _mtime, path in entries[: len(entries) - max_entries]:
                _drop(path)
            entries = entries[len(entries) - max_entries :]
        # 3) Size cap over whatever survived.
        budget = max_mb * 1024 * 1024
        sized = []
        for mtime, path in entries:
            total = 0
            for root, _dirs, files in os.walk(path):
                for fn in files:
                    try:
                        total += os.stat(os.path.join(root, fn)).st_size
                    except OSError:
                        pass
            sized.append((mtime, path, total))
        running = sum(sz for _m, _p, sz in sized)
        for _mtime, path, sz in sized:  # oldest first
            if running <= budget:
                break
            _drop(path)
            running -= sz

    def _init_binary_archive(self) -> None:
        """Open the on-disk PSO archive, creating one if it doesn't exist.

        Archive lives at ``<warp.config.kernel_cache_dir>/metal_pso_archive_<salt>``
        — same versioned cache root the CUDA path uses, so a Warp
        upgrade naturally invalidates the archive; the salt (see
        :meth:`_archive_salt`) does the same for codegen changes. Stale
        archives from other salts are deleted here to bound disk usage.

        Set ``WARP_METAL_PSO_ARCHIVE=0`` to skip archiving altogether.
        That is worth doing while iterating on the Metal codegen: the salt
        changes on every edit, so each run writes an archive it will never
        read again, and each one also strands a multi-GB entry in Apple's
        own archiver cache (see :meth:`_reap_gpu_archiver_cache`).
        """
        import warp.config as _wp_cfg  # noqa: PLC0415

        if os.environ.get("WARP_METAL_PSO_ARCHIVE", "").strip().lower() in ("0", "false", "off"):
            return

        cache_dir = getattr(_wp_cfg, "kernel_cache_dir", None)
        if not cache_dir:
            # ``warp.init()`` not yet called — archive disabled.
            return
        archive_path = os.path.join(cache_dir, f"metal_pso_archive_{self._archive_salt()}")
        os.makedirs(cache_dir, exist_ok=True)

        # Apple's side of the cache grows without bound; trim it before we
        # add another entry of our own.
        try:
            self._reap_gpu_archiver_cache()
        except Exception:
            pass  # best-effort housekeeping, never fatal

        # Drop archives from previous codegen versions (including the
        # legacy unsalted ``metal_pso_archive`` and any orphaned
        # serialize temp files) — they'd never be read again.
        import glob  # noqa: PLC0415
        import time  # noqa: PLC0415

        # Archives written within the last day are kept as well: checkouts
        # with different codegen sources sharing this cache directory would
        # otherwise delete each other's archives on every process start.
        if os.path.exists(archive_path):
            try:
                os.utime(archive_path)
            except OSError:
                pass
        for old in glob.glob(os.path.join(cache_dir, "metal_pso_archive*")):
            if old == archive_path:
                continue
            grace = 3600 if ".tmp." in os.path.basename(old) else 24 * 3600
            try:
                if time.time() - os.path.getmtime(old) < grace:
                    continue
            except OSError:
                continue
            try:
                os.remove(old)
            except OSError:
                pass

        # Size sanity cap: a runaway archive is worse than a cold cache
        # (multi-GB serialize at every exit, and Apple's serializer has
        # been observed to crash on very large files).
        max_bytes = int(os.environ.get("WARP_METAL_PSO_ARCHIVE_MAX_MB", "1024") or "0") * 1024 * 1024
        if max_bytes > 0 and os.path.exists(archive_path) and os.path.getsize(archive_path) > max_bytes:
            try:
                os.remove(archive_path)
            except OSError:
                pass

        Metal = self._Metal
        try:
            import Foundation  # noqa: PLC0415
        except ImportError as exc:
            raise MetalDispatchError("Foundation unavailable; cannot construct NSURL for archive path") from exc

        desc = Metal.MTLBinaryArchiveDescriptor.alloc().init()
        if os.path.exists(archive_path):
            # Apple errors if the URL points to a non-existent file, so
            # only set it when the file is present. On a missing file we
            # fall through and create an empty archive.
            url = Foundation.NSURL.fileURLWithPath_(archive_path)
            desc.setUrl_(url)
        archive, err = self._device.newBinaryArchiveWithDescriptor_error_(desc, None)
        if archive is None:
            # Treat as a soft failure — disable archiving for this run.
            raise MetalDispatchError(f"newBinaryArchiveWithDescriptor failed for {archive_path!r}: {err}")
        self._archive = archive
        self._archive_path = archive_path

    def _serialize_archive_if_dirty(self) -> None:
        """Write the archive to disk if any new PSO was added this run.

        Called from ``atexit``; failures are logged but never raised so
        a stale cache can't crash the interpreter at shutdown. The write
        goes to a temp file first and is renamed into place so a process
        killed mid-serialize (training runs, test timeouts) can't leave
        a truncated archive for the next process to choke on.
        """
        if self._archive is None or self._archive_path is None or not self._archive_dirty:
            return
        # Best effort: the archive is only a cache, and concurrent processes
        # (test runners, training workers) race on the same directory, so
        # failures are logged at debug level and never raised.
        from warp._src.logger import log_debug  # noqa: PLC0415

        tmp_path = f"{self._archive_path}.tmp.{os.getpid()}"
        try:
            import Foundation  # noqa: PLC0415

            os.makedirs(os.path.dirname(self._archive_path), exist_ok=True)
            tmp_url = Foundation.NSURL.fileURLWithPath_(tmp_path)
            ok, err = self._archive.serializeToURL_error_(tmp_url, None)
            if not ok:
                log_debug(f"MetalDispatcher: failed to serialize binary archive: {err}")
                return
            # ``os.replace`` is atomic, so a concurrent reader sees either the
            # old archive or the complete new one.
            os.replace(tmp_path, self._archive_path)
            self._archive_dirty = False
        except Exception as exc:
            log_debug(f"MetalDispatcher: archive serialize raised {exc!r}")
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    @staticmethod
    def _hash(source: str) -> str:
        return hashlib.sha256(source.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # Buffer allocation
    # ------------------------------------------------------------------

    def add_resident_resource(self, mtl_buf) -> None:
        """Mark ``mtl_buf`` as reachable via raw ``gpuAddress`` dereference.

        Buffers registered here are declared to every subsequent compute
        encoder with ``useResource:usage:`` (read+write) so kernels that
        chase descriptor-embedded addresses (BVH / mesh queries) get
        residency and hazard tracking without an encoder binding. Idempotent
        per buffer object; entries live for the dispatcher's lifetime unless
        removed via :meth:`remove_resident_resource`.
        """
        if id(mtl_buf) in self._resident_ids:
            return
        self._resident_ids.add(id(mtl_buf))
        self._resident_resources.append(mtl_buf)

    def remove_resident_resource(self, mtl_buf) -> None:
        """Drop ``mtl_buf`` from the resident set (e.g. on ``Bvh.__del__``)."""
        if id(mtl_buf) not in self._resident_ids:
            return
        self._resident_ids.discard(id(mtl_buf))
        # Copy-on-write, so loops over the old list are unaffected. This runs
        # from finalizers, which a GC can start inside the comprehension of
        # another removal: rebuild if the list was replaced meanwhile, so
        # the nested removal is not undone.
        while True:
            old = self._resident_resources
            new = [r for r in old if r is not mtl_buf]
            if self._resident_resources is old:
                self._resident_resources = new
                break
        # Force a full re-apply on the next dispatch — the applied-count
        # bookkeeping is positional and just went stale.
        self._resident_encoder = None
        self._resident_applied = 0

    def _apply_resident_resources(self, encoder) -> None:
        """Declare any not-yet-declared resident resources to ``encoder``."""
        resources = self._resident_resources
        n = len(resources)
        if n == 0:
            return
        if self._resident_encoder is encoder and self._resident_applied >= n:
            return
        start = self._resident_applied if self._resident_encoder is encoder else 0
        usage = self._usage_read_write
        for r in resources[start:n]:
            encoder.useResource_usage_(r, usage)
        # A finalizer (``remove_resident_resource``) may have replaced the
        # list during the loop; then the positional count is stale and the
        # next call must re-declare from the start (it already reset it).
        if self._resident_resources is resources:
            self._resident_encoder = encoder
            self._resident_applied = n

    def fill_zero(self, mtl_buf, nbytes: int) -> None:
        """Zero a region of an ``MTLBuffer`` via a blit encoder.

        Used by ``launch_metal_kernel_native`` to match MLX's
        ``init_value=0`` semantics for atomic-output kernels whose
        outputs would otherwise inherit the user's prior data
        (because the wp.array's MTLBuffer is bound directly instead
        of a fresh MLX allocation).

        Reuses the in-flight command buffer so the fill is part of
        the same async stream as the surrounding launches.
        """
        if nbytes <= 0:
            return
        if self._record_state is not None:
            # Blit commands cannot be encoded into a compute ICB, but the
            # compute-kernel fill can — record it so the zero re-runs on
            # every replay (a replayed atomic accumulator must restart at 0).
            self.device_fill(mtl_buf, 0, nbytes)
            return
        Metal = self._Metal
        # End the live compute encoder, if any, so we can switch to a
        # blit encoder. Reopen the compute encoder after — minor
        # ObjC churn but only on atomic-output launches.
        had_encoder = self._encoder is not None
        if had_encoder:
            self._encoder.endEncoding()
            self._encoder = None
        if self._cmd_buf is None:
            self._cmd_buf = self._command_queue.commandBuffer()
            if self._cmd_buf is None:
                raise MetalDispatchError("MTLCommandQueue commandBuffer returned None")
            self._inflight_refs = []
        blit = self._cmd_buf.blitCommandEncoder()
        blit.fillBuffer_range_value_(mtl_buf, Metal.NSMakeRange(0, nbytes), 0)
        blit.endEncoding()
        self._inflight_refs.append(mtl_buf)

    # ------------------------------------------------------------------
    # Device-side host-op equivalents (recordable into ICB graphs)
    # ------------------------------------------------------------------

    def _device_op(self, entry_point: str):
        return self.compile(_DEVICE_OPS_SOURCE, entry_point)

    @staticmethod
    def _op_tg(n: int) -> tuple[int, int, int]:
        return (min(256, n), 1, 1)

    def device_fill(self, mtl_buf, value: int, nbytes: int, offset: int = 0) -> None:
        """Fill ``nbytes`` of ``mtl_buf`` starting at byte ``offset`` with the
        byte ``value`` (C ``memset`` semantics) via a compute dispatch.

        Goes through :meth:`dispatch`, so inside a recording it is encoded
        into the ICB and re-runs on every replay — the correct semantics
        for fills captured inside a graph, which the host/blit paths can't
        provide.
        """
        if nbytes <= 0:
            return
        value &= 0xFF
        if offset % 4 == 0 and nbytes % 4 == 0:
            word = value * 0x01010101
            n = nbytes // 4
            pso = self._device_op("wp_fill4")
            bindings = [mtl_buf, _u32(word), _u32(offset // 4)]
        else:
            n = nbytes
            pso = self._device_op("wp_fill1")
            bindings = [mtl_buf, _u32(value), _u32(offset)]
        self.dispatch(pso, bindings, (n, 1, 1), self._op_tg(n), binding_modes=["w", None, None])

    def device_memtile(self, mtl_buf, pattern: bytes, reps: int, offset: int = 0) -> None:
        """Tile ``pattern`` ``reps`` times into ``mtl_buf`` at byte ``offset``
        via a compute dispatch (``wp_memtile_host`` equivalent, recordable)."""
        patlen = len(pattern)
        nbytes = patlen * reps
        if nbytes <= 0:
            return
        # All-same-byte patterns collapse to a plain fill (covers zeros and
        # e.g. float32 0x01010101-style splats).
        if pattern == bytes([pattern[0]]) * patlen:
            self.device_fill(mtl_buf, pattern[0], nbytes, offset)
            return
        if offset % 4 == 0 and patlen % 4 == 0:
            n = nbytes // 4
            pso = self._device_op("wp_tile4")
            bindings = [(pattern, patlen), mtl_buf, _u32(patlen // 4), _u32(offset // 4)]
        else:
            n = nbytes
            pso = self._device_op("wp_tile1")
            bindings = [(pattern, patlen), mtl_buf, _u32(patlen), _u32(offset)]
        self.dispatch(pso, bindings, (n, 1, 1), self._op_tg(n), binding_modes=[None, "w", None, None])

    def device_copy(self, dst_buf, src_buf, nbytes: int, dst_off: int = 0, src_off: int = 0) -> None:
        """Copy ``nbytes`` from ``src_buf`` (+``src_off``) to ``dst_buf``
        (+``dst_off``) via a compute dispatch (recordable ``memcpy``)."""
        if nbytes <= 0:
            return
        if dst_off % 4 == 0 and src_off % 4 == 0 and nbytes % 4 == 0:
            n = nbytes // 4
            pso = self._device_op("wp_copy4")
            bindings = [src_buf, dst_buf, _u32(src_off // 4), _u32(dst_off // 4)]
        else:
            n = nbytes
            pso = self._device_op("wp_copy1")
            bindings = [src_buf, dst_buf, _u32(src_off), _u32(dst_off)]
        self.dispatch(pso, bindings, (n, 1, 1), self._op_tg(n), binding_modes=["r", "w", None, None])

    def alloc(self, nbytes: int):
        """Allocate a shared-storage ``MTLBuffer`` of ``nbytes`` bytes.

        Returns ``(mtl_buffer, cpu_ptr)``. The CPU pointer aliases the
        same bytes as the GPU view (unified memory + shared storage),
        so host code can read/write through ``cpu_ptr`` and any
        subsequent compute pass that binds the buffer sees the latest
        bytes.

        Allocation is uninitialised — callers that need a zero-filled
        buffer should follow up with ``ctypes.memset(cpu_ptr, 0, n)``
        or queue a fill-kernel dispatch.

        ``WARP_METAL_ALLOC_GUARD_BYTES``: add that many extra bytes
        beyond ``nbytes`` to every allocation (defaults to ``4096`` —
        see the guard comment below; set to ``0`` to disable). Useful
        as a diagnostic for out-of-bounds writes and as protection
        against known one-element overshoots in upstream kernels.
        """
        if nbytes <= 0:
            raise ValueError(f"MetalDispatcher.alloc: nbytes must be positive, got {nbytes}")
        # Default guard: 4 KiB. Several mujoco_warp kernels (notably
        # ``_efc_contact_init``, ``_efc_contact_update``,
        # ``update_constraint_efc``, ``solve_done``, …) write one
        # element past the end of their nominal output array — confirmed
        # via the canary sanitiser. MLX's larger memory pool masked the
        # overshoot; ``MTLDevice newBufferWithLength`` packs allocations
        # tightly so the OOB writes corrupted adjacent ``wp.array``s.
        # Padding every allocation pushes the overshoot into a harmless
        # guard region until the upstream kernels are fixed. Both settings
        # are read from the environment once, in ``__init__``.
        guard = self._guard_bytes
        # ``WARP_METAL_CANARY``: pre-fill the guard region with a sentinel
        # byte (default ``0xAB``). Combined with the dispatcher's
        # post-launch scan (see ``_check_canaries``), this points the
        # finger at any kernel that wrote past its bound MTLBuffer.
        canary_enabled = self._canary_enabled
        # Round up to a 4-byte boundary so an atomic store of a 32-bit
        # type (``atomic_bool`` etc., which MSL implements as a 32-bit
        # atomic regardless of the logical element size) doesn't write
        # past the end of a small allocation. The wp.array's reported
        # size stays at ``nbytes``; the extra bytes only live in the
        # MTLBuffer to absorb size-mismatched stores.
        padded = (nbytes + 3) & ~3
        alloc_size = padded + guard
        buf = self._device.newBufferWithLength_options_(alloc_size, self._shared_storage)
        if buf is None:
            raise MetalDispatchError(f"MTLDevice newBufferWithLength failed for {alloc_size} bytes")
        # ``contents()`` returns a PyObjC ``objc.varlist``. ``as_buffer(n)``
        # gives a memoryview of the unified-memory bytes; the address
        # is stable for the MTLBuffer's lifetime and is what the GPU
        # sees too.
        import numpy as np  # noqa: PLC0415

        contents = buf.contents()
        mv = contents.as_buffer(alloc_size)
        # Resolve to an integer address via numpy's array interface —
        # cheaper than constructing a ctypes type.
        view = np.frombuffer(mv, dtype=np.uint8)
        addr = int(view.__array_interface__["data"][0])
        if canary_enabled and guard > 0:
            # Fill the guard region with a recognisable sentinel pattern.
            # ``_check_canaries`` later scans for any byte that isn't the
            # sentinel — that's an OOB write that needs investigation.
            # The 4-byte alignment padding stays out of the canary region
            # so atomic_bool writes (which span 4 bytes) don't trip it.
            view[padded:].fill(0xAB)
            self._canaries[buf] = (padded, alloc_size - padded)
        return buf, addr

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def check_canaries(self, label: str, bindings: list, slot_names: list | None = None) -> list[tuple]:
        """Scan ``bindings`` for any guard-region bytes that aren't the
        sentinel. Returns a list of
        ``(slot_index, slot_name, data_nbytes, first_bad_offset)`` for
        offenders. Empty if all canaries are intact (or canary mode
        is off).

        Use as a post-launch / post-sync diagnostic to identify which
        kernel writes past one of its bound ``MTLBuffer``s. The check
        forces a ``sync()`` because the GPU-side write to the guard
        region needs to be observable from the host.
        """
        if not self._canaries:
            return []
        import numpy as np  # noqa: PLC0415

        self.sync()
        offenders: list[tuple] = []
        for idx, entry in enumerate(bindings):
            buf = _binding_buffer(entry)
            if buf is None:
                continue  # ``setBytes`` payloads carry no guard region.
            info = self._canaries.get(buf)
            if info is None:
                continue
            entry = buf
            data_nbytes, guard_nbytes = info
            mv = entry.contents().as_buffer(data_nbytes + guard_nbytes)
            arr = np.frombuffer(mv, dtype=np.uint8)
            guard_slice = arr[data_nbytes:]
            if not np.all(guard_slice == 0xAB):
                first_bad = int(np.argmin(guard_slice == 0xAB))
                slot_name = slot_names[idx] if slot_names and idx < len(slot_names) else "?"
                offenders.append((idx, slot_name, data_nbytes, first_bad))
        if offenders:
            for slot, name, data_nbytes, first_bad in offenders:
                print(
                    f"[canary] {label}: slot {slot} {name!r} (data={data_nbytes}B) clobbered guard at +{first_bad}B",
                    flush=True,
                )
        return offenders

    def _check_threadgroup(self, pso, threadgroup) -> None:
        """Raise when ``threadgroup`` exceeds the pipeline's thread limit.

        A dispatch whose threadgroup is larger than the pipeline's
        ``maxTotalThreadsPerThreadgroup`` (below 1024 for kernels with many
        registers or a ``max_total_threads_per_threadgroup`` attribute) does
        nothing on Apple GPUs: no thread runs, the command buffer completes
        without an error and the outputs keep their old contents.
        """
        hit = self._pso_max_tpt.get(id(pso))
        if hit is None or hit[0] is not pso:
            hit = (pso, int(pso.maxTotalThreadsPerThreadgroup()))
            self._pso_max_tpt[id(pso)] = hit
        n = int(threadgroup[0]) * int(threadgroup[1]) * int(threadgroup[2])
        if n > hit[1]:
            name = self._pso_name.get(id(pso), "<unknown>")
            raise MetalDispatchError(
                f"Kernel {name!r}: threadgroup {tuple(int(v) for v in threadgroup)} has {n} threads, but the "
                f"compiled pipeline allows at most {hit[1]}; Metal would skip the dispatch without an error."
            )

    def dispatch(
        self,
        pso,
        bindings: list,
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        binding_modes: list | None = None,
        reads_resident: bool = False,
        extra_resources: list | None = None,
    ) -> None:
        """Encode one compute dispatch onto the in-flight command buffer.

        ``bindings`` is a list whose i-th entry becomes argument-slot
        ``i`` in the kernel. Each entry is either:

        * An ``MTLBuffer`` — bound via ``setBuffer:offset:atIndex:``.
        * A :class:`BufferSlice` — an ``MTLBuffer`` plus a byte offset,
          for an interior pointer into a larger allocation (a Warp array
          that is a view of another array's storage).
        * A ``(bytes-like, length)`` tuple — bound via
          ``setBytes:length:atIndex:`` (cheaper for small const args
          ≤4KB; avoids a buffer allocation).

        ``binding_modes`` is an optional parallel list of access modes
        (one per binding) used **only** by ICB recording to compute
        dependency chunks. Each entry is one of ``None`` /
        ``"r"`` / ``"w"`` / ``"rw"``. ``None`` (or ``binding_modes``
        omitted) keeps the safe per-command-barrier replay path.

        ``reads_resident`` declares that the kernel may read any of the
        dispatcher's resident resources through descriptor-embedded
        ``gpuAddress``es (BVH / mesh query kernels). Direct dispatch needs
        no extra work (residency is applied per encoder), but ICB
        recording folds the resident set into this command's resource
        list and read set so replay gets residency and RAW barriers
        against refit kernels that write those buffers.

        ``extra_resources`` is an optional list of ``(mtl_buffer, mode)``
        pairs for buffers the kernel accesses through raw ``gpuAddress``
        pointers (the ``__arg_ptrs`` bindless table) rather than bound
        argument slots. Each buffer is made resident for the dispatch
        (``useResource:usage:``) and participates in ICB dependency
        chunking with the given mode (``"r"`` / ``"w"`` / ``"rw"``), so
        RAW hazards against kernels that write those buffers through
        normal bindings still get barriers on replay.

        The caller is responsible for ordering bindings to match the
        kernel's signature.

        This does not commit the command buffer — call :meth:`flush`
        to schedule it for execution, or :meth:`sync` to wait for it.

        When :meth:`begin_record` has been called the dispatch is
        encoded into the in-flight ``MTLIndirectCommandBuffer`` slot
        instead, and *not* executed. Resolve via :meth:`end_record`
        and replay via :meth:`replay`.
        """
        Metal = self._Metal
        self._check_threadgroup(pso, threadgroup)
        if self._profile_dispatch:
            import time as _time  # noqa: PLC0415

            _prof_t0 = _time.perf_counter_ns()
        # Recording path: write the dispatch into an ICB slot. No
        # encoder commands hit the live cmd buffer until replay.
        if self._record_state is not None:
            self._record_dispatch(
                pso,
                bindings,
                grid,
                threadgroup,
                binding_modes,
                reads_resident=reads_resident,
                extra_resources=extra_resources,
            )
            if self._profile_dispatch:
                self._bump_stats(pso, grid, _time.perf_counter_ns() - _prof_t0)
            return
        if self._encoder is None:
            if self._cmd_buf is None:
                self._cmd_buf = self._command_queue.commandBuffer()
                if self._cmd_buf is None:
                    raise MetalDispatchError("MTLCommandQueue commandBuffer returned None")
                self._inflight_refs = []
            self._encoder = self._cmd_buf.computeCommandEncoder()
            if self._encoder is None:
                raise MetalDispatchError("MTLCommandBuffer computeCommandEncoder returned None")
        encoder = self._encoder
        self._apply_resident_resources(encoder)
        if extra_resources:
            # Bindless (``__arg_ptrs``) accesses: the buffers are not bound
            # to argument slots, so the encoder must be told explicitly to
            # make them resident before the dispatch. ``useResource`` is
            # encoder-scoped, so repeats across dispatches on the same
            # encoder are redundant but harmless.
            usage_r = Metal.MTLResourceUsageRead
            usage_w = Metal.MTLResourceUsageWrite
            for buf, mode in extra_resources:
                usage = usage_r if mode == "r" else (usage_w if mode == "w" else (usage_r | usage_w))
                encoder.useResource_usage_(buf, usage)
                # Retain until the command buffer completes — bindless
                # buffers never enter the bound-buffer runs below, so
                # they'd otherwise miss the in-flight ref that keeps
                # transient allocations alive while the GPU reads them.
                self._inflight_refs.append(buf)
        encoder.setComputePipelineState_(pso)
        # Bind buffers ONE slot at a time. The batched
        # ``setBuffers:offsets:withRange:`` form is fewer bridge crossings,
        # but PyObjC (12.1) leaks the tuple it builds for the ``id[]``
        # argument, which pinned every buffer ever bound: a freed
        # ``wp.array`` kept its MTLBuffer alive forever and long runs grew
        # by the full per-step allocation traffic (~700 MB/frame in
        # ``fem/example_kelvin_helmholtz``) until the OS killed them.
        # ``setBuffer:offset:atIndex:`` takes no array and does not leak
        # (see TestMetalBufferLifetime).
        set_buffer = encoder.setBuffer_offset_atIndex_
        set_bytes = encoder.setBytes_length_atIndex_
        inflight = self._inflight_refs
        n_inflight = len(inflight)
        for idx, entry in enumerate(bindings):
            if isinstance(entry, tuple) and len(entry) == 2:
                data, length = entry
                set_bytes(data, length, idx)
            elif isinstance(entry, BufferSlice):
                set_buffer(entry.buffer, entry.offset, idx)
                inflight.append(entry.buffer)
            else:
                set_buffer(entry, 0, idx)
                inflight.append(entry)
        shared = self._shared_ids
        touches_shared = bool(shared) and (
            any(id(b) in shared for b in inflight[n_inflight:])
            or any(id(b) in shared for b, _m in (extra_resources or ()))
            # Reached through descriptor gpuAddresses (e.g. the points of a
            # ``wp.Mesh`` built on a ``wp.from_torch`` array).
            or (reads_resident and self._resident_shared())
        )

        gx, gy, gz = grid
        tx, ty, tz = threadgroup
        encoder.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(gx, gy, gz),
            Metal.MTLSizeMake(tx, ty, tz),
        )
        # Apple's compute encoder does NOT auto-synchronise back-to-back
        # ``dispatchThreads`` calls — kernel B may see kernel A's
        # pre-write buffer view unless we insert this. The earlier
        # confusion about "memoryBarrierWithScope_ doesn't fix it" came
        # from the per-thread output-init prologue racing inside the
        # kernel *body*, which the barrier can't see across; that
        # prologue is now stripped by the native-dispatch wrapper. With
        # it gone the barrier is sufficient and we can batch dispatches
        # behind a single commit instead of paying one cmd-buffer per
        # launch (the previous policy was correct for safety but ~10×
        # slower on G1).
        encoder.memoryBarrierWithScope_(self._barrier_scope_buffers)
        self._dispatch_count += 1
        if touches_shared:
            self._cb_shared = True
            if not self._torch_batch_depth:
                # Torch may read or write the buffer as soon as the launch
                # returns: commit now (see ``metal_torch_sync``).
                self._flush_shared()
                self._dispatch_count = 0
        if self._cmd_buf is not None and (self._dispatch_count >= self._autoflush_every or self._gpu_idle()):
            # Bounded-memory dispatch: commit periodically so transient
            # refs in ``_inflight_refs`` get released by the GPU
            # completion handler. Doesn't block — a fresh cmd buffer
            # picks up the next dispatch on the same queue (commit order
            # is preserved, ``sync()`` drains the full chain). An idle GPU
            # gets the work right away (see ``_autoflush_every``).
            self.flush()
            self._dispatch_count = 0
        if self._profile_dispatch:
            self._bump_stats(pso, grid, _time.perf_counter_ns() - _prof_t0)

    def mark_shared(self, mtl_buf) -> None:
        """Record that ``mtl_buf`` is shared with another framework; work
        binding it is committed without batching (see ``_shared_ids``).
        Binds Torch's queue on the first call with Torch in use, and commits
        pending work so that work already queued on the buffer is ordered
        before the other framework's next access."""
        if mtl_buf is None:
            return
        self._shared_ids.add(id(mtl_buf))
        self._bind_torch_queue()
        self.flush()

    def _bind_torch_queue(self) -> None:
        """Resolve the Torch ordering mode once Torch has an MPS device and
        move Warp's command buffers onto Torch's queue (``"gpu"`` mode)."""
        if self._torch_mode is not None:
            return
        from warp._src import metal_torch_sync  # noqa: PLC0415

        if not metal_torch_sync.torch_mps_in_use():
            return
        mode = metal_torch_sync.requested_mode()
        if mode == "gpu":
            reason = None
            stream = metal_torch_sync.get_torch_stream()
            queue = None
            if stream is None:
                reason = metal_torch_sync.unavailable_reason()
            else:
                try:
                    queue = stream.command_queue()
                    if int(queue.device().registryID()) != int(self._device.registryID()):
                        reason = "Torch's MPS device is not Warp's Metal device"
                except Exception as e:
                    reason = f"{type(e).__name__}: {e}"
            if reason is not None:
                import warnings  # noqa: PLC0415

                warnings.warn(
                    "Warp could not bind Torch's MPS command queue "
                    f"({reason}); ordering Torch and Warp work with CPU fences instead (slower).",
                    stacklevel=3,
                )
                mode = "cpu"
            else:
                # Work already committed to Warp's own queue is not ordered
                # against Torch's queue: drain it once before switching.
                self.sync()
                self._command_queue = queue
                self._torch_stream = stream
        self._torch_mode = mode

    def _resident_shared(self) -> bool:
        """Whether a resident (descriptor-reached) buffer is shared."""
        shared = self._shared_ids
        return bool(shared) and any(id(r) in shared for r in self._resident_resources)

    def is_shared(self, mtl_buf) -> bool:
        """Whether ``mtl_buf`` is shared with another framework (see :meth:`mark_shared`)."""
        return mtl_buf is not None and id(mtl_buf) in self._shared_ids

    def orders_with_torch(self) -> bool:
        """Whether Warp encodes on Torch's MPS queue (``"gpu"`` mode)."""
        return self._torch_mode == "gpu"

    def _commit_cmd_buf(self, cmd_buf) -> None:
        """Commit ``cmd_buf``; if it touches a shared buffer, Torch's pending
        work is committed (``"gpu"``) or drained (``"cpu"``) first, so it runs
        before this command buffer."""
        if self._cb_shared:
            self._cb_shared = False
            mode = self._torch_mode
            if mode == "gpu":
                self._torch_stream.commit()
            elif mode == "cpu":
                from warp._src.metal_torch_sync import wait_for_torch  # noqa: PLC0415

                wait_for_torch()
        cmd_buf.commit()

    def _flush_shared(self) -> None:
        """Commit work on a shared buffer so Torch work issued after this
        call is ordered after it (on the shared queue, by commit order; in
        ``"cpu"`` mode, by waiting for it)."""
        self.flush()
        if self._torch_mode == "cpu":
            self.sync()

    def begin_torch_batch(self) -> None:
        """Keep launches on Torch-shared buffers batched until the matching
        :meth:`end_torch_batch` (see ``wp.metal_torch_batch``)."""
        self._torch_batch_depth += 1

    def end_torch_batch(self) -> None:
        if self._torch_batch_depth <= 0:
            raise MetalDispatchError("end_torch_batch() without begin_torch_batch()")
        self._torch_batch_depth -= 1
        if not self._torch_batch_depth and self._cb_shared:
            self._flush_shared()
            self._dispatch_count = 0

    def torch_fence(self) -> None:
        """Order all Warp work issued so far before Torch work issued
        afterwards, and Torch work issued so far before later Warp work."""
        if self._torch_mode is None:
            self._bind_torch_queue()
        if self._cmd_buf is not None:
            self._cb_shared = True
            self._flush_shared()
            self._dispatch_count = 0
        elif self._torch_mode == "gpu":
            self._torch_stream.commit()
        elif self._torch_mode == "cpu":
            from warp._src.metal_torch_sync import wait_for_torch  # noqa: PLC0415

            wait_for_torch()

    def unmark_shared(self, mtl_buf) -> None:
        """Forget a buffer registered with :meth:`mark_shared` (released)."""
        if mtl_buf is not None:
            self._shared_ids.discard(id(mtl_buf))

    def _gpu_idle(self) -> bool:
        """Whether every committed command buffer has finished executing
        (``MTLCommandBufferStatus`` 4 = Completed, 5 = Error)."""
        pending = self._pending_commits
        return not pending or pending[-1].status() >= 4

    def _bump_stats(self, pso, grid: tuple[int, int, int], elapsed_ns: int) -> None:
        """Record one dispatch's wall time into the per-kernel stats dict."""
        name = self._pso_name.get(id(pso), "<unknown>")
        slot = self._dispatch_stats.get(name)
        if slot is None:
            slot = [0, 0, 0]
            self._dispatch_stats[name] = slot
        slot[0] += 1
        slot[1] += elapsed_ns
        slot[2] += grid[0] * grid[1] * grid[2]

    def reset_dispatch_stats(self) -> None:
        """Clear accumulated per-kernel dispatch timings."""
        self._dispatch_stats.clear()

    def enable_dispatch_profile(self, enabled: bool = True) -> None:
        """Toggle per-kernel dispatch timing collection."""
        self._profile_dispatch = bool(enabled)

    def dispatch_stats(self, top: int | None = None) -> list[tuple[str, int, int, int]]:
        """Return per-kernel stats sorted by total time, descending.

        Each row is ``(name, count, total_ns, total_grid_elems)``.
        ``top`` truncates to that many rows; ``None`` returns all.
        """
        rows = [(name, slot[0], slot[1], slot[2]) for name, slot in self._dispatch_stats.items()]
        rows.sort(key=lambda r: r[2], reverse=True)
        return rows if top is None else rows[:top]

    def _end_encoder(self) -> None:
        """Close the live compute encoder, if any."""
        if self._encoder is not None:
            self._encoder.endEncoding()
            self._encoder = None

    def flush(self) -> None:
        """Commit the in-flight command buffer (fire and forget).

        Returns immediately; the GPU work runs asynchronously. The
        bound buffer references are held until the command buffer
        signals completion via the closure capture in the completion
        handler — Metal releases the handler block after invocation,
        which drops the closure and lets the buffers be GC'd.
        """
        if self._cmd_buf is None:
            return
        self._end_encoder()
        cmd_buf = self._cmd_buf
        refs = self._inflight_refs
        self._cmd_buf = None
        self._inflight_refs = []

        # Pin ``refs`` until the command buffer completes. Pruned by
        # status-polling on the next flush/sync (see the field docstring
        # in ``__init__`` for why a completion handler is unsafe).
        # MTLCommandBufferStatus: 4 = Completed, 5 = Error.
        self._inflight_refs_by_buf = [(cb, r) for cb, r in self._inflight_refs_by_buf if cb.status() < 4]
        self._inflight_refs_by_buf.append((cmd_buf, refs))
        self._commit_cmd_buf(cmd_buf)
        # Remember every fire-and-forget commit so :meth:`sync` can
        # block until *each* one has finished. See ``_pending_commits``
        # docstring for why a single newest-only tracker is not enough.
        self._pending_commits.append(cmd_buf)

    def sync(self, torch: bool = True) -> None:
        """Block until every committed command buffer is complete.

        Call before any host read of buffer contents (``.numpy()``,
        explicit ``wp.synchronize_device``, etc.).

        Must explicitly wait on *each* in-flight commit. Apple's
        ``MTLCommandQueue`` schedules command buffers in commit order,
        but execution can overlap — ``waitUntilCompleted`` on a newer
        buffer does **not** imply earlier ones are also finished, so the
        host can read stale unified-memory bytes from a still-running
        prior cmd buffer (observed empirically: 1-2 step lag on mjw step
        before this loop was added).
        """
        if torch and self._torch_mode in ("gpu", "cpu") and self._shared_ids:
            # Like ``cudaDeviceSynchronize``, wait for Torch's work too: a
            # host read after this must see Torch's writes to shared buffers.
            # ``torch=False`` skips that when no shared buffer is involved.
            from warp._src.metal_torch_sync import wait_for_torch  # noqa: PLC0415

            wait_for_torch()
        if self._cmd_buf is not None:
            self._end_encoder()
            cmd_buf = self._cmd_buf
            refs = self._inflight_refs
            self._cmd_buf = None
            self._inflight_refs = []
            self._commit_cmd_buf(cmd_buf)
            self._pending_commits.append(cmd_buf)
            del refs
        # Drain every fire-and-forget cmd buffer the dispatcher has
        # outstanding. They were committed to the same queue in commit
        # order; we wait sequentially so any host read after ``sync()``
        # sees a consistent post-execution view of every shared buffer.
        failed = None
        for cb in self._pending_commits:
            cb.waitUntilCompleted()
            if failed is None and cb.status() == 5:  # MTLCommandBufferStatusError
                failed = cb
        self._pending_commits = []
        # Everything has completed — release the pinned transient refs.
        self._inflight_refs_by_buf = []
        if failed is not None:
            # A command buffer batches up to ``_autoflush_every`` launches, so
            # a GPU fault (e.g. a page fault from an out-of-bounds access)
            # would otherwise silently discard all of their results.
            self._armed_loop_checks.clear()
            raise MetalDispatchError(f"Metal command buffer failed on the GPU: {failed.error()}")
        if self._sync_callbacks and not self._in_sync_callbacks:
            self._run_sync_callbacks()
        if self._armed_loop_checks:
            armed = list(self._armed_loop_checks.values())
            self._armed_loop_checks.clear()
            self._check_loop_overflow(armed)

    def add_sync_callback(self, fn) -> None:
        """Call ``fn()`` on the host after every completed :meth:`sync`.

        :meth:`sync` is the point where every launch committed so far has
        finished, so ``fn`` can read results of earlier launches from
        unified memory without waiting (e.g. device-side error flags that a
        CUDA kernel would have reported with ``printf``). It runs at every
        host read (``.numpy()``, ``wp.synchronize*``, copies to the host),
        after graph replays as well as eager launches, and once more from
        the ``atexit`` drain, so a flag set by the last launch of a script
        is still seen. ``fn`` should not launch or sync: a nested sync skips
        the callbacks, and work ``fn`` launches is completed before the outer
        sync returns. It unregisters itself by returning ``False``; a callback
        removed by an earlier one in the same round is not called. An
        exception from ``fn`` is reported as a warning and unregisters it.
        """
        self._sync_callbacks.append(fn)

    def remove_sync_callback(self, fn) -> None:
        """Unregister a callback added with :meth:`add_sync_callback` (no-op if absent)."""
        try:
            self._sync_callbacks.remove(fn)
        except ValueError:
            pass

    def _run_sync_callbacks(self) -> None:
        self._in_sync_callbacks = True
        try:
            for fn in list(self._sync_callbacks):
                if fn not in self._sync_callbacks:
                    continue  # removed by an earlier callback of this round
                try:
                    keep = fn()
                except Exception as exc:
                    import warnings  # noqa: PLC0415

                    warnings.warn(f"Metal sync callback {fn!r} raised {exc!r}; removed", stacklevel=3)
                    keep = False
                if keep is False:
                    self.remove_sync_callback(fn)
            if self._cmd_buf is not None or self._pending_commits:
                # A callback launched work: finish it too (callbacks skipped), so
                # the caller's host read after sync() still sees everything done.
                self.sync(torch=False)
        finally:
            self._in_sync_callbacks = False

    def _drain_at_exit(self) -> None:
        """``atexit`` hook: block until outstanding GPU work finishes.

        Never raises — shutdown must proceed even if the queue is in a
        bad state (e.g. a command buffer erred out).
        """
        try:
            self.sync(torch=False)
        except Exception:
            pass

    def has_pending_work(self) -> bool:
        """Return ``True`` if any recorded-but-unsynced GPU work exists
        (an open command buffer or committed-but-undrained buffers)."""
        return self._cmd_buf is not None or bool(self._pending_commits)

    # ------------------------------------------------------------------
    # Indirect-command-buffer graph capture & replay
    # ------------------------------------------------------------------

    def begin_record(self, max_commands: int = 4096, signature: Any = None) -> None:
        """Enter ICB recording mode.

        Subsequent :meth:`dispatch` calls write into an
        ``MTLIndirectCommandBuffer`` slot rather than executing live.
        Call :meth:`end_record` to return the captured graph.

        ``max_commands`` is the slot count of the ICB allocation; if
        recording exceeds it the dispatcher raises
        :class:`MetalDispatchError`. Pick a value comfortably above
        the dispatch count of whatever you're capturing — over-
        allocation is cheap, expansion is not.

        ``signature`` is an opaque caller-supplied tag stored on the
        graph so higher-level cache layers can detect when the
        captured workload has changed and invalidate.

        Nested recording is forbidden; live dispatches inside a
        capture region would split GPU state across two paths.
        """
        if self._record_state is not None or self._paused_record_state is not None:
            raise MetalDispatchError("Already recording an ICB graph; call end_record() first")
        Metal = self._Metal
        # Flush any in-flight encoder so live work doesn't accidentally
        # get encoded alongside the recording. The graph itself is
        # GPU-driven, so the caller still has to call ``replay`` +
        # ``sync`` to observe its effects.
        self._end_encoder()
        # ICB descriptors are immutable once handed to ``newIndirectCommandBuffer``,
        # so we always build a fresh one — but cache the constructor
        # call across captures.
        if self._icb_desc is None:
            self._icb_desc = Metal.MTLIndirectCommandBufferDescriptor.alloc().init()
            self._icb_desc.setCommandTypes_(Metal.MTLIndirectCommandTypeConcurrentDispatchThreads)
            self._icb_desc.setInheritBuffers_(False)
            self._icb_desc.setInheritPipelineState_(False)
        # ``maxKernelBufferBindCount`` must cover the widest kernel
        # signature we'll ever record. mujoco_warp kernels rarely
        # exceed 30 buffer slots; 31 is Metal's documented hardware
        # limit, so use that as a safe default.
        self._icb_desc.setMaxKernelBufferBindCount_(31)
        icb = self._device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options_(
            self._icb_desc, max_commands, 0
        )
        if icb is None:
            raise MetalDispatchError(
                f"newIndirectCommandBufferWithDescriptor returned None for max_commands={max_commands}"
            )
        self._record_state = {
            "icb": icb,
            "max": max_commands,
            "count": 0,
            "resources_set": set(),  # id(buffer) → buffer, for dedupe
            "resources": [],
            "owned_buffers": [],
            "signature": signature,
            # Dependency-aware chunking. Each closed chunk is a
            # (start, length) tuple of consecutive command indices
            # known to have NO read/write conflict on any shared
            # buffer; commands within a chunk can execute concurrently
            # at replay time. ``chunk_start`` is the index of the
            # first command in the still-open chunk; ``chunk_reads``
            # / ``chunk_writes`` track which buffer pointers the open
            # chunk's commands have touched so far. The next dispatch
            # closes the open chunk if it would conflict.
            "chunks": [],
            "chunk_start": 0,
            "chunk_reads": set(),
            "chunk_writes": set(),
            # Set to ``True`` the first time a caller passes
            # ``binding_modes``. When ``False``, we fall back to the
            # safe per-command-range replay; chunking is meaningless
            # unless someone actually told us which bindings are
            # read-only vs written.
            "has_modes": False,
            # GPU-conditional structure, recorded as a tree: ``root`` is
            # the top-level block (a list of children); ``stack`` holds the
            # open gated-region / loop nodes, innermost last. Children are
            # ``["cmds", lo, hi]`` command runs, ``["gate", flag_buf,
            # flag_off, negate, snapshot, block]`` and ``["loop", flag_buf,
            # flag_off, max_iters, block]``. ``conditional`` flips to True
            # on the first gated region / loop so plain graphs keep the
            # cheaper flat replay.
            "root": [],
            "stack": [],
            "conditional": False,
            # Per-command kernel entry names for diagnostics
            # (``replay_timed`` attribution).
            "names": [],
            # Per-command ``(pso, [(buffer, offset, slot)...], grid, tg)``
            # so the commands can be re-encoded into a larger ICB when the
            # recording outgrows ``max`` (see ``_grow_icb``).
            "specs": [],
            # Every buffer a recorded command may write (``id``), and the
            # replay refresh hooks with the buffers they read on the host
            # (``add_record_refresh``).
            "all_writes": set(),
            "refresh": [],
        }

    def add_record_refresh(self, fn, keep: Any = None, source: Any = None) -> None:
        """Run ``fn()`` on the host before every replay of the graph being recorded.

        The replay syncs first, so ``fn`` sees all queued work finished and
        no earlier replay still reading what it rewrites. ``keep`` stays
        alive with the graph; a ``(obj, release)`` pair has ``release()``
        called when the graph is collected. ``source`` is the buffer ``fn``
        reads: a graph whose own commands write it is rejected at
        :meth:`end_record`, since a host refresh before the replay could not
        see those writes.
        """
        st = self._record_state
        if st is None:
            raise MetalDispatchError("add_record_refresh() outside a recording")
        st["refresh"].append((fn, keep, source))

    def record_writes(self) -> set:
        """``id``s of the buffers the commands of the graph being recorded may
        write; the set keeps growing until :meth:`end_record` and stays valid
        after it."""
        st = self._record_state
        if st is None:
            raise MetalDispatchError("record_writes() outside a recording")
        return st["all_writes"]

    def end_record(self) -> MetalGraph:
        """Exit recording mode and return the captured :class:`MetalGraph`."""
        if self._record_state is None:
            raise MetalDispatchError("Not currently recording an ICB graph")
        st = self._record_state
        self._record_state = None
        self._paused_record_state = None
        if st["stack"]:
            kind = st["stack"][-1][0]
            what = "end_loop()" if kind == "loop" else "end_gated_region()"
            raise MetalDispatchError(f"end_record() with a {kind} region still open; call {what} first")
        # Close the still-open chunk. Only emit chunk info if at least
        # one dispatch passed ``binding_modes``; otherwise the chunks
        # would all conservatively collapse to length-1 anyway and we
        # gain nothing -- falling back to the per-command-range replay
        # is simpler and identical in behaviour.
        chunks: list[tuple[int, int]] | None
        if st["has_modes"]:
            if st["count"] > st["chunk_start"]:
                st["chunks"].append((st["chunk_start"], st["count"] - st["chunk_start"]))
            chunks = st["chunks"] or None
        else:
            chunks = None
        program = None
        loop_checks = None
        if st["conditional"]:
            if chunks is None:
                # No ``binding_modes`` ever recorded, so ``st["chunks"]``
                # holds region-boundary closes without any conflict
                # analysis inside them -- unsafe to execute concurrently.
                # Synthesize the per-command fallback explicitly so gated
                # regions still map onto executable ranges.
                chunks = [(i, 1) for i in range(st["count"])]
            loop_checks = []
            ctrl_resident: dict = {}
            loop_spans: list = []
            program = self._build_program(
                st["root"], chunks, st["owned_buffers"], loop_checks, ctrl_resident, loop_spans
            )
            # Buffers the control ops reach only through descriptor
            # addresses (flags, range tables, snapshots, the descriptor
            # table itself) must be declared resident on replay.
            for buf in [*ctrl_resident.values(), *(op[1] for op in program if op[0] == _OP_CTRL)]:
                if id(buf) not in st["resources_set"]:
                    st["resources_set"].add(id(buf))
                    st["resources"].append(buf)
            # Conditional replay executes whole command runs as single
            # ranges; ICB command barriers keep the dependency order that
            # chunk boundaries describe (verified to serialize dependent
            # dispatches within one ``executeCommandsInBuffer`` range).
            icb = st["icb"]
            for start, _length in chunks:
                if start > 0:
                    icb.indirectComputeCommandAtIndex_(start).setBarrier()
        elif chunks is not None and _FLAT_SINGLE_RANGE:
            # Flat graph: the same ICB command barriers, so :meth:`replay` executes all
            # commands as ONE range (an encoder barrier + execute per chunk costs ~4 us of
            # GPU time per chunk vs ~1.2 us, and host time per chunk).
            icb = st["icb"]
            for start, _length in chunks:
                if start > 0:
                    icb.indirectComputeCommandAtIndex_(start).setBarrier()
            chunks = [(0, st["count"])] if st["count"] > 0 else None
        for _fn, _keep, source in st["refresh"]:
            if source is not None and (not st["has_modes"] or id(source) in st["all_writes"]):
                for _f, keep, _s in st["refresh"]:
                    if isinstance(keep, tuple) and len(keep) == 2 and callable(keep[1]):
                        keep[1]()
                raise MetalDispatchError(
                    "A captured kernel reads array members of a struct array that a command in the same graph "
                    "writes (or whose writes are unknown); the per-replay refresh of its pointer table (or check "
                    "of its element bindings) could not see those writes. Launch the reading kernel outside the "
                    "capture."
                )
        graph = MetalGraph(
            icb=st["icb"],
            count=st["count"],
            resources=st["resources"],
            owned_buffers=st["owned_buffers"],
            signature=st["signature"],
            chunks=chunks,
            program=program,
            names=st["names"],
            loop_checks=loop_checks or None,
        )
        if program is not None and loop_spans:
            graph._loop_spans = loop_spans
        if st["refresh"]:
            import weakref  # noqa: PLC0415

            graph._refresh = [fn for fn, _keep, _src in st["refresh"]]
            graph._refresh_keep = [keep for _fn, keep, _src in st["refresh"]]
            for keep in graph._refresh_keep:
                if isinstance(keep, tuple) and len(keep) == 2 and callable(keep[1]):
                    weakref.finalize(graph, keep[1])
        return graph

    def pause_record(self) -> None:
        """Suspend the active recording; dispatches run live until
        :meth:`resume_record` (``wp.capture_pause`` on Metal)."""
        if self._record_state is None:
            raise MetalDispatchError("pause_record() without an active recording")
        self._paused_record_state = self._record_state
        self._record_state = None

    def resume_record(self) -> None:
        """Resume a recording suspended by :meth:`pause_record`."""
        if self._paused_record_state is None:
            raise MetalDispatchError("resume_record() without a paused recording")
        if self._record_state is not None:
            raise MetalDispatchError("resume_record() while another recording is active")
        # Live work issued while paused must not interleave with the
        # graph's commands in a shared encoder.
        self._end_encoder()
        self._record_state = self._paused_record_state
        self._paused_record_state = None

    @staticmethod
    def _close_open_chunk(st) -> None:
        """Close the recording's open dependency chunk (region boundaries)."""
        if st["count"] > st["chunk_start"]:
            st["chunks"].append((st["chunk_start"], st["count"] - st["chunk_start"]))
            st["chunk_start"] = st["count"]
            st["chunk_reads"] = set()
            st["chunk_writes"] = set()

    @staticmethod
    def _current_block(st) -> list:
        return st["stack"][-1][-1] if st["stack"] else st["root"]

    def _require_recording(self, what: str):
        st = self._record_state
        if st is None:
            raise MetalDispatchError(f"{what} is only valid while recording")
        return st

    def begin_gated_region(self, flag_buf, flag_offset: int = 0, negate: bool = False, snapshot: bool = False) -> None:
        """Start a GPU-conditional region inside an active recording.

        Every dispatch recorded until the matching
        :meth:`end_gated_region` executes on replay only while the
        int32 at byte ``flag_offset`` of ``flag_buf`` reads nonzero (zero
        when ``negate`` is set) — evaluated on the GPU timeline at the
        region's position in the graph, so a command *earlier in the same
        graph* (or an earlier replay) can flip the flag and skip the
        region's work. This is the Metal equivalent of a CUDA conditional
        graph node; the canonical use is an iterative solver whose
        per-world convergence kernel decrements a "worlds still solving"
        counter.

        With ``snapshot`` the flag is latched once when the region is
        entered (``wp.capture_if`` semantics): kernels inside the region
        that rewrite the flag do not change which of its later commands
        run. Without it every gated run of chunks re-reads the flag.

        Skipped regions still cost their inter-chunk barriers plus one
        tiny gate dispatch, but no kernel threads launch — the
        ``executeCommandsInBuffer:indirectBuffer:`` ranges collapse to
        zero length.

        Regions (and loops, see :meth:`begin_loop`) nest up to
        ``_MAX_CONDS`` levels; an inner command runs only while every
        enclosing condition holds. An empty region (no dispatches
        recorded inside) costs nothing.
        """
        st = self._require_recording("begin_gated_region()")
        self._push_node(st, ["gate", flag_buf, int(flag_offset), bool(negate), bool(snapshot), []])

    def end_gated_region(self) -> None:
        """Close the gated region opened by :meth:`begin_gated_region`."""
        st = self._record_state
        if st is None or not st["stack"] or st["stack"][-1][0] != "gate":
            raise MetalDispatchError("end_gated_region() without a matching begin_gated_region()")
        self._pop_node(st)

    def begin_loop(self, flag_buf, flag_offset: int = 0, max_iters: int = 1) -> None:
        """Start a GPU-conditional loop (``wp.capture_while`` on Metal).

        The commands recorded until :meth:`end_loop` form the loop body.
        Replay unrolls the body ``max_iters`` times; at the start of each
        iteration the int32 flag is latched and the iteration's commands
        run only if it was nonzero, so once a body kernel clears the flag
        every remaining iteration collapses to gate dispatches and
        barriers. ``max_iters`` bounds the iteration count — a loop still
        running when the budget is exhausted stops there (replay warns,
        see :meth:`replay`); the body is recorded once, so the ICB holds a
        single copy regardless of ``max_iters``.
        """
        st = self._require_recording("begin_loop()")
        max_iters = int(max_iters)
        if max_iters < 1:
            raise MetalDispatchError(f"begin_loop(): max_iters must be >= 1, got {max_iters}")
        self._push_node(st, ["loop", flag_buf, int(flag_offset), max_iters, []])

    def end_loop(self) -> None:
        """Close the loop opened by :meth:`begin_loop`."""
        st = self._record_state
        if st is None or not st["stack"] or st["stack"][-1][0] != "loop":
            raise MetalDispatchError("end_loop() without a matching begin_loop()")
        self._pop_node(st)

    _MAX_CONDS = 8

    def _push_node(self, st, node: list) -> None:
        if len(st["stack"]) >= self._MAX_CONDS:
            raise MetalDispatchError(
                f"Metal graph conditionals nest at most {self._MAX_CONDS} levels deep "
                "(capture_if / capture_while / gated regions)"
            )
        # Structure boundaries must coincide with chunk boundaries: the
        # gate's range table covers whole chunks only.
        self._close_open_chunk(st)
        self._current_block(st).append(node)
        st["stack"].append(node)
        st["conditional"] = True

    def _pop_node(self, st) -> None:
        self._close_open_chunk(st)
        st["stack"].pop()

    def _record_cmd_index(self, st) -> None:
        """Attach the command about to be recorded (index ``st["count"]``)
        to the innermost open block of the conditional tree."""
        block = self._current_block(st)
        idx = st["count"]
        if block and block[-1][0] == "cmds" and block[-1][2] == idx:
            block[-1][2] = idx + 1
        else:
            block.append(["cmds", idx, idx + 1])

    def _build_program(
        self,
        root: list,
        chunks: list,
        owned_buffers: list,
        loop_checks: list,
        resident: dict | None = None,
        loop_spans: list | None = None,
    ) -> list:
        """Flatten the recorded conditional tree into a replay program.

        Loops are unrolled ``max_iters`` times here, so replay is a single
        pass over a flat op list. Per-node GPU state (range tables,
        condition snapshots) is allocated once and shared by every
        unrolled copy -- the copies execute strictly in order, separated
        by barriers.
        """
        program: list = []
        if resident is None:
            resident = {}
        if loop_spans is None:
            loop_spans = []

        def owned_word():
            buf, addr = self.alloc(4)
            ctypes.memset(addr, 0, 4)
            owned_buffers.append(buf)
            return buf, addr

        def conds_params(conds):
            negmask = 0
            for k, (_b, _o, neg) in enumerate(conds):
                if neg:
                    negmask |= 1 << k
            # Pre-packed ``WpGateParams`` plus the flag bindings. Only the
            # ``nflags`` slots the kernel reads are bound.
            return (struct.pack("<II", len(conds), negmask), tuple(conds))

        cmd_tables: dict[int, tuple] = {}
        snapshots: dict[int, Any] = {}

        def emit(block, conds):
            for node in block:
                kind = node[0]
                if kind == "cmds":
                    # Chunk boundaries inside the run are enforced by ICB
                    # command barriers (``setBarrier`` on every chunk's first
                    # command, see ``end_record``), so the whole run executes
                    # as ONE range -- encoding cost per run is constant
                    # instead of one execute + barrier per chunk.
                    lo, hi = node[1], node[2]
                    if not conds:
                        program.append((_OP_EXEC, lo, hi - lo))
                        continue
                    table = cmd_tables.get(id(node))
                    if table is None:
                        full_buf, full_addr = self.alloc(8)
                        ranges_buf, _ = self.alloc(8)
                        packed = (ctypes.c_uint32 * 2).from_address(full_addr)
                        packed[0] = lo
                        packed[1] = hi - lo
                        owned_buffers.extend((full_buf, ranges_buf))
                        table = (ranges_buf, full_buf)
                        cmd_tables[id(node)] = table
                    ranges_buf, full_buf = table
                    program.append((_OP_GATE, tuple(conds), conds_params(conds), ranges_buf, full_buf))
                    program.append((_OP_EXEC_IND, ranges_buf, 0))
                elif kind == "direct":
                    spec, gate = node[1], node[2]
                    if conds:
                        # Recorded inside a region, so ``spec`` is the gated
                        # variant reading ``gate_buf`` (see ``_record_direct``).
                        gate_buf, full_buf = gate
                        program.append((_OP_GATE, tuple(conds), conds_params(conds), gate_buf, full_buf))
                    program.append((_OP_DIRECT, spec))
                elif kind == "gate":
                    _k, flag_buf, flag_off, negate, snapshot, body = node
                    if not body:
                        continue
                    if snapshot:
                        snap = snapshots.get(id(node))
                        if snap is None:
                            snap = owned_word()
                            snapshots[id(node)] = snap
                        snap = snap[0]
                        program.append((_OP_SNAPSHOT, flag_buf, flag_off, snap))
                        emit(body, [*conds, (snap, 0, negate)])
                    else:
                        emit(body, [*conds, (flag_buf, flag_off, negate)])
                elif kind == "loop":
                    _k, flag_buf, flag_off, max_iters, body = node
                    snap_word = snapshots.get(id(node))
                    if snap_word is None:
                        snap_word = owned_word()
                        snapshots[id(node)] = snap_word
                    snap, snap_addr = snap_word
                    inner = [*conds, (snap, 0, False)]
                    program.append((_OP_MARK, 0, snap_addr))
                    for _ in range(max_iters):
                        program.append((_OP_SNAPSHOT, flag_buf, flag_off, snap))
                        if body:
                            emit(body, inner)
                    program.append((_OP_MARK, 1, snap_addr))
                    # Budget exhausted while the loop still wanted to run?
                    check_buf, check_addr = owned_word()
                    loop_checks.append((check_buf, check_addr, max_iters))
                    check_conds = [*conds, (flag_buf, flag_off, False)]
                    program.append((_OP_LOOP_CHECK, tuple(check_conds), conds_params(check_conds), check_buf))

        emit(root, [])
        # Fuse each snapshot with an immediately following gate that reads
        # the latched word (the common loop-iteration prologue): one
        # dispatch and one barrier fewer per unrolled iteration.
        fused: list = []
        i = 0
        while i < len(program):
            op = program[i]
            nxt = program[i + 1] if i + 1 < len(program) else None
            if (
                op[0] == _OP_SNAPSHOT
                and nxt is not None
                and nxt[0] == _OP_GATE
                and any(buf is op[3] and off == 0 for buf, off, _neg in nxt[1])
            ):
                fused.append((_OP_SNAP_GATE, nxt[1], nxt[2], nxt[3], nxt[4], op[1], op[2], op[3]))
                i += 2
                continue
            fused.append(op)
            i += 1
        # Strip the loop markers into ``loop_spans`` (op index ranges of
        # each unrolled loop execution in the final program).
        stripped: list = []
        open_spans: list = []
        for op in fused:
            if op[0] == _OP_MARK:
                if op[1] == 0:
                    open_spans.append(len(stripped))
                else:
                    loop_spans.append((open_spans.pop(), len(stripped), op[2]))
                continue
            stripped.append(op)
        loop_spans.sort()
        return self._encode_control_ops(stripped, owned_buffers, resident)

    def _encode_control_ops(self, program: list, owned_buffers: list, resident: dict) -> list:
        """Replace the control ops of ``program`` with ``(_OP_CTRL,
        desc_buf, offset)`` entries pointing at packed ``WpCtrlOp``
        descriptors in one graph-owned buffer. Every buffer a descriptor
        points at is added to ``resident`` (``id -> buffer``): replay must
        declare it with ``useResource`` since no argument slot binds it."""
        ctrl = [op for op in program if op[0] not in (_OP_EXEC, _OP_EXEC_IND, _OP_DIRECT)]
        if not ctrl:
            return program
        stride = (_CTRL_OP_SIZE + 15) & ~15
        desc_buf, desc_addr = self.alloc(stride * len(ctrl))
        owned_buffers.append(desc_buf)
        addr_cache: dict[int, int] = {}

        def addr(buf, off=0):
            base = addr_cache.get(id(buf))
            if base is None:
                base = int(buf.gpuAddress())
                addr_cache[id(buf)] = base
            return base + int(off)

        out = []
        k = 0
        for op in program:
            code = op[0]
            if code in (_OP_EXEC, _OP_EXEC_IND, _OP_DIRECT):
                out.append(op)
                continue
            flags = [0] * 8
            nflags = negmask = 0
            ranges = full = src = dst = 0
            if code == _OP_SNAPSHOT:
                kind = 1
                src, dst = addr(op[1], op[2]), addr(op[3])
            else:
                slots = op[1]
                nflags = len(slots)
                for j, (buf, off, neg) in enumerate(slots):
                    flags[j] = addr(buf, off)
                    if neg:
                        negmask |= 1 << j
                if code == _OP_LOOP_CHECK:
                    kind = 3
                    dst = addr(op[3])
                else:
                    ranges, full = addr(op[3]), addr(op[4])
                    if code == _OP_SNAP_GATE:
                        kind = 2
                        src, dst = addr(op[5], op[6]), addr(op[7])
                    else:
                        kind = 0
            struct.pack_into(
                _CTRL_OP_FMT,
                (ctypes.c_char * stride).from_address(desc_addr + k * stride),
                0,
                kind,
                nflags,
                negmask,
                0,
                *flags,
                ranges,
                full,
                src,
                dst,
            )
            for buf in _ctrl_op_buffers(op):
                resident.setdefault(id(buf), buf)
            out.append((_OP_CTRL, desc_buf, k * stride))
            k += 1
        return out

    def replay(self, graph: MetalGraph) -> None:
        """Execute ``graph`` on the GPU (fire-and-forget).

        Encodes one ``executeCommandsInBuffer`` call per command in
        the graph, with a ``memoryBarrierWithScope:`` between each
        pair. The per-command-range split is required because Apple's
        compute ICB executes commands concurrently by spec — a
        single multi-command range would race on any kernel chain
        with shared-buffer R/W dependencies.

        Replay piggybacks on the dispatcher's existing autoflush /
        sync machinery: the encoded executeCommandsInBuffer calls
        share the in-flight :class:`MTLCommandBuffer` with any
        non-graph dispatches and respect the same commit / wait
        semantics as :meth:`dispatch`.
        """
        if self._record_state is not None:
            raise MetalDispatchError("Cannot replay while a recording is open")
        self._run_refresh(graph)
        if graph._loop_checks:
            # Overflow from an earlier replay of this graph that has
            # already completed (non-blocking); the next sync point
            # reports replays still in flight.
            self._check_loop_overflow(graph._loop_checks)
            for check in graph._loop_checks:
                self._armed_loop_checks[check[1]] = check
        if graph.count == 0 and graph._program is None:
            return
        encoder = self._open_replay_encoder(graph)
        # Chunked range execution: one ``executeCommandsInBuffer``
        # per chunk of mutually-independent commands, with a barrier
        # only BETWEEN chunks. Without chunks (caller never passed
        # ``binding_modes``), fall back to per-command ranges + per-
        # command barriers. See :class:`MetalGraph` docstring for the
        # correctness argument.
        nsrange = self._NSMakeRange
        scope = self._barrier_scope_buffers
        icb = graph._icb
        chunks = graph._chunks
        if graph._program is not None:
            self._replay_program(encoder, graph)
        elif chunks is not None:
            last = len(chunks) - 1
            for i, (start, length) in enumerate(chunks):
                encoder.executeCommandsInBuffer_withRange_(icb, nsrange(start, length))
                if i < last:
                    encoder.memoryBarrierWithScope_(scope)
        else:
            for i in range(graph.count):
                encoder.executeCommandsInBuffer_withRange_(icb, nsrange(i, 1))
                encoder.memoryBarrierWithScope_(scope)
        # Count this as ``graph.count`` logical dispatches against
        # the autoflush threshold so the in-flight cmd buffer commits
        # at the same cadence as direct ``dispatch`` use.
        self._dispatch_count += graph.count
        shared = self._shared_ids
        if shared and (any(id(r) in shared for r in graph._resources) or self._resident_shared()):
            self._cb_shared = True
            if not self._torch_batch_depth:
                self._flush_shared()
                self._dispatch_count = 0
        if self._cmd_buf is not None and (self._dispatch_count >= self._autoflush_every or self._gpu_idle()):
            self.flush()
            self._dispatch_count = 0

    def _run_refresh(self, graph: MetalGraph) -> None:
        """Run ``graph``'s host refresh hooks (see :meth:`add_record_refresh`)."""
        if graph._refresh:
            self.sync()
            for fn in graph._refresh:
                fn()

    def _open_replay_encoder(self, graph: MetalGraph):
        """Return the live compute encoder, opening a command buffer /
        encoder if needed, with ``graph``'s resources declared on it and
        the graph pinned until the command buffer completes."""
        Metal = self._Metal
        if self._cmd_buf is None:
            self._cmd_buf = self._command_queue.commandBuffer()
            if self._cmd_buf is None:
                raise MetalDispatchError("MTLCommandQueue commandBuffer returned None")
            self._inflight_refs = []
        if self._encoder is None:
            self._encoder = self._cmd_buf.computeCommandEncoder()
            if self._encoder is None:
                raise MetalDispatchError("MTLCommandBuffer computeCommandEncoder returned None")
        encoder = self._encoder
        # Tell Metal all the buffers we're about to indirectly touch.
        # ``MTLResourceUsageRead | MTLResourceUsageWrite`` is the
        # conservative superset — declaring it strictly correctly per
        # binding would let the driver do tighter hazard tracking, but
        # we'd need to thread per-binding usage through the recording
        # path. Leave that as a follow-up.
        usage = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite
        if graph._resources:
            # One call for all of them (a call per resource costs ~0.4 us of host time each).
            encoder.useResources_count_usage_(graph._resources, len(graph._resources), usage)
        # BVH / mesh buffers reached via descriptor gpuAddresses — the
        # recorded resource list covers those known at record time; this
        # covers ones registered since.
        self._apply_resident_resources(encoder)
        # Keep both the graph and its owned buffers alive until the
        # cmd buffer completes — Metal can dereference them at any
        # point during GPU execution.
        self._inflight_refs.append(graph._icb)
        if graph._owned_buffers:
            self._inflight_refs.extend(graph._owned_buffers)
        return encoder

    def _replay_program(self, encoder, graph: MetalGraph) -> None:
        """Encode a conditional graph's flattened program (see
        :meth:`_build_program`), one barrier between consecutive ops.

        Unrolled ``capture_while`` loops make these programs long (tens of
        thousands of ops for nested solver loops), so the command buffer is
        committed every ``_REPLAY_COMMIT_OPS`` ops: the GPU then executes
        the program while the remainder is still being encoded. Commands
        on one queue run in commit order, so the split does not change
        ordering or the gate semantics.
        """
        nsrange = self._NSMakeRange
        scope = self._barrier_scope_buffers
        icb = graph._icb
        ctrl_pso = self._device_op("wp_icb_ctrl")
        one = self._Metal.MTLSizeMake(1, 1, 1)
        program = graph._program
        n_ops = len(program)
        spans = graph._loop_spans or ()
        n_spans = len(spans)
        next_span = 0
        active: list = []  # enclosing loop executions at op ``i``, outermost first
        inflight: list = []  # (command buffer, last op index) of this replay
        done_idx = -1  # every op up to here has finished on the GPU
        i = 0
        while i < n_ops:
            if i:
                # Commit what is encoded so far and continue in a fresh
                # command buffer (graph resources re-declared on its encoder).
                inflight.append((self._cmd_buf, i - 1))
                self.flush()
                if active:
                    # Early exit: a loop execution whose latched condition
                    # already read false on the GPU skips every remaining
                    # iteration (the flag only changes inside the body, which
                    # no longer runs), so stop encoding them. Bound the
                    # commands in flight so the GPU can report the latch
                    # before the whole unrolled budget has been encoded.
                    while inflight and (len(inflight) >= _REPLAY_MAX_INFLIGHT or inflight[0][0].status() >= 4):
                        cb, last = inflight.pop(0)
                        if cb.status() < 4:
                            cb.waitUntilCompleted()
                        if cb.status() != 4:
                            # Errored: its loop latches are not trustworthy,
                            # so encode the rest of the program unchanged
                            # (``sync()`` reports the error).
                            inflight.clear()
                            active.clear()
                            break
                        done_idx = last
                    for k, (start, end, addr) in enumerate(active):
                        if done_idx >= start and ctypes.c_int32.from_address(addr).value == 0:
                            i = end
                            del active[k:]
                            break
                    if i >= n_ops:
                        break
                encoder = self._open_replay_encoder(graph)
            barrier = encoder.memoryBarrierWithScope_
            exec_range = encoder.executeCommandsInBuffer_withRange_
            exec_indirect = encoder.executeCommandsInBuffer_indirectBuffer_indirectBufferOffset_
            set_pso = encoder.setComputePipelineState_
            set_buffer = encoder.setBuffer_offset_atIndex_
            set_offset = encoder.setBufferOffset_atIndex_
            dispatch = encoder.dispatchThreads_threadsPerThreadgroup_
            # Executing ICB commands leaves the encoder's own pipeline and
            # bindings unspecified, so control ops rebind after any.
            bound = None
            end = min(n_ops, i + _REPLAY_COMMIT_OPS)
            while i < end:
                while active and active[-1][1] <= i:
                    active.pop()
                while next_span < n_spans and spans[next_span][0] <= i:
                    span = spans[next_span]
                    next_span += 1
                    if span[1] > i:
                        active.append(span)
                op = program[i]
                code = op[0]
                if i:
                    barrier(scope)
                if code == _OP_CTRL:
                    if bound is op[1]:
                        set_offset(op[2], 0)
                    else:
                        set_pso(ctrl_pso)
                        set_buffer(op[1], op[2], 0)
                        bound = op[1]
                    dispatch(one, one)
                elif code == _OP_EXEC_IND:
                    exec_indirect(icb, op[1], op[2])
                    bound = None
                elif code == _OP_DIRECT:
                    spec = op[1]
                    set_pso(spec[0])
                    for buf, off, slot in spec[1]:
                        set_buffer(buf, off, slot)
                    dispatch(spec[5], spec[6])
                    bound = None
                else:
                    exec_range(icb, nsrange(op[1], op[2]))
                    bound = None
                i += 1

    def _check_loop_overflow(self, checks) -> None:
        """Report unrolled ``capture_while`` loops that exhausted their
        iteration budget in a completed replay (the GPU sets a sticky word
        per loop). Raises :class:`MetalCaptureWhileOverflowError` unless
        :data:`warp.config.metal_capture_while_truncate` opts into
        truncation, in which case it warns."""
        overflowed = []
        for _buf, addr, max_iters in checks:
            word = ctypes.c_int32.from_address(addr)
            if word.value:
                word.value = 0
                overflowed.append(max_iters)
        if not overflowed:
            return
        import warp.config  # noqa: PLC0415

        msg = (
            f"wp.capture_while() in a Metal graph was still running after its iteration budget of "
            f"{max(overflowed)}; the remaining iterations were skipped, so the graph's results are "
            "truncated. Record the loop under a larger wp.ScopedMetalCaptureWhileBudget(n) (or raise "
            "warp.config.metal_capture_while_max_iters) before capturing, or set "
            "warp.config.metal_capture_while_truncate = True to accept truncation."
        )
        if getattr(warp.config, "metal_capture_while_truncate", False):
            from warp._src.logger import log_warning  # noqa: PLC0415

            log_warning(msg, once=True)
            return
        raise MetalCaptureWhileOverflowError(msg)

    # Hardware bound on ``MTLCounterSampleBuffer`` length is 32 KiB =
    # 4096 uint64 timestamps = 2048 encoders (verified empirically on
    # M3 Max). Batch profiled commands so any graph size works.
    _TIMED_BATCH = 2048

    def replay_timed(self, graph: MetalGraph, iters: int = 1) -> list[tuple[str, float]]:
        """Execute ``graph`` once per ``iters`` with per-command GPU timing.

        Diagnostics-only replay: each ICB command runs in its own
        compute-pass encoder with GPU timestamp samples at the encoder
        stage boundaries, fence-chained so commands serialize exactly
        like the per-command-barrier replay. Returns one
        ``(entry_name, gpu_ns)`` row per command in graph order, with
        durations averaged over ``iters``.

        Compared to :meth:`replay` this measures pure GPU execution
        time per kernel — kernel cost separated from the Python /
        encoder dispatch overhead ``dispatch_stats`` mixes in. Expect
        a per-encoder floor of ~5-10 µs (stage-boundary sampling wraps
        the whole encoder); rows at the floor are dispatch-bound, rows
        above it are real GPU work.

        Caveats: gated regions are ignored (every command executes,
        ungated), direct-dispatched kernels (too much private memory for
        an ICB, see :meth:`compile`) are skipped, and timing runs synchronously (``waitUntilCompleted``
        per batch of ≤2048 commands). Apple GPUs only support
        stage-boundary counter sampling; raises
        :class:`MetalDispatchError` where even that is unavailable.
        """
        if self._record_state is not None:
            raise MetalDispatchError("Cannot replay while a recording is open")
        if graph.count == 0:
            return []
        self._run_refresh(graph)
        Metal = self._Metal
        if not self._device.supportsCounterSampling_(Metal.MTLCounterSamplingPointAtStageBoundary):
            raise MetalDispatchError("Device does not support stage-boundary counter sampling")
        ts_set = None
        for cs in self._device.counterSets():
            if str(cs.name()) == "timestamp":
                ts_set = cs
                break
        if ts_set is None:
            raise MetalDispatchError("Device exposes no timestamp counter set")
        # Drain in-flight work so the timed run measures only the graph.
        self.sync()

        names = graph._names or ["<unknown>"] * graph.count
        totals = [0.0] * graph.count
        usage = Metal.MTLResourceUsageRead | Metal.MTLResourceUsageWrite
        fence = self._device.newFence()
        sdesc = Metal.MTLCounterSampleBufferDescriptor.alloc().init()
        sdesc.setCounterSet_(ts_set)
        sdesc.setStorageMode_(Metal.MTLStorageModeShared)
        nsrange = self._NSMakeRange

        for _ in range(iters):
            for batch_lo in range(0, graph.count, self._TIMED_BATCH):
                batch_n = min(self._TIMED_BATCH, graph.count - batch_lo)
                sdesc.setSampleCount_(2 * batch_n)
                sbuf, err = self._device.newCounterSampleBufferWithDescriptor_error_(sdesc, None)
                if sbuf is None:
                    raise MetalDispatchError(f"newCounterSampleBufferWithDescriptor failed: {err}")
                cmd_buf = self._command_queue.commandBuffer()
                if cmd_buf is None:
                    raise MetalDispatchError("MTLCommandQueue commandBuffer returned None")
                for j in range(batch_n):
                    pdesc = Metal.MTLComputePassDescriptor.computePassDescriptor()
                    att = pdesc.sampleBufferAttachments().objectAtIndexedSubscript_(0)
                    att.setSampleBuffer_(sbuf)
                    att.setStartOfEncoderSampleIndex_(2 * j)
                    att.setEndOfEncoderSampleIndex_(2 * j + 1)
                    encoder = cmd_buf.computeCommandEncoderWithDescriptor_(pdesc)
                    if encoder is None:
                        raise MetalDispatchError("computeCommandEncoderWithDescriptor returned None")
                    if j > 0:
                        encoder.waitForFence_(fence)
                    for r in graph._resources:
                        encoder.useResource_usage_(r, usage)
                    self._apply_resident_resources(encoder)
                    encoder.executeCommandsInBuffer_withRange_(graph._icb, nsrange(batch_lo + j, 1))
                    encoder.updateFence_(fence)
                    encoder.endEncoding()
                # Correlated CPU/GPU timestamp pairs around execution
                # turn raw GPU ticks into nanoseconds (identity on
                # Apple silicon, but don't bake that assumption in).
                cpu_a, gpu_a = self._device.sampleTimestamps_gpuTimestamp_(None, None)
                cmd_buf.commit()
                cmd_buf.waitUntilCompleted()
                cpu_b, gpu_b = self._device.sampleTimestamps_gpuTimestamp_(None, None)
                scale = (cpu_b - cpu_a) / (gpu_b - gpu_a) if gpu_b != gpu_a else 1.0
                data = sbuf.resolveCounterRange_(nsrange(0, 2 * batch_n))
                if data is None:
                    raise MetalDispatchError("resolveCounterRange returned None")
                stamps = (ctypes.c_uint64 * (2 * batch_n)).from_buffer_copy(data.bytes().tobytes())
                for j in range(batch_n):
                    totals[batch_lo + j] += (stamps[2 * j + 1] - stamps[2 * j]) * scale

        return [(names[i], totals[i] / iters) for i in range(graph.count)]

    def _record_dispatch(
        self,
        pso,
        bindings: list,
        grid: tuple[int, int, int],
        threadgroup: tuple[int, int, int],
        binding_modes: list | None = None,
        reads_resident: bool = False,
        extra_resources: list | None = None,
    ) -> None:
        """Encode one dispatch into the active recording's next ICB slot.

        ``setBytes``-style bindings (``(bytes, length)`` tuples) are
        materialised as fresh shared-storage MTLBuffers so the ICB
        can reference them via ``setKernelBuffer:offset:atIndex:``.
        Apple's ICB compute commands have no setBytes equivalent.

        ``binding_modes`` -- when non-``None`` -- enables dependency
        chunking: each entry is ``None`` / ``"r"`` / ``"w"`` / ``"rw"``
        for the corresponding binding. setBytes args ignore the mode
        (every setBytes allocates a private MTLBuffer per command, so
        it can never alias another command's buffer). If this command
        conflicts on any shared buffer with the still-open chunk, the
        chunk is closed and a new one starts here.
        """
        st = self._record_state
        assert st is not None  # caller checked
        if id(pso) in self._direct_only:
            # Writes of a direct-only command, for ``end_record``'s refresh check.
            if binding_modes is None:
                st["all_writes"].update(id(b) for b in map(_binding_buffer, bindings) if b is not None)
            else:
                st["all_writes"].update(
                    id(b)
                    for b, mode in zip(map(_binding_buffer, bindings), binding_modes)
                    if b is not None and mode in ("w", "rw")
                )
            st["all_writes"].update(id(buf) for buf, mode in (extra_resources or ()) if mode in ("w", "rw"))
            self._record_direct(st, pso, bindings, grid, threadgroup, reads_resident, extra_resources)
            return
        if st["count"] >= st["max"]:
            self._grow_icb(st)
        # Compute this command's read/write sets over shared buffers.
        # Done BEFORE encoding the command so we know whether to close
        # the open chunk first. We use ``id(entry)`` as the buffer key
        # -- two ICB commands binding the same Python-level MTLBuffer
        # object identify aliasing. setBytes args produce a fresh
        # MTLBuffer per command (see below) so they never alias.
        cmd_reads: set = set()
        cmd_writes: set = set()
        if reads_resident:
            # Descriptor-mediated reads (BVH / mesh queries): the kernel can
            # touch any resident buffer without binding it. Fold the whole
            # resident set into this command's read set so the chunker
            # serialises it against refit kernels that WRITE those buffers
            # through normal bindings, and into the graph resources so
            # replay declares them via ``useResource``.
            for r in self._resident_resources:
                cmd_reads.add(id(r))
        if extra_resources:
            # Bindless (``__arg_ptrs``) buffers: precise per-buffer modes,
            # folded exactly like bound-argument modes so RAW/WAR/WAW
            # hazards against other commands get chunk barriers.
            for buf, mode in extra_resources:
                ptr = id(buf)
                if mode in ("r", "rw"):
                    cmd_reads.add(ptr)
                if mode in ("w", "rw"):
                    cmd_writes.add(ptr)
        if binding_modes is not None:
            st["has_modes"] = True
            # A short modes list would silently drop trailing buffers from
            # the conflict analysis — dependency chunks would then omit
            # barriers for exactly those buffers. Fail loudly instead.
            if len(binding_modes) != len(bindings):
                raise MetalDispatchError(
                    f"binding_modes length {len(binding_modes)} != bindings length "
                    f"{len(bindings)} — dependency chunking would silently miss "
                    "conflicts on the unpaired buffers."
                )
            for entry, mode in zip(bindings, binding_modes):
                buf = _binding_buffer(entry)
                if mode is None or buf is None:
                    continue
                ptr = id(buf)
                if mode in ("r", "rw"):
                    cmd_reads.add(ptr)
                if mode in ("w", "rw"):
                    cmd_writes.add(ptr)
            # Conflict check vs the still-open chunk.
            chunk_reads = st["chunk_reads"]
            chunk_writes = st["chunk_writes"]
            # RAW: this cmd reads something the chunk wrote.
            # WAR: this cmd writes something the chunk read.
            # WAW: this cmd writes something the chunk wrote.
            conflict = (
                bool(cmd_reads & chunk_writes) or bool(cmd_writes & chunk_reads) or bool(cmd_writes & chunk_writes)
            )
            if conflict and st["count"] > st["chunk_start"]:
                st["chunks"].append((st["chunk_start"], st["count"] - st["chunk_start"]))
                st["chunk_start"] = st["count"]
                st["chunk_reads"] = cmd_reads.copy()
                st["chunk_writes"] = cmd_writes.copy()
            else:
                chunk_reads |= cmd_reads
                chunk_writes |= cmd_writes
        # Every buffer this command may write, for ``end_record``'s refresh
        # check: all of its bindings when the caller gave no modes.
        if binding_modes is None:
            st["all_writes"].update(id(b) for b in map(_binding_buffer, bindings) if b is not None)
        st["all_writes"].update(cmd_writes)
        # Encode the command.
        Metal = self._Metal
        self._record_cmd_index(st)
        cmd = st["icb"].indirectComputeCommandAtIndex_(st["count"])
        cmd.setComputePipelineState_(pso)
        spec_bindings: list = []
        res_set = st["resources_set"]
        resources = st["resources"]
        owned = st["owned_buffers"]
        if reads_resident:
            for r in self._resident_resources:
                rid = id(r)
                if rid not in res_set:
                    res_set.add(rid)
                    resources.append(r)
        if extra_resources:
            for buf, _mode in extra_resources:
                bid = id(buf)
                if bid not in res_set:
                    res_set.add(bid)
                    resources.append(buf)
        for idx, entry in enumerate(bindings):
            if isinstance(entry, tuple) and len(entry) == 2:
                # setBytes equivalent: stash the data in a fresh
                # shared-storage buffer the ICB can reference. The
                # buffer must outlive the graph; ``owned`` holds the
                # ref. The data is captured by value here — caller
                # changes to ``entry`` after begin_record() do not
                # propagate into the graph.
                data, length = entry
                buf, addr = self.alloc(length)
                ctypes.memmove(addr, data, length)
                owned.append(buf)
                cmd.setKernelBuffer_offset_atIndex_(buf, 0, idx)
                spec_bindings.append((buf, 0, idx))
                # ``alloc`` returned a fresh buffer not yet known to
                # the caller; add it to the resource set unconditionally.
                bid = id(buf)
                if bid not in res_set:
                    res_set.add(bid)
                    resources.append(buf)
            else:
                if isinstance(entry, BufferSlice):
                    buf, off = entry.buffer, entry.offset
                else:
                    buf, off = entry, 0
                cmd.setKernelBuffer_offset_atIndex_(buf, off, idx)
                spec_bindings.append((buf, off, idx))
                bid = id(buf)
                if bid not in res_set:
                    res_set.add(bid)
                    resources.append(buf)
        gx, gy, gz = grid
        tx, ty, tz = threadgroup
        cmd.concurrentDispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSizeMake(gx, gy, gz),
            Metal.MTLSizeMake(tx, ty, tz),
        )
        st["names"].append(self._pso_name.get(id(pso), "<unknown>"))
        st["specs"].append((pso, spec_bindings, (gx, gy, gz), (tx, ty, tz)))
        st["count"] += 1

    def _gated_variant(self, pso, slot: int):
        """Direct-only PSO of ``pso``'s kernel with an extra
        ``device const uint* [[buffer(slot)]]`` gate argument: every thread
        returns at once when word 1 (a ``WpExecRange`` length) is zero."""
        nbytes, source, entry = self._direct_only[id(pso)]
        name = self._pso_name.get(id(pso), entry)
        if slot > 30:
            raise MetalDispatchError(
                f"Kernel {name!r} (about {nbytes} bytes of private memory, too much for a Metal indirect "
                f"command buffer) is captured inside wp.capture_if / wp.capture_while and binds {slot} "
                "buffers; the gated direct dispatch needs one more slot than Metal's 31."
            )
        m = re.search(r"\[\[kernel\]\]\s*void\s+" + re.escape(entry) + r"\s*\(", source)
        if m is None:
            raise MetalDispatchError(f"Cannot find the [[kernel]] signature of {entry!r} to gate it")
        depth, i = 1, m.end()
        while depth:
            c = source[i]
            depth += (c == "(") - (c == ")")
            i += 1
        close = i - 1
        brace = source.index("{", close)
        gated = (
            source[:close]
            + f",\n    device const uint* __wp_gate [[buffer({slot})]]"
            + source[close : brace + 1]
            + "\n    if (__wp_gate[1] == 0u) { return; }"
            + source[brace + 1 :]
        )
        gpso = self.compile(gated, entry, icb=False)
        self._direct_only[id(gpso)] = (nbytes, gated, entry)
        return gpso

    def _record_direct(self, st, pso, bindings, grid, threadgroup, reads_resident, extra_resources) -> None:
        """Record a direct-only kernel (see :meth:`compile`) into the
        recording's conditional tree instead of an ICB slot.

        Replay encodes it with ``dispatchThreads`` on the replay encoder, in
        order with the ICB command runs around it. Inside a gated region or
        loop it runs a variant of the kernel that reads its gate from an
        extra buffer and returns at once when a condition fails (see
        :meth:`_gated_variant`): an indirect dispatch
        (``dispatchThreadgroupsWithIndirectBuffer``) of such a kernel fails
        on the GPU with "Insufficient Memory", like an ICB.
        """
        name = self._pso_name.get(id(pso), "<unknown>")
        gx, gy, gz = (int(v) for v in grid)
        tx, ty, tz = (int(v) for v in threadgroup)
        gate = None
        if st["stack"]:
            slot = len(bindings)
            pso = self._gated_variant(pso, slot)
            if tx * ty * tz > int(pso.maxTotalThreadsPerThreadgroup()):
                raise MetalDispatchError(
                    f"Kernel {name!r}: the gated variant for wp.capture_if / wp.capture_while allows at most "
                    f"{int(pso.maxTotalThreadsPerThreadgroup())} threads per threadgroup, the launch uses "
                    f"{(tx, ty, tz)}."
                )
            # ``WpExecRange`` the gate op writes: ``full`` = (0, 1), length
            # zeroed when a condition fails; the kernel reads the length.
            full_buf, full_addr = self.alloc(8)
            gate_buf, gate_addr = self.alloc(8)
            ctypes.memset(gate_addr, 0, 8)
            packed = (ctypes.c_uint32 * 2).from_address(full_addr)
            packed[0], packed[1] = 0, 1
            st["owned_buffers"].extend((full_buf, gate_buf))
            gate = (gate_buf, full_buf)
            bindings = [*bindings, gate_buf]
        # Order against the ICB commands around it: close the open chunk
        # (replay puts a barrier between program ops).
        self._close_open_chunk(st)
        res_set = st["resources_set"]
        resources = st["resources"]
        owned = st["owned_buffers"]

        def add_resource(buf):
            if id(buf) not in res_set:
                res_set.add(id(buf))
                resources.append(buf)

        if reads_resident:
            for r in self._resident_resources:
                add_resource(r)
        for buf, _mode in extra_resources or ():
            add_resource(buf)
        spec_bindings: list = []
        for idx, entry in enumerate(bindings):
            if isinstance(entry, tuple) and len(entry) == 2:
                data, length = entry
                buf, addr = self.alloc(length)
                ctypes.memmove(addr, data, length)
                owned.append(buf)
                spec_bindings.append((buf, 0, idx))
            elif isinstance(entry, BufferSlice):
                spec_bindings.append((entry.buffer, entry.offset, idx))
            else:
                spec_bindings.append((entry, 0, idx))
            add_resource(spec_bindings[-1][0])
        Metal = self._Metal
        spec = (
            pso,
            spec_bindings,
            (gx, gy, gz),
            (tx, ty, tz),
            name,
            Metal.MTLSizeMake(gx, gy, gz),
            Metal.MTLSizeMake(tx, ty, tz),
        )
        self._current_block(st).append(["direct", spec, gate])
        st["conditional"] = True

    def _grow_icb(self, st) -> None:
        """Double the recording's ICB capacity, re-encoding the commands
        recorded so far (ICBs cannot be resized in place). Command indices
        are unchanged, so chunks and the conditional tree stay valid."""
        Metal = self._Metal
        new_max = st["max"] * 2
        icb = self._device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options_(self._icb_desc, new_max, 0)
        if icb is None:
            raise MetalDispatchError(f"newIndirectCommandBufferWithDescriptor returned None for max_commands={new_max}")
        for i, (pso, bindings, grid, tg) in enumerate(st["specs"]):
            cmd = icb.indirectComputeCommandAtIndex_(i)
            cmd.setComputePipelineState_(pso)
            for buf, off, idx in bindings:
                cmd.setKernelBuffer_offset_atIndex_(buf, off, idx)
            cmd.concurrentDispatchThreads_threadsPerThreadgroup_(Metal.MTLSizeMake(*grid), Metal.MTLSizeMake(*tg))
        st["icb"] = icb
        st["max"] = new_max
