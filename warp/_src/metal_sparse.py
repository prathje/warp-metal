# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device-side sparse topology ops for the Metal backend.

``bsr_set_transpose`` builds the transposed topology with a native call
(``wp_bsr_transpose_host`` / ``_device``). On Metal the host variant reads
unified memory in place, but a host op cannot be replayed from a Metal graph
capture. This module builds the same compact topology with dispatches only:
key every active source block by ``(col, row)``, radix-sort the keys with the
block indices, then scatter columns, row offsets and the block map. The
result matches ``wp_bsr_transpose_host`` exactly: blocks ordered by
destination row, then destination column.
"""

from typing import Any

import warp


@warp.kernel(enable_backward=False, module="unique")
def _bsr_transpose_keys_metal(
    row_count: int,
    nnz: int,
    sentinel: Any,
    offsets: warp.array[int],
    row_counts: warp.array[int],
    has_row_counts: int,
    columns: warp.array[int],
    keys: warp.array[Any],
):
    # One thread per source row; blocks outside every active row range keep
    # the sentinel key and sort to the end.
    row = warp.tid()
    beg = offsets[row]
    end = offsets[row + 1]
    if has_row_counts != 0:
        end = warp.min(beg + row_counts[row], end)
    end = warp.min(end, nnz)
    for block in range(beg, end):
        keys[block] = type(sentinel)(columns[block]) * type(sentinel)(row_count) + type(sentinel)(row)


@warp.kernel(enable_backward=False, module="unique")
def _bsr_transpose_init_keys_metal(sentinel: Any, keys: warp.array[Any], indices: warp.array[int]):
    i = warp.tid()
    keys[i] = sentinel
    indices[i] = i


@warp.kernel(enable_backward=False, module="unique")
def _bsr_transpose_emit_metal(
    nnz: int,
    src_row_count: int,
    sentinel: Any,
    keys: warp.array[Any],
    sorted_blocks: warp.array[int],
    dest_columns: warp.array[int],
    block_index_map: warp.array[int],
    row_ends: warp.array[int],
):
    i = warp.tid()
    key = keys[i]
    if key == sentinel:
        return
    dest_row = int(key / type(sentinel)(src_row_count))
    dest_columns[i] = int(key - type(sentinel)(dest_row) * type(sentinel)(src_row_count))
    block_index_map[i] = sorted_blocks[i]
    row_last = i + 1 == nnz
    if not row_last:
        nxt = keys[i + 1]
        row_last = nxt == sentinel or int(nxt / type(sentinel)(src_row_count)) != dest_row
    if row_last:
        row_ends[dest_row] = i + 1


@warp.kernel(enable_backward=False, module="unique")
def _bsr_transpose_offsets_metal(row_ends: warp.array[int], offsets: warp.array[int]):
    # ``row_ends`` holds each non-empty destination row's end (else -1); an
    # empty row ends where the previous non-empty one does.
    r = warp.tid()
    if r == 0:
        offsets[0] = 0
    end = row_ends[r]
    k = r
    while end < 0 and k > 0:
        k -= 1
        end = row_ends[k]
    offsets[r + 1] = warp.max(end, 0)


def bsr_transpose_topology_metal(src, dest, nnz: int) -> "warp.array":
    """Write the compact transposed topology of ``src`` into ``dest``.

    ``nnz`` is the host-side upper bound of ``src``'s stored blocks; the
    active count is read on the device from ``src.offsets`` /
    ``src.row_counts``, so the build records into a Metal graph capture.
    ``dest`` must already have ``src.ncol`` rows and room for ``nnz`` blocks.

    Returns the block map consumed by ``_bsr_transpose_values``: entry ``k``
    is the source block stored at destination slot ``k``.
    """
    from warp._src import metal_utils as _mu  # noqa: PLC0415

    device = dest.device
    span = src.nrow * src.ncol
    key_type = warp.uint32 if span < 2**32 - 1 else warp.uint64
    sentinel = key_type(span)
    end_bit = max(int(span).bit_length(), 1)
    # The radix sort ping-pongs through the second half.
    keys = warp.empty(2 * nnz, dtype=key_type, device=device)
    indices = warp.empty(2 * nnz, dtype=int, device=device)
    warp.launch(
        _bsr_transpose_init_keys_metal, dim=nnz, device=device, inputs=[sentinel, keys, indices], record_tape=False
    )
    has_row_counts = src.row_counts is not None
    row_counts = src.row_counts if has_row_counts else warp.empty(1, dtype=int, device=device)
    warp.launch(
        _bsr_transpose_keys_metal,
        dim=src.nrow,
        device=device,
        inputs=[src.nrow, nnz, sentinel, src.offsets, row_counts, int(has_row_counts), src.columns, keys],
        record_tape=False,
    )
    _mu.radix_sort_pairs(keys, indices, nnz, 0, end_bit)
    block_index_map = warp.full(nnz, -1, dtype=int, device=device)
    row_ends = warp.full(dest.nrow, -1, dtype=int, device=device)
    warp.launch(
        _bsr_transpose_emit_metal,
        dim=nnz,
        device=device,
        inputs=[nnz, src.nrow, sentinel, keys, indices, dest.columns, block_index_map, row_ends],
        record_tape=False,
    )
    warp.launch(
        _bsr_transpose_offsets_metal, dim=dest.nrow, device=device, inputs=[row_ends, dest.offsets], record_tape=False
    )
    # Like the native transpose, the topology build stays off any wp.Tape.
    if device.is_capturing:
        graph = warp._src.context.runtime._metal_capture_graph
        graph._metal_retain.extend((keys, indices, row_ends, row_counts, block_index_map))
    return block_index_map


# ---------------------------------------------------------------------------
# bsr_compress
# ---------------------------------------------------------------------------
# Same result as ``wp_bsr_compress_inplace_host``: per row, blocks with a column
# outside ``[0, ncol)`` (and zero blocks when pruning) are dropped, the rest are
# ordered by column and equal columns summed in storage order. The native version
# works row by row in place; here the active blocks are keyed, radix-sorted
# (stable) and written back, which takes O(nnz) scratch but records into a
# Metal graph capture.


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_keys_metal(
    capacity: int,
    col_count: int,
    sentinel: Any,
    offsets: warp.array[int],
    row_counts: warp.array[int],
    has_row_counts: int,
    columns: warp.array[int],
    prune_values: warp.array3d[Any],
    prune: int,
    keys: warp.array[Any],
):
    row = warp.tid()
    beg = offsets[row]
    end = offsets[row + 1]
    if has_row_counts != 0:
        end = beg + row_counts[row]
    end = warp.min(end, capacity)
    for block in range(beg, end):
        col = columns[block]
        if col < 0 or col >= col_count:
            continue
        keep = prune == 0
        if prune != 0:
            for a in range(prune_values.shape[1]):
                for b in range(prune_values.shape[2]):
                    v = prune_values[block, a, b]
                    if v != type(v)(0):
                        keep = True
        if keep:
            keys[block] = type(sentinel)(row) * type(sentinel)(col_count) + type(sentinel)(col)


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_rows_metal(
    capacity: int,
    col_count: int,
    sentinel: Any,
    keys: warp.array[Any],
    block_ids: warp.array[int],
    row_first: warp.array[int],
    row_last: warp.array[int],
):
    # First and last (1-based) coalesced block of every non-empty row.
    i = warp.tid()
    key = keys[i]
    if key == sentinel:
        return
    row = int(key / type(sentinel)(col_count))
    if i == 0 or int(keys[i - 1] / type(sentinel)(col_count)) != row:
        row_first[row] = block_ids[i]
    last = i + 1 == capacity
    if not last:
        nxt = keys[i + 1]
        last = nxt == sentinel or int(nxt / type(sentinel)(col_count)) != row
    if last:
        row_last[row] = block_ids[i]


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_emit_metal(
    capacity: int,
    col_count: int,
    sentinel: Any,
    keys: warp.array[Any],
    block_ids: warp.array[int],
    row_first: warp.array[int],
    offsets: warp.array[int],
    compact: int,
    columns: warp.array[int],
):
    i = warp.tid()
    key = keys[i]
    if key == sentinel or (i > 0 and keys[i - 1] == key):
        return
    row = int(key / type(sentinel)(col_count))
    dest = block_ids[i] - 1
    if compact == 0:
        dest = offsets[row] + block_ids[i] - row_first[row]
    columns[dest] = int(key - type(sentinel)(row) * type(sentinel)(col_count))


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_values_metal(
    capacity: int,
    col_count: int,
    sentinel: Any,
    keys: warp.array[Any],
    sorted_blocks: warp.array[int],
    block_ids: warp.array[int],
    row_first: warp.array[int],
    offsets: warp.array[int],
    compact: int,
    old_values: warp.array3d[Any],
    values: warp.array3d[Any],
):
    i, a, b = warp.tid()
    key = keys[i]
    if key == sentinel or (i > 0 and keys[i - 1] == key):
        return
    row = int(key / type(sentinel)(col_count))
    dest = block_ids[i] - 1
    if compact == 0:
        dest = offsets[row] + block_ids[i] - row_first[row]
    total = old_values[sorted_blocks[i], a, b]
    k = i + 1
    while k < capacity:
        if keys[k] != key:
            break
        total += old_values[sorted_blocks[k], a, b]
        k += 1
    values[dest, a, b] = total


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_counts_metal(row_first: warp.array[int], row_last: warp.array[int], counts: warp.array[int]):
    row = warp.tid()
    counts[row] = warp.where(row_first[row] > 0, row_last[row] - row_first[row] + 1, 0)


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_tail_columns_metal(row_count: int, offsets: warp.array[int], columns: warp.array[int]):
    block = warp.tid()
    if block >= offsets[row_count]:
        columns[block] = -1


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_tail_values_metal(row_count: int, offsets: warp.array[int], values: warp.array3d[Any]):
    block, a, b = warp.tid()
    if block >= offsets[row_count]:
        values[block, a, b] = type(values[block, a, b])(0)


def bsr_compress_metal(src, prune_values, compact: bool, values) -> None:
    """Sort and coalesce the active blocks of every row of ``src``.

    ``prune_values`` (3-d, or ``None``) are the block values tested for
    pruning; ``values`` (3-d, or ``None``) are compressed along with the
    columns. ``compact`` packs the rows and rewrites ``src.offsets``;
    otherwise the rows stay where they are and ``src.row_counts`` is set.
    """
    from warp._src import metal_utils as _mu  # noqa: PLC0415

    device = src.device
    capacity = src.columns.size
    span = src.nrow * src.ncol
    key_type = warp.uint32 if span < 2**32 - 1 else warp.uint64
    sentinel = key_type(span)

    def launch(kernel, dim, inputs):
        warp.launch(kernel, dim=dim, device=device, inputs=inputs, record_tape=False)

    row_first = warp.zeros(src.nrow, dtype=int, device=device)
    row_last = warp.zeros(src.nrow, dtype=int, device=device)
    retain = [row_first, row_last]
    if capacity > 0 and span > 0:
        # The radix sort ping-pongs through the second half.
        keys = warp.empty(2 * capacity, dtype=key_type, device=device)
        blocks = warp.empty(2 * capacity, dtype=int, device=device)
        ids = warp.empty(capacity, dtype=int, device=device)
        row_counts = src.row_counts if src.row_counts is not None else warp.empty(1, dtype=int, device=device)
        tested = prune_values
        if tested is None:
            tested = warp.empty((1, 1, 1), dtype=int, device=device)
        launch(_bsr_transpose_init_keys_metal, capacity, [sentinel, keys, blocks])
        launch(
            _bsr_compress_keys_metal,
            src.nrow,
            [
                capacity,
                src.ncol,
                sentinel,
                src.offsets,
                row_counts,
                int(src.row_counts is not None),
                src.columns,
                tested,
                int(prune_values is not None),
                keys,
            ],
        )
        _mu.radix_sort_pairs(keys, blocks, capacity, 0, max(int(span).bit_length(), 1))
        launch(_bsr_compress_heads_metal, capacity, [sentinel, keys, ids])
        _mu.array_scan(ids, ids, True)
        launch(_bsr_compress_rows_metal, capacity, [capacity, src.ncol, sentinel, keys, ids, row_first, row_last])
        where = [ids, row_first, src.offsets, int(compact)]
        retain += [keys, blocks, ids, row_counts, tested]
        if values is not None:
            old_values = warp.clone(values)
            launch(
                _bsr_compress_values_metal,
                (capacity, *values.shape[1:]),
                [capacity, src.ncol, sentinel, keys, blocks, *where, old_values, values],
            )
            retain.append(old_values)
        # After the values: an unsupported scalar type raises above with ``src`` untouched.
        launch(_bsr_compress_emit_metal, capacity, [capacity, src.ncol, sentinel, keys, *where, src.columns])
    if compact:
        counts = warp.zeros(src.nrow + 1, dtype=int, device=device)
        launch(_bsr_compress_counts_metal, src.nrow, [row_first, row_last, counts])
        _mu.array_scan(counts, counts, True)
        # Exclusive scan: ``offsets[r]`` is the number of blocks before row ``r``.
        launch(_bsr_compress_offsets_metal, src.nrow + 1, [counts, src.offsets])
        retain.append(counts)
        if src.nnz > 0:
            launch(_bsr_compress_tail_columns_metal, src.nnz, [src.nrow, src.offsets, src.columns])
            if values is not None:
                launch(_bsr_compress_tail_values_metal, (src.nnz, *values.shape[1:]), [src.nrow, src.offsets, values])
    else:
        launch(_bsr_compress_counts_metal, src.nrow, [row_first, row_last, src.row_counts])
    if device.is_capturing:
        warp._src.context.runtime._metal_capture_graph._metal_retain.extend(retain)


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_heads_metal(sentinel: Any, keys: warp.array[Any], heads: warp.array[int]):
    i = warp.tid()
    head = 0
    if keys[i] != sentinel and (i == 0 or keys[i] != keys[i - 1]):
        head = 1
    heads[i] = head


@warp.kernel(enable_backward=False, module="unique")
def _bsr_compress_offsets_metal(counts: warp.array[int], offsets: warp.array[int]):
    row = warp.tid()
    offsets[row] = 0
    if row > 0:
        offsets[row] = counts[row - 1]
