"""Plan the byte ranges that read the chunks of one shard.

The functions here take the index of a shard and name the ranges to fetch. They
touch no store and import no zarr.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from timeseries_zarr.constants import RANGE_MAX_BYTES, READ_BATCH_BYTES
from timeseries_zarr.shard_read import ShardIndex, present_mask

_UINT64_LIMIT = 2**64 - 1


@dataclass(frozen=True, slots=True, eq=False)
class ByteRange:
    """One ranged read of a shard object and the chunks it holds.

    The chunk arrays have one entry per chunk, in ascending offset order.

    Attributes:
        start: The first byte of the range in the shard object.
        stop: One past the last byte of the range.
        offsets: The offset of each chunk in the shard object.
        lengths: The stored bytes of each chunk.
        slots: The row slot of each chunk within the shard.
        columns: The chunk column of each chunk within the shard.
    """

    start: int
    stop: int
    offsets: npt.NDArray[np.uint64]
    lengths: npt.NDArray[np.uint64]
    slots: npt.NDArray[np.int64]
    columns: npt.NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class ShardPlan:
    """The ranges to fetch from one shard and the chunks that the shard lacks.

    Attributes:
        ranges: The ranges in ascending offset order.
        missing: The row slot and chunk column of each requested chunk that
            the index marks missing, in slot-major order.
    """

    ranges: tuple[ByteRange, ...]
    missing: tuple[tuple[int, int], ...]


def plan_shard(
    index: ShardIndex,
    columns_per_shard: int,
    slots: tuple[int, int],
    columns: tuple[int, int],
    max_bytes: int = RANGE_MAX_BYTES,
) -> ShardPlan:
    """Return the ranges that read a block of chunks from one shard.

    The index lists the chunks of the shard in slot-major order: the chunk at
    row slot s and chunk column k has entry s * columns_per_shard + k, whatever
    order the chunks lie in the shard object. The plan sorts the present
    chunks of the block by offset. It joins chunks that touch or overlap into
    one range, and it ends a range before the chunk that would take it above
    max_bytes. A chunk of more than max_bytes forms a range of its own.

    Args:
        index: The index of the shard.
        columns_per_shard: The chunk columns of a full shard.
        slots: The first row slot and one past the last.
        columns: The first chunk column and one past the last.
        max_bytes: The most bytes of a range of more than one chunk.

    Raises:
        ValueError: If the index does not hold a whole number of slot rows of
            columns_per_shard chunks, or if slots or columns do not lie within
            the shard.
    """
    if columns_per_shard < 1 or index.shape[0] % columns_per_shard:
        raise ValueError(
            f"an index of {index.shape[0]} entries does not divide into "
            f"rows of {columns_per_shard} chunk columns"
        )
    row_slots = index.shape[0] // columns_per_shard
    first_slot, stop_slot = slots
    first_column, stop_column = columns
    if not 0 <= first_slot <= stop_slot <= row_slots:
        raise ValueError(
            f"the row slots [{first_slot}, {stop_slot}) must lie within "
            f"[0, {row_slots}]"
        )
    if not 0 <= first_column <= stop_column <= columns_per_shard:
        raise ValueError(
            f"the chunk columns [{first_column}, {stop_column}) must lie "
            f"within [0, {columns_per_shard}]"
        )
    block = index.reshape(row_slots, columns_per_shard, 2)[
        first_slot:stop_slot, first_column:stop_column
    ].reshape(-1, 2)
    width = stop_column - first_column
    slot_ids = np.repeat(np.arange(first_slot, stop_slot), width)
    column_ids = np.tile(
        np.arange(first_column, stop_column), stop_slot - first_slot
    )
    present = present_mask(block)
    missing = tuple(
        zip(
            slot_ids[~present].tolist(),
            column_ids[~present].tolist(),
            strict=True,
        )
    )
    order = np.argsort(block[present, 0], kind="stable")
    return ShardPlan(
        _merge(
            block[present, 0][order],
            block[present, 1][order],
            slot_ids[present][order],
            column_ids[present][order],
            max_bytes,
        ),
        missing,
    )


def nearest_shards(
    wanted: Collection[int],
    total: int,
    limit: int,
    cached: Callable[[int], bool],
) -> list[int]:
    """Return the shards next to the wanted ones, nearest first.

    The search starts at the shard after the last wanted shard and the shard
    before the first, and moves outward on both sides. A shard that is
    wanted, or that cached reports, is skipped.

    Args:
        wanted: The numbers of the shards that the read needs, in the order
            of the shard grid.
        total: The number of shards of the array.
        limit: The most shards to return.
        cached: Whether the index of a shard number is already held.
    """
    if limit <= 0 or not wanted:
        return []
    low, high = min(wanted) - 1, max(wanted) + 1
    taken: list[int] = []
    while len(taken) < limit and (low >= 0 or high < total):
        for number in (high, low):
            if (
                len(taken) < limit
                and 0 <= number < total
                and number not in wanted
                and not cached(number)
            ):
                taken.append(number)
        high += 1
        low -= 1
    return taken


def batch_ranges(
    spans: Sequence[int], workers: int, max_bytes: int = READ_BATCH_BYTES
) -> list[list[int]]:
    """Group ranges into decode tasks and return the positions of each task.

    A task holds at most max_bytes of ranges, except that one range above
    max_bytes is a task alone. With several workers, a task also holds at most
    ceil(ranges / (2 * workers)) ranges, so every worker has about two tasks.

    Args:
        spans: The bytes of each range, in order.
        workers: The number of workers that run the tasks.
        max_bytes: The most bytes of one task.
    """
    if not spans:
        return []
    per_task = (
        len(spans) if workers <= 1 else max(1, -(-len(spans) // (2 * workers)))
    )
    tasks: list[list[int]] = [[]]
    size = 0
    for position, span in enumerate(spans):
        if tasks[-1] and (
            len(tasks[-1]) >= per_task or size + span > max_bytes
        ):
            tasks.append([])
            size = 0
        tasks[-1].append(position)
        size += span
    return tasks


def _merge(
    offsets: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
    slots: npt.NDArray[np.int64],
    columns: npt.NDArray[np.int64],
    max_bytes: int,
) -> tuple[ByteRange, ...]:
    """Join sorted chunks into ranges of at most max_bytes."""
    if offsets.size == 0:
        return ()
    # A chunk that overlaps an earlier one joins its range.
    reach = np.maximum.accumulate(offsets + lengths)
    breaks = np.flatnonzero(offsets[1:] > reach[:-1])
    bounds = [0, *(breaks + 1).tolist(), offsets.size]
    ranges: list[ByteRange] = []
    for group, stop in zip(bounds[:-1], bounds[1:], strict=True):
        begin = group
        while begin < stop:
            limit = min(int(offsets[begin]) + max_bytes, _UINT64_LIMIT)
            cut = begin + int(
                np.searchsorted(
                    reach[begin:stop], np.uint64(limit), side="right"
                )
            )
            cut = max(cut, begin + 1)
            ranges.append(
                ByteRange(
                    int(offsets[begin]),
                    int(reach[cut - 1]),
                    offsets[begin:cut],
                    lengths[begin:cut],
                    slots[begin:cut],
                    columns[begin:cut],
                )
            )
            begin = cut
    return tuple(ranges)
