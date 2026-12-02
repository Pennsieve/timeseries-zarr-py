"""Chunk and shard shape computation for Zarr pyramid arrays."""

from math import ceil, prod
from typing import NamedTuple

from timeseries_zarr.constants import (
    CHANNEL_APPEND_BYTES,
    CHANNELS_PER_CHUNK,
    ENVELOPE_PAIR_SIZE,
    FLOAT32_BYTES,
    INDEX_TARGET_BYTES,
    INNER_CHUNK_SAMPLES,
    SHARD_INDEX_ENTRY_BYTES,
    STATISTIC_ROW_BYTES,
    TARGET_SHARD_BYTES,
)
from timeseries_zarr.planning import raw_shape
from timeseries_zarr.types import ChunkShard, WriteOpts

_CHECKSUM_BYTES = 4
"""Bytes of the checksum that ends a shard index."""

_PENDING_SLOTS = 2
"""Time slots of rows that a channel holds in the time layout."""

_LEVEL_ROW_BYTES = 5 * FLOAT32_BYTES
"""Bytes of one level row across the members: minmax, mean, var, and count."""

_LONG_ARRAY_ROWS = 2**62
"""A length that fills every shard, so a sizing has its full shard width."""


def chunk_shape_for_level(
    level_shape: tuple[int, ...], inner_len: int = INNER_CHUNK_SAMPLES
) -> tuple[int, ...]:
    """Return the inner Zarr chunk shape for a pyramid level.

    The chunk spans up to inner_len bins along the time axis (axis 0), never
    more than the level's own length and never fewer than one bin, so a
    zero-length level still gets a shape Zarr accepts. The trailing length-2
    (min, max) axis of an envelope level is never chunked.

    Args:
        level_shape: Shape of the level array.
        inner_len: Target chunk length in bins along axis 0.
    """
    n, *rest = level_shape
    return (max(1, min(n, inner_len)), *rest)


def shard_shape_for_level(
    chunk_shape: tuple[int, ...],
    level_shape: tuple[int, ...],
    dtype_size: int,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
) -> tuple[int, ...]:
    """Return the outer Zarr shard shape for a pyramid level.

    The shard spans as many whole inner chunks along the time axis (axis 0) as
    fit in target_shard_bytes, at least one and at most the number of chunks
    the level holds. A zero-length level takes one chunk. The shard is an
    integer multiple of chunk_shape along axis 0, and the trailing length-2
    (min, max) axis stays size 2.

    Args:
        chunk_shape: Inner chunk shape of the level.
        level_shape: Shape of the level array.
        dtype_size: Bytes per element.
        target_shard_bytes: Target shard size in bytes.
    """
    chunk_bytes = prod(chunk_shape) * dtype_size
    chunks_per_shard = max(1, target_shard_bytes // chunk_bytes)
    chunks_in_level = ceil(level_shape[0] / chunk_shape[0])
    shard_chunks = max(1, min(chunks_per_shard, chunks_in_level))
    return (shard_chunks * chunk_shape[0], *chunk_shape[1:])


def chunk_and_shard(
    level_shape: tuple[int, ...],
    dtype_size: int,
    inner_len: int = INNER_CHUNK_SAMPLES,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
) -> ChunkShard:
    """Return the inner-chunk and outer-shard shapes for a level."""
    chunk_shape = chunk_shape_for_level(level_shape, inner_len)
    shard_shape = shard_shape_for_level(
        chunk_shape, level_shape, dtype_size, target_shard_bytes
    )

    return ChunkShard(chunk_shape=chunk_shape, shard_shape=shard_shape)


def raw_sizing(
    num_samples: int,
    inner_len: int = INNER_CHUNK_SAMPLES,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
) -> ChunkShard:
    """Return the chunk and shard shapes of a channel's raw array.

    raw has shape (num_samples,) and holds float32. A channel with no samples
    takes one-row chunks and shards.
    """
    return chunk_and_shard(
        raw_shape(num_samples), FLOAT32_BYTES, inner_len, target_shard_bytes
    )


def level_sizing(
    bins: int,
    inner_len: int = INNER_CHUNK_SAMPLES,
    target_shard_bytes: int = TARGET_SHARD_BYTES,
) -> ChunkShard:
    """Return the chunk and shard shapes of a level's minmax array.

    minmax has shape (bins, 2) and is the widest member of a level, so its row
    counts size every member: the others take them through member_sizing, and
    one shard of folded rows then fills one shard of each. The trailing pair
    axis is never chunked. A level with no bins takes one-row chunks and
    shards.
    """
    return chunk_and_shard(
        (bins, ENVELOPE_PAIR_SIZE),
        FLOAT32_BYTES,
        inner_len,
        target_shard_bytes,
    )


def member_sizing(sizing: ChunkShard) -> ChunkShard:
    """Return the sizing of a one-dimensional level member.

    Keeps the first axis of sizing and drops the rest, so mean, var, and
    count share the row counts of minmax. A one-dimensional sizing comes back
    equal.
    """
    return ChunkShard(
        chunk_shape=sizing.chunk_shape[:1], shard_shape=sizing.shard_shape[:1]
    )


def channel_sizing(sizing: ChunkShard) -> ChunkShard:
    """Return the sizing of the same array with a channel axis added.

    The channel axis comes after axis 0, and its chunk and shard length is 1,
    so every chunk and shard holds one channel. The row counts of axis 0 and
    the axes after the channel axis stay as sizing has them. Applied to the
    sizing of raw, of minmax, or of a member from member_sizing, it gives
    chunks of (rows, 1), (rows, 1, 2), or (rows, 1).
    """
    chunk, shard = sizing.chunk_shape, sizing.shard_shape
    return ChunkShard(
        chunk_shape=(chunk[0], 1, *chunk[1:]),
        shard_shape=(shard[0], 1, *shard[1:]),
    )


def channels_per_chunk_for(channels: int, requested: int | None = None) -> int:
    """Return the channels of one chunk in the time layout.

    Args:
        channels: The channels of the group.
        requested: The channels per chunk that the caller asks for. None gives
            the smaller of CHANNELS_PER_CHUNK and channels.

    Raises:
        ValueError: If channels or requested is below 1.
    """
    if channels < 1:
        raise ValueError(f"channels must be 1 or more, got {channels}")
    if requested is None:
        return min(CHANNELS_PER_CHUNK, channels)
    if requested < 1:
        raise ValueError(
            f"channels per chunk must be 1 or more, got {requested}"
        )
    return requested


def time_sizing(
    length: int,
    channels: int,
    itemsize: int,
    chunk_rows: int,
    channels_per_chunk: int,
    trailing_shape: tuple[int, ...] = (),
    target_shard_bytes: int = TARGET_SHARD_BYTES,
) -> ChunkShard:
    """Return the chunk and shard shapes of an array in the time layout.

    The array has shape (length, channels, *trailing_shape). A chunk holds
    chunk_rows rows and channels_per_chunk channels. A shard holds every
    channel, padded up to a whole number of chunks, and several time slots.
    A slot is one row of chunks across the channels. The slot count keeps the
    shard index within INDEX_TARGET_BYTES and the shard data within
    target_shard_bytes. A shard takes at least one slot and no more slots
    than the array holds.

    Args:
        length: The rows of the array.
        channels: The channels of the array.
        itemsize: Bytes per element.
        chunk_rows: The rows of one chunk.
        channels_per_chunk: The channels of one chunk.
        trailing_shape: The axes after the channel axis, never chunked.
        target_shard_bytes: Target shard data size in bytes.

    Raises:
        ValueError: If chunk_rows, channels or channels_per_chunk is below 1.
    """
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be 1 or more, got {chunk_rows}")
    group = channels_per_chunk_for(channels, channels_per_chunk)
    chunks_per_slot = ceil(channels / group)
    width = chunks_per_slot * group
    slot_bytes = chunk_rows * width * itemsize * prod(trailing_shape)
    by_index = (INDEX_TARGET_BYTES - _CHECKSUM_BYTES) // (
        SHARD_INDEX_ENTRY_BYTES * chunks_per_slot
    )
    by_data = target_shard_bytes // slot_bytes
    held = max(1, ceil(length / chunk_rows))
    slots = max(1, min(by_index, by_data, held))
    return ChunkShard(
        chunk_shape=(chunk_rows, group, *trailing_shape),
        shard_shape=(slots * chunk_rows, width, *trailing_shape),
    )


class LevelSizing(NamedTuple):
    """The sizing of the arrays of one level of a group.

    Attributes:
        minmax: The chunk and shard shapes of minmax, with a channel axis.
        member: The chunk and shard shapes of mean, var, and count, with a
            channel axis.
    """

    minmax: ChunkShard
    member: ChunkShard


def group_raw_sizing(
    opts: WriteOpts, length: int, channels: int, rate_hz: float
) -> ChunkShard:
    """Return the chunk and shard shapes of the raw array of a group.

    The array has shape (length, channels). The layout of opts gives one
    channel to each chunk, or the channels of a chunk in the time layout.

    Args:
        opts: The write settings.
        length: The rows of the array.
        channels: The channels of the group.
        rate_hz: The sample rate of the group.
    """
    rows = opts.raw_rows(rate_hz)
    if opts.layout == "time":
        return time_sizing(
            length,
            channels,
            FLOAT32_BYTES,
            rows,
            channels_per_chunk_for(channels, opts.channels_per_chunk),
            target_shard_bytes=opts.target_shard_bytes,
        )
    return channel_sizing(raw_sizing(length, rows, opts.target_shard_bytes))


def group_level_sizing(
    opts: WriteOpts, bins: int, channels: int
) -> LevelSizing:
    """Return the chunk and shard shapes of the members of a level of a group.

    minmax has shape (bins, channels, 2), and mean, var, and count have shape
    (bins, channels). In the channel layout the members share the row counts
    of minmax. In the time layout each member sizes its shard by its own
    bytes.

    Args:
        opts: The write settings.
        bins: The rows of each member.
        channels: The channels of the group.
    """
    rows = opts.inner_rows
    if opts.layout == "time":
        group = channels_per_chunk_for(channels, opts.channels_per_chunk)

        def sized(trailing_shape: tuple[int, ...]) -> ChunkShard:
            return time_sizing(
                bins,
                channels,
                FLOAT32_BYTES,
                rows,
                group,
                trailing_shape,
                opts.target_shard_bytes,
            )

        return LevelSizing(sized((ENVELOPE_PAIR_SIZE,)), sized(()))
    minmax = level_sizing(bins, rows, opts.target_shard_bytes)
    return LevelSizing(
        channel_sizing(minmax), channel_sizing(member_sizing(minmax))
    )


def _index_bytes(sizing: ChunkShard) -> int:
    """Return the bytes of the index of one open shard of an array."""
    chunks = sizing.shard_shape[0] // sizing.chunk_shape[0]
    return chunks * SHARD_INDEX_ENTRY_BYTES


def channel_writer_bytes(opts: WriteOpts, rate_hz: float | None = None) -> int:
    """Return the bytes of memory that the writer of one channel holds.

    In the channel layout the estimate covers the state that lives as long as
    the channel: the partial chunk of raw with its shard index, for each of
    the opts.level_cap continuous levels the pending statistics of one chunk
    with the shard index of minmax, and CHANNEL_APPEND_BYTES of encoded chunks
    that wait to be written.

    In the time layout the channels of a group share the shard index and the
    encoded chunks, and each channel holds the rows of up to two time slots
    of every array. The estimate covers those rows and the pending statistics
    of each level. It does not depend on the number of channels. A channel
    that runs ahead of the other channels of its chunk also holds up to one
    batch of rows until they catch up, which the estimate leaves out.

    The estimate does not depend on the length of the channel. The window and
    the output of the chunks in flight are not part of it.

    Args:
        opts: The write settings.
        rate_hz: The sample rate of the channel. The time layout needs it
            for the rows of a raw chunk unless opts.inner_len is set.

    Returns:
        The estimate in bytes.

    Raises:
        ValueError: If the layout is time, opts.inner_len is None, and rate_hz
            is None.
    """
    if opts.layout == "time":
        return _time_writer_bytes(opts, rate_hz)
    raw = raw_sizing(_LONG_ARRAY_ROWS, opts.inner_rows, opts.target_shard_bytes)
    level = level_sizing(
        _LONG_ARRAY_ROWS, opts.inner_rows, opts.target_shard_bytes
    )
    per_level = opts.inner_rows * STATISTIC_ROW_BYTES + _index_bytes(level)
    return (
        opts.inner_rows * FLOAT32_BYTES
        + _index_bytes(raw)
        + opts.level_cap * per_level
        + CHANNEL_APPEND_BYTES
    )


def _time_writer_bytes(opts: WriteOpts, rate_hz: float | None) -> int:
    """Return the bytes that the writer of one channel holds in the time layout.

    Raises:
        ValueError: If opts.inner_len and rate_hz are both None.
    """
    if rate_hz is None and opts.inner_len is None:
        raise ValueError(
            "rate_hz is required for the time layout when inner_len is None"
        )
    raw_rows = opts.raw_rows(0.0 if rate_hz is None else rate_hz)
    per_level = opts.inner_rows * (
        STATISTIC_ROW_BYTES + _PENDING_SLOTS * _LEVEL_ROW_BYTES
    )
    return (
        _PENDING_SLOTS * raw_rows * FLOAT32_BYTES + opts.level_cap * per_level
    )
