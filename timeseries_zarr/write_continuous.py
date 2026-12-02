"""Write continuous channels in one pass.

A continuous group holds the raw samples of its channels as the columns of one
array, plus a ladder of level groups above them. A level group holds one array
per statistic over a shared bin axis, with the same columns. An empty input
creates the arrays and writes nothing.

ChannelWriter writes one channel in one pass. Each block of samples goes to
the raw array and through a LevelFolder, and every chunk that the folder
emits goes to its member array. Nothing is read back from the store. A channel
with several runs also gets the NaN samples between them, pushed through the
same path in pieces of at most one raw shard, and a runs array that lists the
runs.
write_continuous_channel writes one source, and write_continuous_channels
writes every channel of a multi-channel source in one sweep over its windows.
"""

from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from typing import NamedTuple, cast

import numpy as np
import numpy.typing as npt

from timeseries_zarr.attrs import (
    GroupChannelAttrs,
    check_time_us,
    continuous_group_attrs,
    level_group_attrs,
)
from timeseries_zarr.constants import (
    CHANNEL_APPEND_BYTES,
    CHANNEL_DIMENSION,
    COUNT_KEY,
    ENVELOPE_PAIR_SIZE,
    FLOAT32_BYTES,
    INT64_BYTES,
    MEAN_KEY,
    MINMAX_KEY,
    RAW_KEY,
    RUN_DIMENSION,
    RUNS_KEY,
    TIME_DIMENSION,
    VAR_KEY,
    WINDOW_BATCH_BYTES,
    WINDOW_BATCH_ROWS,
    level_factors,
)
from timeseries_zarr.fold import LevelChunk, LevelFolder
from timeseries_zarr.planning import (
    group_shape,
    plan_levels,
    sample_period_us,
)
from timeseries_zarr.protocols import (
    ContinuousChannelMetadata,
    ContinuousChannelSource,
    MultiChannelSource,
    Window,
    source_provenance,
    source_runs,
)
from timeseries_zarr.runs import Placement, check_source_runs, place_runs
from timeseries_zarr.shards import (
    AppendBudget,
    ArrayWriter,
    ChunkCodec,
    ColumnWriter,
    RowWriter,
    TimeSlotWriter,
)
from timeseries_zarr.sizing import (
    LevelSizing,
    channel_sizing,
    chunk_and_shard,
    group_level_sizing,
    group_raw_sizing,
    member_sizing,
)
from timeseries_zarr.streaming import iter_raw_blocks, scale_block
from timeseries_zarr.types import (
    ChunkShard,
    LevelMembers,
    LevelPlan,
    WriteOpts,
)
from timeseries_zarr.units import resolve_unit
from timeseries_zarr.zarr_io import (
    NodeMetadata,
    ZarrArray,
    ZarrGroup,
    array_metadata,
    create_nodes,
    group_metadata,
    shard_layout,
    time_shard_layout,
    write_region,
)

_MATRIX_RANK = 2
_RUN_COLUMNS = 3
_MIN_RUNS_FOR_TABLE = 2


def channel_placement(
    channel: ContinuousChannelMetadata, reference_us: int
) -> Placement:
    """Return the placement of the runs of channel on its sample grid.

    A channel without runs is one run that starts at start_us. A channel
    without samples has an empty table and a grid length of 0.

    Args:
        channel: The channel metadata.
        reference_us: The reference time in microseconds.

    Raises:
        ValueError: If the rate is not finite and positive, the runs of the
            channel do not start at start_us and total num_samples, or
            place_runs rejects them, or the offset of an empty channel lies
            outside (-2^53, 2^53) microseconds.
    """
    sample_period_us(channel.rate_hz())
    runs = source_runs(channel)
    if channel.num_samples() == 0 and not any(run.num_samples for run in runs):
        offset_us = channel.start_us() - reference_us
        check_time_us(offset_us, "offset_us")
        return Placement(
            offset_us, 0, np.zeros((0, _RUN_COLUMNS), dtype=np.int64)
        )
    check_source_runs(runs, channel.start_us(), channel.num_samples())
    return place_runs(runs, channel.rate_hz(), reference_us)


def _channel_group_metadata(
    channels: Sequence[ContinuousChannelMetadata],
    *,
    reference_us: int,
    units: Sequence[str],
) -> NodeMetadata:
    """Return the metadata of the group that create_channel_group stores."""
    return group_metadata(
        continuous_group_attrs(
            channels[0].rate_hz(),
            channels[0].start_us() - reference_us,
            [
                GroupChannelAttrs(
                    channel.name,
                    channel.id,
                    unit,
                    source_provenance(channel),
                )
                for channel, unit in zip(channels, units, strict=True)
            ],
        )
    )


def create_channel_group(
    parent: ZarrGroup,
    index: int,
    channels: Sequence[ContinuousChannelMetadata],
    *,
    reference_us: int,
    units: Sequence[str],
) -> ZarrGroup:
    """Create the continuous group named str(index) with its attributes.

    The group stores each unit as given, whatever unit its channel declares.
    Its rate_hz and offset_us come from the first channel. The offset_us is
    the distance in microseconds from reference_us to the first sample,
    negative for a group that begins before it. Each channel object carries
    the provenance of its channel when the channel has one.

    Args:
        parent: The group that receives the continuous group.
        index: The channel index of the first channel, which names the group.
        channels: The channel metadata of each column, in column order.
        reference_us: The reference time in microseconds.
        units: The unit string to store for each channel.

    Returns:
        The new group.

    Raises:
        ValueError: If channels is empty, the rate is not positive, or a
            provenance is not a JSON object of finite values.
    """
    name = str(index)
    metadata = _channel_group_metadata(
        channels, reference_us=reference_us, units=units
    )
    return cast("ZarrGroup", create_nodes(parent, {name: metadata})[name])


def _raw_metadata(
    num_samples: int,
    num_channels: int,
    sizing: ChunkShard,
    codec: ChunkCodec,
) -> NodeMetadata:
    """Return the metadata of the raw array, as create_raw stores it."""
    return array_metadata(
        group_shape(num_samples, num_channels),
        np.float32,
        sizing.chunk_shape,
        sizing.shard_shape,
        codec,
        {},
        dimension_names=(TIME_DIMENSION, CHANNEL_DIMENSION),
    )


def create_raw(
    group: ZarrGroup,
    num_samples: int,
    num_channels: int,
    sizing: ChunkShard,
    codec: ChunkCodec,
) -> ZarrArray:
    """Create the raw array under group, with every sample unwritten.

    The array is float32, named "raw", and shaped (num_samples,
    num_channels). Its fill value is NaN, its axes are named "time" and
    "channel", and it has no attributes. The group carries the sample rate. A
    num_samples of 0 gives a zero-length array.

    Args:
        group: The continuous group.
        num_samples: The rows of the array.
        num_channels: The columns of the array.
        sizing: The chunk and shard shapes, with a channel axis.
        codec: The compression of the chunks.

    Returns:
        The new array.
    """
    metadata = _raw_metadata(num_samples, num_channels, sizing, codec)
    return cast("ZarrArray", create_nodes(group, {RAW_KEY: metadata})[RAW_KEY])


def _level_metadata(
    plan: LevelPlan,
    num_channels: int,
    sizing: LevelSizing,
    codec: ChunkCodec,
    write_var: bool,
    prefix: str = "",
) -> dict[str, NodeMetadata]:
    """Return the metadata of a level group and its members, as create_level stores them.

    Each key is the path of the node below the parent group, with prefix
    before the level name.
    """
    base = f"{prefix}{plan.name}"
    bins_shape = group_shape(plan.bins, num_channels)
    time_and_channel = (TIME_DIMENSION, CHANNEL_DIMENSION)

    def member(
        key: str,
        dtype: type[np.generic],
        shape: tuple[int, ...],
        array_sizing: ChunkShard,
        dimension_names: tuple[str | None, ...],
    ) -> NodeMetadata:
        return array_metadata(
            shape,
            dtype,
            array_sizing.chunk_shape,
            array_sizing.shard_shape,
            codec,
            {},
            dimension_names=dimension_names,
        )

    nodes: dict[str, NodeMetadata] = {
        base: group_metadata(level_group_attrs(plan.period_us)),
        f"{base}/{MINMAX_KEY}": member(
            MINMAX_KEY,
            np.float32,
            group_shape(plan.bins, num_channels, ENVELOPE_PAIR_SIZE),
            sizing.minmax,
            (TIME_DIMENSION, CHANNEL_DIMENSION, None),
        ),
        f"{base}/{MEAN_KEY}": member(
            MEAN_KEY, np.float32, bins_shape, sizing.member, time_and_channel
        ),
        f"{base}/{COUNT_KEY}": member(
            COUNT_KEY, np.uint32, bins_shape, sizing.member, time_and_channel
        ),
    }
    if write_var:
        nodes[f"{base}/{VAR_KEY}"] = member(
            VAR_KEY, np.float32, bins_shape, sizing.member, time_and_channel
        )
    return nodes


def _level_members(
    handles: dict[str, ZarrGroup | ZarrArray],
    plan: LevelPlan,
    write_var: bool,
    prefix: str = "",
) -> LevelMembers[ZarrArray]:
    """Return the member handles of a level that _level_metadata described."""
    base = f"{prefix}{plan.name}"

    def member(key: str) -> ZarrArray:
        return cast("ZarrArray", handles[f"{base}/{key}"])

    return LevelMembers(
        minmax=member(MINMAX_KEY),
        mean=member(MEAN_KEY),
        var=member(VAR_KEY) if write_var else None,
        count=member(COUNT_KEY),
    )


def create_level(
    parent: ZarrGroup,
    plan: LevelPlan,
    num_channels: int,
    sizing: ChunkShard,
    codec: ChunkCodec,
    write_var: bool,
) -> LevelMembers[ZarrArray]:
    """Create the level group named by plan.level with its member arrays.

    The group carries period_us. It holds minmax shaped (bins, num_channels,
    2), and mean and count shaped (bins, num_channels), plus var when
    write_var is true. The float members are float32 and count is uint32.
    sizing is the sizing of minmax, with a channel axis, and the other
    members take its row counts. Every member names its bin axis "time" and
    its second axis "channel".

    Args:
        parent: The continuous group.
        plan: The size and period of the level.
        num_channels: The columns of every member.
        sizing: The chunk and shard shapes of minmax.
        codec: The compression of the chunks.
        write_var: Whether to create the var member.

    Returns:
        The handles of the new member arrays.

    Raises:
        ValueError: If plan.level is below 1.
    """
    if plan.level < 1:
        raise ValueError("levels are numbered from 1; raw is not a level")
    sizings = LevelSizing(sizing, channel_sizing(member_sizing(sizing)))
    handles = create_nodes(
        parent, _level_metadata(plan, num_channels, sizings, codec, write_var)
    )
    return _level_members(handles, plan, write_var)


class _LevelWriters:
    """The member writers of one level."""

    def __init__(self, writers: LevelMembers[RowWriter]) -> None:
        """Hold the writer of each member that writers names."""
        self._minmax = writers.minmax
        self._mean = writers.mean
        self._var = writers.var
        self._count = writers.count

    def push(self, chunk: LevelChunk) -> None:
        """Write the rows of chunk to each member."""
        self._minmax.push(chunk.minmax)
        self._mean.push(chunk.mean)
        if self._var is not None and chunk.var is not None:
            self._var.push(chunk.var)
        self._count.push(chunk.count)

    def finish(self) -> None:
        """Close the last shard of each member."""
        self._minmax.finish()
        self._mean.finish()
        if self._var is not None:
            self._var.finish()
        self._count.finish()


class ChannelWriter:
    """Writes the raw array and every level of one channel as samples arrive.

    Each push scales the block to the stored unit, appends it to raw, folds it
    into every level, and appends each chunk the folder emits to its member
    array. The writer holds the pending rows of each level and whatever its
    row writers hold. Its memory does not grow with the length of the channel.
    Every shard is written once, as it fills.

    A pause between runs is NaN samples on the grid. The writer pushes them
    before the first sample of the next run, in pieces of at most one raw
    shard of rows.
    """

    def __init__(
        self,
        index: int,
        channel: ContinuousChannelMetadata,
        raw: RowWriter,
        levels: Sequence[LevelMembers[RowWriter]],
        factor: float,
        inner_len: int,
        factors: Sequence[int],
        gap_rows: int,
        placement: Placement | None = None,
    ) -> None:
        """Start a channel.

        Args:
            index: The channel index.
            channel: The channel metadata.
            raw: Writes the rows of the raw column.
            levels: Writes the rows of each level's member columns, in level
                order.
            factor: The multiplier applied to every sample.
            inner_len: The rows of one chunk of a level.
            factors: One ratio for each level. The first is the samples per
                bin of level 1, and each later one is the ratio of a level
                to the level below.
            gap_rows: The most NaN rows of a pause that the writer pushes at
                once.
            placement: The runs of the channel on its grid. None means one run
                of num_samples samples.
        """
        self._index = index
        self._channel = channel
        self._factor = factor
        self._num_samples = channel.num_samples()
        self._received = 0
        self._gap_rows = gap_rows
        if placement is None:
            lengths = [self._num_samples]
            gaps = [0]
        else:
            lengths = [int(length) for length in placement.table[:, 1]]
            ends = placement.table[:, 0] + placement.table[:, 1]
            gaps = [0] + [
                int(first - end)
                for first, end in zip(
                    placement.table[1:, 0], ends[:-1], strict=True
                )
            ]
        self._run_starts = [0]
        for length in lengths:
            self._run_starts.append(self._run_starts[-1] + length)
        self._run_gaps = gaps
        self._raw = raw
        self._folder = (
            LevelFolder(
                len(levels),
                inner_len,
                bool(levels) and levels[0].var is not None,
                factors,
            )
            if levels
            else None
        )
        self._levels = [_LevelWriters(writers) for writers in levels]

    @property
    def label(self) -> str:
        """The channel index and id, as an error message names the channel."""
        return f"channel {self._index} ({self._channel.id!r})"

    def push(self, block: npt.ArrayLike) -> None:
        """Write the samples of block and fold them into every level.

        The samples are cast to float32 and multiplied by the factor.

        Args:
            block: The next samples of the channel.

        Raises:
            ValueError: If block is not rank 1 or if the channel has received
                more samples than it declares. Nothing from block is written
                first.
        """
        for _ in self._write(self._samples(block)):
            pass

    def steps(self, blocks: Sequence[npt.ArrayLike]) -> Iterator[None]:
        """Write consecutive blocks as one block, one step at a time.

        The generator yields after each piece of a pause, so the caller can
        hold the channels of a group to the same piece.

        Args:
            blocks: The next blocks of the channel, in order.

        Raises:
            ValueError: As push does for the joined blocks.
        """
        if len(blocks) == 1:
            yield from self._write(self._samples(blocks[0]))
        else:
            yield from self._write(
                np.concatenate([self._samples(block) for block in blocks])
            )

    def _samples(self, block: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """Return block as float32 samples.

        Raises:
            ValueError: If block is not rank 1.
        """
        samples = np.asarray(block, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError(
                f"{self.label} gives a block of rank {samples.ndim}; "
                "each block must be a rank-1 array"
            )
        return samples

    def _write(self, samples: npt.NDArray[np.float32]) -> Iterator[None]:
        """Write and fold samples that passed _samples, yielding per piece."""
        self._received += samples.shape[0]
        if self._received > self._num_samples:
            raise ValueError(
                f"{self.label} yields at least {self._received} samples "
                f"and declares {self._num_samples}; its blocks must total "
                f"{self._num_samples}"
            )
        if not samples.shape[0]:
            return
        scaled = np.ascontiguousarray(scale_block(samples, self._factor))
        position = 0
        while position < scaled.shape[0]:
            index = self._received - scaled.shape[0] + position
            run = bisect_right(self._run_starts, index) - 1
            if index == self._run_starts[run]:
                yield from self._push_gap(self._run_gaps[run])
            stop = min(
                scaled.shape[0], position + self._run_starts[run + 1] - index
            )
            self._push_rows(scaled[position:stop])
            position = stop

    def _push_rows(self, rows: npt.NDArray[np.float32]) -> None:
        """Append rows, which are already scaled, to raw and fold them."""
        self._raw.push(rows)
        if self._folder is not None:
            self._route(self._folder.push(rows))

    def _push_gap(self, count: int) -> Iterator[None]:
        """Append count NaN samples in pieces of at most one raw shard.

        The generator yields after each piece.
        """
        for start in range(0, count, self._gap_rows):
            piece = min(self._gap_rows, count - start)
            self._push_rows(np.full(piece, np.nan, dtype=np.float32))
            yield

    def finish(self) -> None:
        """Fold the tails and close the last shard of every array.

        Raises:
            ValueError: If the channel received fewer samples than it
                declares.
        """
        if self._received != self._num_samples:
            raise ValueError(
                f"{self.label} yields {self._received} samples and "
                f"declares {self._num_samples}; its blocks must total "
                f"{self._num_samples}"
            )
        self._raw.finish()
        if self._folder is not None:
            self._route(self._folder.finish())
        for writers in self._levels:
            writers.finish()

    def _route(self, chunks: Sequence[LevelChunk]) -> None:
        """Write each chunk to the members of its level."""
        for chunk in chunks:
            self._levels[chunk.level - 1].push(chunk)


def _add_group_nodes(
    nodes: dict[str, NodeMetadata],
    first_index: int,
    channels: Sequence[ContinuousChannelMetadata],
    units: Sequence[str],
    placement: Placement,
    reference_us: int,
    opts: WriteOpts,
) -> list[LevelPlan]:
    """Add the nodes of one continuous group to nodes and return its plans.

    The nodes are the group, its raw array, every level group with its
    members, and the runs array when the placement has two or more runs. Each
    is keyed by its path below the parent of the group. Raw and the levels
    cover the grid length of the placement, and every channel of the group
    shares it.
    """
    num_samples = placement.num_samples
    plans = plan_levels(
        num_samples,
        channels[0].rate_hz(),
        opts.level_cap,
        opts.min_bins,
        decimation_factor=opts.continuous_factors,
    )
    name = str(first_index)
    nodes[name] = _channel_group_metadata(
        channels, reference_us=reference_us, units=units
    )
    nodes[f"{name}/{RAW_KEY}"] = _raw_metadata(
        num_samples,
        len(channels),
        group_raw_sizing(
            opts, num_samples, len(channels), channels[0].rate_hz()
        ),
        opts.chunk_codec,
    )
    if placement.table.shape[0] >= _MIN_RUNS_FOR_TABLE:
        runs_sizing = _runs_sizing(placement, opts)
        nodes[f"{name}/{RUNS_KEY}"] = array_metadata(
            placement.table.shape,
            np.int64,
            runs_sizing.chunk_shape,
            runs_sizing.shard_shape,
            opts.chunk_codec,
            {},
            dimension_names=(RUN_DIMENSION, None),
        )
    for plan in plans:
        nodes.update(
            _level_metadata(
                plan,
                len(channels),
                group_level_sizing(opts, plan.bins, len(channels)),
                opts.chunk_codec,
                opts.write_var,
                prefix=f"{name}/",
            )
        )
    return plans


def _runs_sizing(placement: Placement, opts: WriteOpts) -> ChunkShard:
    """Return the chunk and shard shapes of the runs array of placement."""
    return chunk_and_shard(
        placement.table.shape,
        INT64_BYTES,
        opts.inner_rows,
        opts.target_shard_bytes,
    )


def _write_runs(
    handles: dict[str, ZarrGroup | ZarrArray],
    first_index: int,
    placement: Placement,
    opts: WriteOpts,
) -> None:
    """Write the runs table of a group, in blocks of one shard of rows.

    A group whose placement has fewer than two runs has no runs array, and
    nothing is written.
    """
    runs_key = f"{first_index}/{RUNS_KEY}"
    if runs_key not in handles:
        return
    runs = cast("ZarrArray", handles[runs_key])
    block_rows = _runs_sizing(placement, opts).shard_shape[0]
    for start in range(0, placement.table.shape[0], block_rows):
        write_region(runs, start, placement.table[start : start + block_rows])


class _GroupSlots(NamedTuple):
    """The slot writers that the channels of a group share in the time layout.

    Attributes:
        raw: The writer of the raw array.
        levels: The writers of the members of each level, in level order.
        gap_rows: The rows of one shard of raw.
    """

    raw: TimeSlotWriter
    levels: list[LevelMembers[TimeSlotWriter]]
    gap_rows: int

    def finish(self) -> None:
        """Pad and write the last slot of every array, then close its shard."""
        self.raw.finish()
        for members in self.levels:
            _map_members(members, TimeSlotWriter.finish)


def _map_members[T, U](
    members: LevelMembers[T], convert: Callable[[T], U]
) -> LevelMembers[U]:
    """Return members with convert applied to each member that is set."""
    return LevelMembers(
        minmax=convert(members.minmax),
        mean=convert(members.mean),
        var=None if members.var is None else convert(members.var),
        count=convert(members.count),
    )


def _open_slots(
    handles: dict[str, ZarrGroup | ZarrArray],
    first_index: int,
    plans: Sequence[LevelPlan],
    opts: WriteOpts,
) -> _GroupSlots | None:
    """Return the slot writers of a group, or None in the channel layout."""
    if opts.layout != "time":
        return None
    base = f"{first_index}/"
    raw = time_shard_layout(cast("ZarrArray", handles[f"{base}{RAW_KEY}"]))
    levels = [
        _map_members(
            _level_members(handles, plan, opts.write_var, base),
            lambda array: TimeSlotWriter(time_shard_layout(array)),
        )
        for plan in plans
    ]
    return _GroupSlots(
        TimeSlotWriter(raw), levels, raw.chunk_rows * raw.slots_per_shard
    )


def _channel_writer(
    handles: dict[str, ZarrGroup | ZarrArray],
    first_index: int,
    index: int,
    channel: ContinuousChannelMetadata,
    plans: Sequence[LevelPlan],
    placement: Placement,
    factor: float,
    opts: WriteOpts,
    executor: Executor | None,
    slots: _GroupSlots | None = None,
) -> ChannelWriter:
    """Return the writer of a channel whose group nodes handles holds.

    The channel writes column index - first_index of every array of the group
    named str(first_index). In the channel layout it writes the shards of its
    column. In the time layout it pushes its rows to slots, which the channels
    of the group share.
    """
    base = f"{first_index}/"
    column = index - first_index
    level_arrays = [
        _level_members(handles, plan, opts.write_var, base) for plan in plans
    ]
    raw: RowWriter
    levels: list[LevelMembers[RowWriter]]
    if slots is None:
        budget = AppendBudget(CHANNEL_APPEND_BYTES)
        raw_layout = shard_layout(
            cast("ZarrArray", handles[f"{base}{RAW_KEY}"]), column
        )
        gap_rows = raw_layout.chunk_rows * raw_layout.chunks_per_shard
        raw = ArrayWriter(raw_layout, executor, budget)
        levels = [
            _map_members(
                members,
                lambda array: ArrayWriter(
                    shard_layout(array, column), executor, budget
                ),
            )
            for members in level_arrays
        ]
    else:
        gap_rows = slots.gap_rows
        raw = ColumnWriter(slots.raw, column)
        levels = [
            _map_members(members, lambda writer: ColumnWriter(writer, column))
            for members in slots.levels
        ]
    return ChannelWriter(
        index,
        channel,
        raw,
        levels,
        factor,
        opts.inner_rows,
        level_factors(opts.continuous_factors, len(levels)),
        gap_rows,
        placement,
    )


def _pool(workers: int) -> ThreadPoolExecutor | nullcontext[None]:
    """Return a context that yields a pool of workers threads, or None for one."""
    if workers == 1:
        return nullcontext(None)
    return ThreadPoolExecutor(workers, thread_name_prefix="timeseries-zarr")


def _check_block_count(index: int, count: int, channels: int) -> None:
    """Raise ValueError unless a window holds one block for each channel."""
    if count != channels:
        raise ValueError(
            f"window {index} holds {count} blocks and the source has "
            f"{channels} channels; a window must hold one block for each "
            "channel"
        )


def _window_blocks(window: Window, index: int, channels: int) -> Window:
    """Return the blocks of a window, one for each channel.

    A rank-2 array of (rows, channels) becomes a C-contiguous array of
    (channels, rows) in one copy, so each block is a contiguous run of rows.
    Any other window is the sequence of its blocks.

    Raises:
        ValueError: If the window does not hold one block for each channel.
    """
    if isinstance(window, np.ndarray) and window.ndim == _MATRIX_RANK:
        _check_block_count(index, window.shape[1], channels)
        return np.ascontiguousarray(window.T)
    _check_block_count(index, len(window), channels)
    return window


def _block_length(block: npt.ArrayLike) -> int:
    """Return the samples of a block, or 0 for a scalar that push rejects."""
    shape = block.shape if isinstance(block, np.ndarray) else np.shape(block)
    return int(shape[0]) if shape else 0


def _window_bytes(blocks: Window) -> int:
    """Return the bytes the blocks of a window hold, float32 for an array-like."""
    if isinstance(blocks, np.ndarray):
        return int(blocks.nbytes)
    return sum(
        int(block.nbytes)
        if isinstance(block, np.ndarray)
        else _block_length(block) * FLOAT32_BYTES
        for block in blocks
    )


def _advance(steps: Iterator[None]) -> bool:
    """Run the next step and return whether there was one."""
    for _ in steps:
        return True
    return False


class _Batch:
    """The jobs that write one batch of windows, one step at a time.

    Every step of every channel finishes before the next step starts. A pause
    is one step for each piece, so the channels of a group never run more
    than one piece apart.
    """

    def __init__(
        self,
        pool: ThreadPoolExecutor,
        writers: Sequence[ChannelWriter],
        batch: Sequence[Window],
    ) -> None:
        """Submit the first step of one job per channel."""
        self._pool = pool
        self._live = [
            (writer, writer.steps([blocks[channel] for blocks in batch]))
            for channel, writer in enumerate(writers)
        ]
        self._futures = self._submit()

    def _submit(self) -> list[Future[bool]]:
        """Submit the next step of every channel that has one."""
        return [self._pool.submit(_advance, steps) for _, steps in self._live]

    def wait(self, *, raise_errors: bool = True) -> None:
        """Run every step to the end.

        Args:
            raise_errors: Whether to raise the error of the first channel in
                channel order that failed. A channel that failed takes no
                more steps.

        Raises:
            Exception: The error of a job if raise_errors is set. It gains
                a note with the label of the channel.
        """
        while self._live:
            wait(self._futures)
            live = []
            for (writer, steps), future in zip(
                self._live, self._futures, strict=True
            ):
                error = future.exception()
                if error is not None:
                    if raise_errors:
                        error.add_note(f"while writing {writer.label}")
                        raise error
                elif future.result():
                    live.append((writer, steps))
            self._live = live
            self._futures = self._submit()


def _wait_for(jobs: Sequence[tuple[ChannelWriter, Future[None]]]) -> None:
    """Wait for every job, then raise the error of the first that failed.

    The error gains a note with the label of the job's channel.
    """
    wait([future for _, future in jobs])
    for writer, future in jobs:
        error = future.exception()
        if error is not None:
            error.add_note(f"while writing {writer.label}")
            raise error


class _Group(NamedTuple):
    """The channels of one continuous group and the grid they share.

    Attributes:
        first: The channel index of the first channel, which names the group.
        channels: The metadata of each channel, in column order.
        units: The stored unit of each channel.
        factors: The multiplier of each channel's samples.
        placement: The runs of every channel on the shared grid.
    """

    first: int
    channels: list[ContinuousChannelMetadata]
    units: list[str]
    factors: list[float]
    placement: Placement


def _shares_grid(
    group: _Group, channel: ContinuousChannelMetadata, placement: Placement
) -> bool:
    """Return whether channel can be another column of group.

    The channel must have the rate, the first sample time, the grid length, and
    the runs table of the channels of the group.
    """
    head = group.channels[0]
    return (
        channel.rate_hz() == head.rate_hz()
        and channel.start_us() == head.start_us()
        and placement.num_samples == group.placement.num_samples
        and np.array_equal(placement.table, group.placement.table)
    )


def _split_groups(
    channels: Sequence[ContinuousChannelMetadata],
    first_index: int,
    reference_us: int,
    opts: WriteOpts,
) -> list[_Group]:
    """Split channels into runs of consecutive channels that share a grid.

    The channel at position k has channel index first_index + k.

    Raises:
        ValueError: If a unit does not resolve under opts.voltage_policy or
            the runs of a channel do not place.
    """
    groups: list[_Group] = []
    for index, channel in enumerate(channels, start=first_index):
        resolved = resolve_unit(channel.unit, opts.voltage_policy)
        placement = channel_placement(channel, reference_us)
        if groups and _shares_grid(groups[-1], channel, placement):
            group = groups[-1]
            group.channels.append(channel)
            group.units.append(resolved.unit)
            group.factors.append(resolved.factor)
        else:
            groups.append(
                _Group(
                    index,
                    [channel],
                    [resolved.unit],
                    [resolved.factor],
                    placement,
                )
            )
    return groups


def write_continuous_channel(
    parent: ZarrGroup,
    index: int,
    source: ContinuousChannelSource,
    *,
    reference_us: int,
    opts: WriteOpts,
) -> None:
    """Write one continuous channel as a group named str(index) of one column.

    A voltage unit resolves under opts.voltage_policy before the group is
    created, and the raw samples are scaled to match. The source is read in
    blocks of one raw shard, and the chunks of each block encode in groups on
    opts.max_workers threads. A channel too short for level 1 gets raw and
    nothing else.

    Args:
        parent: The group that receives the channel group.
        index: The channel index that names the group.
        source: The source of the channel.
        reference_us: The reference time in microseconds.
        opts: The write settings.

    Raises:
        ValueError: If the source's rate is not positive, if its provenance
            is not a JSON object of finite values, if a read returns fewer
            samples than the source declares, or, under voltage_policy
            require_uv, if a voltage unit is not "uV".
    """
    resolved = resolve_unit(source.unit, opts.voltage_policy)
    placement = channel_placement(source, reference_us)
    nodes: dict[str, NodeMetadata] = {}
    plans = _add_group_nodes(
        nodes, index, [source], [resolved.unit], placement, reference_us, opts
    )
    handles = create_nodes(parent, nodes)
    _write_runs(handles, index, placement, opts)
    block_samples = group_raw_sizing(
        opts, placement.num_samples, 1, source.rate_hz()
    ).shard_shape[0]
    slots = _open_slots(handles, index, plans, opts)
    workers = opts.worker_count
    with _pool(workers) as pool:
        writer = _channel_writer(
            handles,
            index,
            index,
            source,
            plans,
            placement,
            resolved.factor,
            opts,
            pool,
            slots,
        )
        for block in iter_raw_blocks(source, block_samples):
            writer.push(block)
        writer.finish()
        if slots is not None:
            slots.finish()


def write_continuous_channels(
    parent: ZarrGroup,
    first_index: int,
    source: MultiChannelSource,
    *,
    reference_us: int,
    opts: WriteOpts,
) -> None:
    """Write the channels of source as groups named from str(first_index).

    A run of consecutive channels with the same rate, first sample time,
    grid length, and runs table is one continuous group. It is named by the
    index of its first channel, and each channel is a column of its arrays.
    A channel that differs from the one before it starts a new group. The
    groups, the raw arrays, and the level groups and members of every group
    are created in one call, with the attributes and shapes that
    write_continuous_channel gives a group of one. One pass over the windows
    of source writes the raw array and every level of every channel. In the
    channel layout each channel writes the shards of its own column. In the
    time layout the channels of a group push their rows to one slot writer
    for each array, which writes the shards. Consecutive
    windows are gathered into a batch of WINDOW_BATCH_ROWS rows of a channel
    or WINDOW_BATCH_BYTES, whichever comes first. Each batch dispatches one
    job per channel to opts.max_workers threads, and the next batch is read
    while the jobs run. A source must not overwrite the arrays of a window it
    has yielded. In the channel layout, when there are fewer channels than
    threads, each job also encodes its chunks in groups on the idle threads.
    In the time layout a chunk encodes in the thread that completes it. A
    pause is written one piece at a time, and every channel finishes a piece
    before any channel starts the next. Memory holds one partial chunk per
    array and channel, the pending rows of each level, and two batches. A
    source without channels writes nothing, and iter_windows is not called.

    Args:
        parent: The group that receives the channel groups.
        first_index: The channel index of the first channel.
        source: The multi-channel source.
        reference_us: The reference time in microseconds.
        opts: The write settings.

    Raises:
        ValueError: If a rate is not positive, if provenance is not a JSON
            object of finite values, if a voltage unit is not "uV" under
            voltage_policy require_uv, if a window does not hold one block
            per channel (for a rank-2 window, one column per channel), if a
            block is not rank 1, or if a channel's blocks do not total its
            num_samples. A unit or provenance error comes
            before any node is created. A window or block error leaves the
            created nodes and the shards written so far in place. Any error
            from a channel's job gains a note with the channel label, and
            the first channel in channel order wins when several fail in one
            window.
    """
    channels = list(source.channels())
    if not channels:
        return
    nodes: dict[str, NodeMetadata] = {}
    groups = _split_groups(channels, first_index, reference_us, opts)
    plans_by_group = {
        group.first: _add_group_nodes(
            nodes,
            group.first,
            group.channels,
            group.units,
            group.placement,
            reference_us,
            opts,
        )
        for group in groups
    }
    handles = create_nodes(parent, nodes)
    for group in groups:
        _write_runs(handles, group.first, group.placement, opts)
    slots_by_group = {
        group.first: _open_slots(
            handles, group.first, plans_by_group[group.first], opts
        )
        for group in groups
    }
    workers = opts.worker_count
    pool = ThreadPoolExecutor(workers, thread_name_prefix="timeseries-zarr")
    try:
        # A job that waits on the pool for chunk groups needs an idle worker.
        encoder = pool if len(channels) < workers else None
        writers = [
            _channel_writer(
                handles,
                group.first,
                group.first + column,
                channel,
                plans_by_group[group.first],
                group.placement,
                group.factors[column],
                opts,
                encoder,
                slots_by_group[group.first],
            )
            for group in groups
            for column, channel in enumerate(group.channels)
        ]
        running: _Batch | None = None
        batch: list[Window] = []
        rows = 0
        size = 0
        try:
            for index, window in enumerate(source.iter_windows()):
                # The copy of a rank-2 window runs while the last jobs encode.
                blocks = _window_blocks(window, index, len(writers))
                batch.append(blocks)
                rows += max(_block_length(block) for block in blocks)
                size += _window_bytes(blocks)
                if rows >= WINDOW_BATCH_ROWS or size >= WINDOW_BATCH_BYTES:
                    if running is not None:
                        running.wait()
                    running = _Batch(pool, writers, batch)
                    batch, rows, size = [], 0, 0
        except BaseException:
            # Dispatched jobs finish, so the shards written do not depend on
            # how many of them had started when the error arrived.
            if running is not None:
                running.wait(raise_errors=False)
            raise
        if running is not None:
            running.wait()
        if batch:
            _Batch(pool, writers, batch).wait()
        _wait_for([(writer, pool.submit(writer.finish)) for writer in writers])
        for slots in slots_by_group.values():
            if slots is not None:
                slots.finish()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
