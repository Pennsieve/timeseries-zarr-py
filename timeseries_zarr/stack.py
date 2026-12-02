"""Windows of several continuous channels stacked on one shared grid.

Every time argument is an integer count of microseconds from the reference
time. Channels stack when they share rate_hz and offset_us, and at a level
when that level has the same width in samples on every channel. Entry i of
every row then starts at the same time.
"""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, SupportsIndex, get_args

import numpy as np
import numpy.typing as npt

from timeseries_zarr.constants import (
    COUNT_KEY,
    MEAN_KEY,
    MICROSECONDS_PER_SECOND,
    MINMAX_KEY,
    RAW_KEY,
    VAR_KEY,
)
from timeseries_zarr.convert import (
    TIME_COLUMN,
    Columns,
    stack_to_dataframe,
    stack_to_xarray,
)
from timeseries_zarr.planning import level_period_us, sample_period_us
from timeseries_zarr.read_continuous import (
    ContinuousChannel,
    EntryPlan,
    check_raw_rows,
    member_arrays,
    plan_entries,
    read_planned,
)
from timeseries_zarr.windows import (
    grid_time_axis,
    integer_argument,
    window_bounds,
)
from timeseries_zarr.zarr_io import (
    RowsRequest,
    fetch_rows,
    read_columns,
)

if TYPE_CHECKING:
    import pandas as pd
    import xarray as xr

type BinMember = Literal["min", "max", "mean", "var", "count"]
"""Statistic of a level that a stack reads from each bin.

min and max are the two columns of minmax.
"""

_MEMBERS: Final[tuple[BinMember, ...]] = get_args(BinMember.__value__)
_MEMBER_ARRAYS: Final[dict[BinMember, tuple[str, int | None]]] = {
    "min": (MINMAX_KEY, 0),
    "max": (MINMAX_KEY, 1),
    "mean": (MEAN_KEY, None),
    "var": (VAR_KEY, None),
    "count": (COUNT_KEY, None),
}
"""Array of a level and its column, or None for a rank-1 array, per member."""


@dataclass(frozen=True, slots=True, eq=False)
class Stack:
    """Windows of several continuous channels on one shared grid.

    Entry j of a row is sample or bin first + j, which starts at the grid
    time of sample (first + j) * samples_per_bin in microseconds from the
    reference time. A row holds NaN past the end of its channel, or 0 when
    member is count.

    Attributes:
        indices: The channel indices, one for each row of values.
        names: The channel names, in the order of indices.
        units: The channel units, in the order of indices.
        level: The level of the entries. Level 0 holds raw samples.
        member: The statistic each entry holds. None at level 0.
        offset_us: The time of sample or bin 0, in microseconds from the
            reference time.
        first: The index of the first entry of each row.
        rate_hz: The sample rate that the channels share, in hertz.
        samples_per_bin: The raw samples that one entry spans. It is 1 at
            level 0.
        values: One row for each channel, in the order of indices.
    """

    indices: tuple[int, ...]
    names: tuple[str, ...]
    units: tuple[str, ...]
    level: int
    member: BinMember | None
    offset_us: int
    first: int
    rate_hz: float
    samples_per_bin: int
    values: npt.NDArray[Any]

    @property
    def period_us(self) -> float:
        """The duration of one entry in microseconds."""
        if self.samples_per_bin == 1:
            return sample_period_us(self.rate_hz)
        return level_period_us(self.rate_hz, self.samples_per_bin)

    @property
    def time_us(self) -> npt.NDArray[np.float64]:
        """Start time of each entry in microseconds from the reference time."""
        return grid_time_axis(
            self.first,
            len(self),
            self.offset_us,
            self.rate_hz,
            self.samples_per_bin,
        )

    @property
    def time_s(self) -> npt.NDArray[np.float64]:
        """Start time of each entry in seconds from the reference time."""
        return self.time_us / MICROSECONDS_PER_SECOND

    def __len__(self) -> int:
        """Return the number of entries in each row."""
        return int(self.values.shape[1])

    def columns(self) -> Columns:
        """Return time_us and one column per channel.

        The name of each channel column is its channel index as a decimal string.
        """
        columns: Columns = {TIME_COLUMN: self.time_us}
        for index, row in zip(self.indices, self.values, strict=True):
            columns[str(index)] = row
        return columns

    def to_dataframe(self) -> "pd.DataFrame":
        """Return the stack as a pandas DataFrame indexed by time_us."""
        return stack_to_dataframe(self)

    def to_xarray(self) -> "xr.DataArray":
        """Return the stack as an xarray DataArray.

        The dimensions are channel and time_us.
        """
        return stack_to_xarray(self)


def _check_member(number: int, member: BinMember | None) -> None:
    """Raise ValueError unless member suits level number.

    Level 0 takes None, and every other level takes a name in _MEMBERS.

    Args:
        number: The level.
        member: The statistic to read.
    """
    if number == 0:
        if member is not None:
            raise ValueError(
                "level 0 holds raw samples and takes member None, "
                f"got {member!r}"
            )
    elif member not in _MEMBERS:
        listed = ", ".join(repr(name) for name in _MEMBERS)
        raise ValueError(
            f"member must be one of {listed} at level {number}, got {member!r}"
        )


def _check_rate_and_offset(
    channels: Sequence[ContinuousChannel], number: int
) -> None:
    """Raise ValueError if a channel differs from the first in either field."""
    shared = (
        "rate_hz and offset_us"
        if number == 0
        else f"rate_hz, offset_us, and level {number}"
    )
    reference = channels[0]
    for channel in channels:
        for field, value, expected in (
            ("rate_hz", channel.rate_hz, reference.rate_hz),
            ("offset_us", channel.offset_us, reference.offset_us),
        ):
            if value != expected:
                raise ValueError(
                    f"channel {channel.index} has {field} {value!r} and "
                    f"channel {reference.index} has {expected!r}; stack needs "
                    f"channels that share {shared}"
                )


def check_shared_grid(
    channels: Sequence[ContinuousChannel],
    level: int,
    member: BinMember | None,
) -> None:
    """Check that channels share one grid at level and hold member there.

    Level 0 is the grid of raw samples and takes member None. Every other
    level takes a member that BinMember names.

    Args:
        channels: The channels to stack.
        level: The level to read.
        member: The statistic to read at level.

    Raises:
        ValueError: If channels is empty, if a channel differs from the first
            in rate_hz or offset_us, if a channel lacks the level, if the
            level differs from the first channel's in samples per bin, if
            member does not suit the level, or if a level lacks member.
        TypeError: If level is not an integer.
    """
    if not channels:
        raise ValueError("stack needs at least one channel, got none")
    number = integer_argument(level, "level")
    _check_member(number, member)
    _check_rate_and_offset(channels, number)
    # Only level 0 takes None, and every channel holds raw samples.
    if member is None:
        return
    first_width: int | None = None
    for channel in channels:
        chosen = channel.levels.get(number)
        if chosen is None:
            raise ValueError(
                f"channel {channel.index} has no level {number}; stack needs "
                "a level that every channel holds"
            )
        if first_width is None:
            first_width = chosen.samples_per_bin
        elif chosen.samples_per_bin != first_width:
            raise ValueError(
                f"level {number} of channel {channel.index} holds "
                f"{chosen.samples_per_bin} samples per bin and channel "
                f"{channels[0].index} holds {first_width}; stack needs "
                "channels whose level has the same width in samples"
            )
        name, _ = _MEMBER_ARRAYS[member]
        if name not in member_arrays(chosen):
            raise ValueError(
                f"level {number} of channel {channel.index} has no {member}; "
                "stack needs a member that every channel holds at level "
                f"{number}"
            )


def _check_distinct(channels: Sequence[ContinuousChannel]) -> None:
    """Raise ValueError if two channels share an index."""
    seen: set[int] = set()
    for channel in channels:
        if channel.index in seen:
            raise ValueError(
                f"stack needs distinct channels, got channel {channel.index} "
                "more than once"
            )
        seen.add(channel.index)


def _check_max_workers(max_workers: SupportsIndex) -> int:
    """Return max_workers as an int.

    Raises:
        TypeError: If max_workers is not an integer.
        ValueError: If max_workers is below 1.
    """
    count = integer_argument(max_workers, "max_workers")
    if count < 1:
        raise ValueError(f"max_workers must be at least 1, got {count}")
    return count


def _plan_reads(
    plans: Sequence[EntryPlan],
) -> tuple[list[RowsRequest], list[tuple[int, int | None]]]:
    """Return the store reads of plans and where each plan finds its rows.

    A plan on an array without a channel axis is one read. The plans on one
    array of a group with the same rows share one read for each run of
    consecutive channels.

    Returns:
        The requests, and for each plan the index of its request and the
        position of its channel within the request. The position is None for
        a request that holds one channel.
    """
    requests: list[RowsRequest] = []
    sources: list[tuple[int, int | None]] = [(0, None)] * len(plans)
    # Each key maps to the (channel, plan position) pairs of one block of rows.
    blocks: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for position, plan in enumerate(plans):
        column = plan.array.column
        if column is None:
            sources[position] = (len(requests), None)
            requests.append((plan.array, plan.first, plan.stop))
        else:
            key = (id(plan.array.array), plan.first, plan.stop)
            blocks.setdefault(key, []).append((column, position))
    for members in blocks.values():
        runs: list[list[tuple[int, int]]] = []
        for column, position in sorted(members):
            if runs and runs[-1][-1][0] + 1 == column:
                runs[-1].append((column, position))
            else:
                runs.append([(column, position)])
        for run in runs:
            head = plans[run[0][1]]
            first_column = run[0][0]
            for column, position in run:
                sources[position] = (len(requests), column - first_column)
            requests.append(
                (
                    head.array.array,
                    head.first,
                    head.stop,
                    first_column,
                    run[-1][0] + 1,
                )
            )
    return requests, sources


def stack_channels(
    channels: Sequence[ContinuousChannel],
    start_us: int | None,
    end_us: int | None,
    *,
    level: int = 0,
    member: BinMember = "mean",
    max_workers: SupportsIndex = 1,
) -> Stack:
    """Return the window of each channel as one row of a Stack.

    The rows span every entry that overlaps the window on any channel. A row
    holds NaN past the end of its channel, or 0 when member is count.
    The result does not depend on max_workers.

    Args:
        channels: The channels to stack, in row order.
        start_us: The start of the window in microseconds from the reference
            time. None leaves that side open.
        end_us: The end of the window, exclusive. None leaves that side open.
        level: The level to read. Level 0 reads the raw samples and ignores
            member.
        member: The statistic to read from the bins of a level of at least 1.
        max_workers: The number of threads that decode the reads. 1 decodes
            them in order on the calling thread. One call to the store
            fetches the bytes of every read first. Channels of one group
            share a read.

    Raises:
        ValueError: If two channels share an index, if check_shared_grid rejects
            the channels, if end_us is before start_us, or if max_workers is
            below 1.
        TypeError: If a bound, level, or max_workers is not an integer.
    """
    _check_distinct(channels)
    number = integer_argument(level, "level")
    chosen = None if number == 0 else member
    check_shared_grid(channels, number, chosen)
    count = _check_max_workers(max_workers)
    start, end = window_bounds(start_us, end_us)
    name, column = (RAW_KEY, None) if number == 0 else _MEMBER_ARRAYS[member]

    plans = [
        plan_entries(channel, start, end, number, name) for channel in channels
    ]
    requests, sources = _plan_reads(plans)
    fetches = fetch_rows(requests)

    # A request that holds one channel decodes through read_planned.
    owners = {
        index: position
        for position, (index, offset) in enumerate(sources)
        if offset is None
    }

    def decode(index: int) -> npt.NDArray[Any]:
        fetch = fetches[index]
        position = owners.get(index)
        if position is not None:
            return read_planned(channels[position], plans[position], fetch)[2]
        match requests[index]:
            case (array, start, stop, first, last):
                return read_columns(array, start, stop, first, last, fetch)
            case request:
                raise AssertionError(f"unplanned request {request!r}")

    workers = min(count, len(requests))
    positions = range(len(requests))
    if workers == 1:
        decoded = [decode(index) for index in positions]
    else:
        with ThreadPoolExecutor(workers) as executor:
            decoded = list(executor.map(decode, positions))
    results: list[tuple[int, int, npt.NDArray[Any]]] = []
    for channel, plan, (index, offset) in zip(
        channels, plans, sources, strict=True
    ):
        entries = decoded[index]
        if offset is not None:
            entries = entries[:, offset]
            if number == 0:
                check_raw_rows(channel, plan.first, entries)
        if column is not None:
            entries = entries[:, column]
        results.append((plan.first, plan.samples_per_bin, entries))
    rows = [row for _, _, row in results]
    # The channels share one grid and differ only in length. A channel that
    # ends before the window reads nothing, and every other read starts at
    # the shared first.
    first = max(entry_first for entry_first, _, _ in results)
    stop = max(entry_first + row.shape[0] for entry_first, _, row in results)
    dtype = np.result_type(*(row.dtype for row in rows))
    fill = 0 if chosen == COUNT_KEY else np.nan
    values = np.full((len(rows), stop - first), fill, dtype=dtype)
    for index, row in enumerate(rows):
        values[index, : row.shape[0]] = row
    return Stack(
        indices=tuple(channel.index for channel in channels),
        names=tuple(channel.name for channel in channels),
        units=tuple(channel.unit for channel in channels),
        level=number,
        member=chosen,
        offset_us=channels[0].offset_us,
        first=first,
        rate_hz=channels[0].rate_hz,
        samples_per_bin=results[0][1],
        values=values,
    )
