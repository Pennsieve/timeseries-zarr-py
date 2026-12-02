"""Records and window reads for the continuous channels of a bundle.

Every time argument is an integer count of microseconds from the reference
time. A window is half-open, and a read widens it outward to whole samples
or whole bins.
"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, SupportsIndex, overload

import numpy as np
import numpy.typing as npt

from timeseries_zarr.attrs import (
    parse_continuous_attrs,
    parse_continuous_group_attrs,
    parse_level_attrs,
)
from timeseries_zarr.constants import (
    COUNT_KEY,
    ENVELOPE_PAIR_SIZE,
    LEVEL_PERIOD_TOLERANCE,
    MEAN_KEY,
    MICROSECONDS_PER_SECOND,
    MIN_DECIMATION_FACTOR,
    MINMAX_KEY,
    RAW_KEY,
    RUNS_COLUMNS,
    RUNS_KEY,
    SAMPLES_PER_BIN_LIMIT,
    TSZ_KEY,
    VAR_KEY,
)
from timeseries_zarr.convert import (
    TIME_COLUMN,
    VALUES_COLUMN,
    Columns,
    bins_to_dataframe,
    bins_to_xarray,
    samples_to_series,
    samples_to_xarray,
)
from timeseries_zarr.planning import (
    level_bins,
    level_period_us,
    sample_period_us,
)
from timeseries_zarr.runs import check_outside_runs, check_runs_table
from timeseries_zarr.windows import (
    array_error,
    bin_period,
    check_level_arrays,
    check_level_numbers,
    check_not_string,
    duration_us,
    grid_time_axis,
    index_range,
    integer_argument,
    merge_spans,
    nearest_integer,
    run_index_range,
    run_time_axis,
    select_level,
    window_bounds,
)
from timeseries_zarr.zarr_io import (
    ChannelArray,
    RowsFetch,
    ZarrArray,
    ZarrGroup,
    read_rows,
)

if TYPE_CHECKING:
    import pandas as pd
    import xarray as xr

_RAW_EXPECTATION = "a rank-1 floating-point array"
_GROUP_RAW_EXPECTATION = "a floating-point array of shape (samples, channels)"
_RUNS_EXPECTATION = "an int64 array of shape (runs, 3) with at least 1 run"
_LEVEL_MEMBERS: Final = (MINMAX_KEY, MEAN_KEY, VAR_KEY, COUNT_KEY)


@dataclass(frozen=True, slots=True, eq=False)
class Samples:
    """Raw samples of a continuous channel in a window.

    Sample first + i is values[i]. Its time is the grid time of that sample
    in microseconds from the reference time, or the time that runs gives when
    the channel has runs. A NaN value is a gap.

    Attributes:
        offset_us: The time of sample 0 of the channel in microseconds.
        first: The index of the first sample in the window.
        rate_hz: The sample rate of the channel in hertz.
        values: The sample values.
        runs: The runs table of the channel, or None when the channel has
            none. It is an int64 array of shape (runs, 3) that holds the
            first sample, the number of samples, and the time of the first
            sample of each run.
    """

    offset_us: int
    first: int
    rate_hz: float
    values: npt.NDArray[np.floating[Any]]
    runs: npt.NDArray[np.int64] | None = None

    @property
    def period_us(self) -> float:
        """The spacing of the samples in microseconds."""
        return sample_period_us(self.rate_hz)

    @property
    def time_us(self) -> npt.NDArray[np.float64]:
        """Time of each sample in microseconds from the reference time.

        A sample inside a run is at its exact time. A sample between two runs
        is NaN and is at its grid time.
        """
        if self.runs is None:
            return grid_time_axis(
                self.first, len(self), self.offset_us, self.rate_hz
            )
        return run_time_axis(
            self.first, len(self), self.offset_us, self.rate_hz, self.runs
        )

    @property
    def time_s(self) -> npt.NDArray[np.float64]:
        """Time of each sample in seconds from the reference time."""
        return self.time_us / MICROSECONDS_PER_SECOND

    def __len__(self) -> int:
        """Return the number of samples."""
        return int(self.values.shape[0])

    def columns(self) -> Columns:
        """Return time_us and values keyed by those names."""
        return {TIME_COLUMN: self.time_us, VALUES_COLUMN: self.values}

    def to_series(self, *, name: str | None = None) -> "pd.Series":
        """Return the samples as a pandas Series indexed by time_us.

        Args:
            name: The name of the series.
        """
        return samples_to_series(self, name=name)

    def to_xarray(
        self, *, name: str | None = None, unit: str | None = None
    ) -> "xr.DataArray":
        """Return the samples as an xarray DataArray along time_us.

        Args:
            name: The name of the array.
            unit: The unit to record on the array.
        """
        return samples_to_xarray(self, name=name, unit=unit)


@dataclass(frozen=True, slots=True, eq=False)
class Bins:
    """Statistics of the bins of one level in a window.

    Entry i describes bin first + i, which starts at the grid time of sample
    (first + i) * samples_per_bin in microseconds from the reference time.
    Every statistic covers the finite samples of the bin. A bin with no
    finite sample has count 0 and NaN statistics.

    Attributes:
        level: The level number.
        offset_us: The time of sample 0 of the channel in microseconds.
        first: The index of the first bin in the window.
        rate_hz: The sample rate of the channel in hertz.
        samples_per_bin: The raw samples that each bin folds.
        min: The minimum of each bin, the first column of minmax.
        max: The maximum of each bin, the second column of minmax.
        mean: The mean of each bin. None when the level does not hold it or
            the read left it out.
        var: The variance of each bin. None when the level does not hold it
            or the read left it out.
        count: The count of finite samples in each bin. None when the level
            does not hold it or the read left it out.
    """

    level: int
    offset_us: int
    first: int
    rate_hz: float
    samples_per_bin: int
    min: npt.NDArray[np.floating[Any]]
    max: npt.NDArray[np.floating[Any]]
    mean: npt.NDArray[np.floating[Any]] | None
    var: npt.NDArray[np.floating[Any]] | None
    count: npt.NDArray[np.integer[Any]] | None

    @property
    def period_us(self) -> float:
        """The bin width in microseconds."""
        return level_period_us(self.rate_hz, self.samples_per_bin)

    @property
    def time_us(self) -> npt.NDArray[np.float64]:
        """Start time of each bin in microseconds from the reference time."""
        return grid_time_axis(
            self.first,
            len(self),
            self.offset_us,
            self.rate_hz,
            self.samples_per_bin,
        )

    @property
    def time_s(self) -> npt.NDArray[np.float64]:
        """Start time of each bin in seconds from the reference time."""
        return self.time_us / MICROSECONDS_PER_SECOND

    def __len__(self) -> int:
        """Return the number of bins."""
        return int(self.min.shape[0])

    def columns(self) -> Columns:
        """Return time_us, min, and max, then each other statistic held.

        mean, var, and count follow in that order when the bins hold them.
        """
        columns: Columns = {
            TIME_COLUMN: self.time_us,
            "min": self.min,
            "max": self.max,
        }
        optional = {
            MEAN_KEY: self.mean,
            VAR_KEY: self.var,
            COUNT_KEY: self.count,
        }
        for name, values in optional.items():
            if values is not None:
                columns[name] = values
        return columns

    def to_dataframe(self) -> "pd.DataFrame":
        """Return the bins as a pandas DataFrame indexed by time_us."""
        return bins_to_dataframe(self)

    def to_xarray(self) -> "xr.Dataset":
        """Return the bins as an xarray Dataset along time_us."""
        return bins_to_xarray(self)


@dataclass(frozen=True, slots=True, eq=False)
class Level:
    """One level of a continuous channel.

    Attributes:
        number: The level number, counted from 1.
        period_us: The bin width in microseconds that the level group states.
        samples_per_bin: The raw samples that each bin folds. The last bin
            may fold fewer.
        minmax: The bins of the channel, of shape (bins, 2).
        mean: A rank-1 array of the channel, or None when the level does not
            hold it.
        var: A rank-1 array of the channel, or None when the level does not
            hold it.
        count: A rank-1 array of the channel, or None when the level does not
            hold it.
    """

    number: int
    period_us: float
    samples_per_bin: int
    minmax: ChannelArray
    mean: ChannelArray | None
    var: ChannelArray | None
    count: ChannelArray | None

    @property
    def bins(self) -> int:
        """Number of bins in the level."""
        return self.minmax.shape[0]


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class ContinuousChannel:
    """A continuous channel of a bundle.

    Attributes:
        index: The channel index.
        group: The name of the channel group that holds the channel. It
            equals index for a channel that has a group of its own.
        column: The position of the channel along the channel axis of the
            arrays of its group. It is 0 for a group of one channel that
            has no channel axis.
        name: The channel name.
        id: The channel id. None when the group omits it.
        unit: The unit of the samples.
        rate_hz: The sample rate in hertz.
        offset_us: The time of sample 0 in microseconds from the reference
            time.
        provenance: The provenance object. None when the group omits it.
        raw: The samples of the channel.
        levels: Maps each level number to its Level, in level order.
        runs_array: The zarr array of runs of the group, or None when the
            channel has none. The runs property reads it.
    """

    index: int
    group: int
    column: int
    name: str
    id: str | None
    unit: str
    rate_hz: float
    offset_us: int
    provenance: Mapping[str, object] | None
    raw: ChannelArray
    levels: Mapping[int, Level]
    runs_array: ZarrArray | None = None
    _runs_cache: list[npt.NDArray[np.int64]] = field(
        default_factory=list, repr=False, compare=False
    )

    @property
    def kind(self) -> Literal["continuous"]:
        """Channel kind, which is continuous."""
        return "continuous"

    @property
    def num_samples(self) -> int:
        """Number of raw samples."""
        return self.raw.shape[0]

    @property
    def period_us(self) -> float:
        """Spacing of the raw samples in microseconds."""
        return sample_period_us(self.rate_hz)

    @property
    def runs(self) -> npt.NDArray[np.int64] | None:
        """The runs table, or None when the channel has no runs array.

        The table is a read-only int64 array of shape (runs, 3). Row r holds
        the index of the first sample of run r, its number of samples, and
        the time of its first sample in microseconds from the reference time.
        The first access reads the array and checks its rows.

        Raises:
            ValueError: If a row breaks a rule of the spec. The message names
                the channel and the row.
        """
        if self.runs_array is None:
            return None
        if not self._runs_cache:
            table = np.asarray(self.runs_array[:], dtype=np.int64)
            check_runs_table(
                f"channel {self.index}",
                table,
                self.offset_us,
                self.rate_hz,
                self.num_samples,
            )
            table.setflags(write=False)
            self._runs_cache.append(table)
        return self._runs_cache[0]

    @property
    def start_us(self) -> int:
        """Time of sample 0 in microseconds from the reference time."""
        return self.offset_us

    @property
    def end_us(self) -> int:
        """End of the last sample in microseconds from the reference time.

        The end rounds up to a whole microsecond. A window from start_us to
        end_us holds every sample. A channel with no samples has end_us equal
        to start_us. A channel with runs ends at the exact end of its last
        run.
        """
        table = self.runs
        if table is None:
            return self.offset_us + duration_us(self.num_samples, self.rate_hz)
        last = table[-1]
        return math.ceil(
            int(last[2]) + int(last[1]) * bin_period(self.rate_hz, 1)
        )

    def __repr__(self) -> str:
        """Return the index, name, sample rate, sample count, and level count."""
        return (
            f"ContinuousChannel(index={self.index}, name={self.name!r}, "
            f"rate_hz={self.rate_hz!r}, num_samples={self.num_samples}, "
            f"levels={len(self.levels)})"
        )

    @overload
    def read(
        self,
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        level: None = None,
        members: Iterable[str] | None = None,
    ) -> Samples: ...

    @overload
    def read(
        self,
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        level: SupportsIndex | None = None,
        members: Iterable[str] | None = None,
    ) -> Samples | Bins: ...

    def read(
        self,
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        level: SupportsIndex | None = None,
        members: Iterable[str] | None = None,
    ) -> Samples | Bins:
        """Return the raw samples or the bins of a level in a window.

        The result holds every sample or bin that overlaps the window.

        Args:
            start_us: The inclusive start of the window in microseconds from
                the reference time. None leaves the start open.
            end_us: The exclusive end of the window. None leaves the end
                open.
            level: The level to read. 0 and None read the raw samples.
            members: The members of the level to read from minmax, mean,
                var, and count. None reads every member the level holds. The
                read always holds min and max.

        Returns:
            Samples for level 0 or None, otherwise Bins.

        Raises:
            TypeError: If a bound or level is not an integer, or if members
                is a string.
            ValueError: If end_us is before start_us, the channel has no such
                level, or members comes with a raw read or names a member
                the level lacks.
        """
        number = self._level_number(level)
        start, end = window_bounds(start_us, end_us)
        selected = self._selected_members(number, members)
        first, stop = self._index_range(start, end, number, exact=True)
        if number == 0:
            return Samples(
                offset_us=self.offset_us,
                first=first,
                rate_hz=self.rate_hz,
                values=self._read_raw(first, stop),
                runs=self.runs,
            )
        chosen = self.levels[number]
        minmax = read_rows(chosen.minmax, first, stop)
        return Bins(
            level=number,
            offset_us=self.offset_us,
            first=first,
            rate_hz=self.rate_hz,
            samples_per_bin=chosen.samples_per_bin,
            min=minmax[:, 0],
            max=minmax[:, 1],
            mean=_read_member(chosen.mean, MEAN_KEY, selected, first, stop),
            var=_read_member(chosen.var, VAR_KEY, selected, first, stop),
            count=_read_member(chosen.count, COUNT_KEY, selected, first, stop),
        )

    def level_for(
        self,
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        bins: SupportsIndex,
    ) -> int:
        """Return the coarsest level at which a window holds bins bins.

        Each count is the length of the read at that level.

        Args:
            start_us: The inclusive start of the window in microseconds from
                the reference time. None leaves the start open.
            end_us: The exclusive end of the window. None leaves the end
                open.
            bins: The number of entries wanted, at least 1.

        Returns:
            The level number, or 0 for the raw samples when no level holds
            enough.

        Raises:
            TypeError: If a bound or bins is not an integer.
            ValueError: If end_us is before start_us or bins is below 1.
        """
        wanted = integer_argument(bins, "bins")
        start, end = window_bounds(start_us, end_us)
        counts: dict[int, int] = {}
        for number in self.levels:
            first, stop = self._index_range(start, end, number)
            counts[number] = stop - first
        return select_level(counts, wanted)

    def spans(
        self,
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        level: SupportsIndex | None = None,
        gap_us: SupportsIndex = 0,
    ) -> list[tuple[int, int]]:
        """Return the half-open time spans in a window that hold data.

        A bin holds data when its count is above 0, or on a level without
        count when a minmax value is finite. A sample holds data when it is
        finite. Each span runs from the floor of its first bin start to the
        ceiling of its last bin end, in microseconds. It stays within the
        window and within the start_us and end_us of the channel.

        Args:
            start_us: The inclusive start of the window in microseconds from
                the reference time. None leaves the start open.
            end_us: The exclusive end of the window. None leaves the end
                open.
            level: The level to read. None reads the coarsest level, or the
                raw samples when the channel has no levels. 0 reads the raw
                samples.
            gap_us: A span that starts at most this many microseconds after
                the previous span ends joins it.

        Returns:
            The (start, end) pairs in time order.

        Raises:
            TypeError: If a bound, level, or gap_us is not an integer.
            ValueError: If end_us is before start_us, gap_us is below 0, or
                the channel has no such level.
        """
        gap = _gap_us(gap_us)
        if level is None:
            number = max(self.levels, default=0)
        else:
            number = self._level_number(level)
        period, length = self._grid(number)
        start, end = window_bounds(start_us, end_us)
        table = self.runs if number == 0 else None
        first, stop = self._index_range(start, end, number, exact=True)
        low_us = self.start_us if start is None else max(start, self.start_us)
        high_us = self.end_us if end is None else min(end, self.end_us)
        return merge_spans(
            self._populated(number, first, stop),
            first,
            self.offset_us,
            period,
            low_us,
            high_us,
            gap,
            table,
        )

    def _level_number(self, level: SupportsIndex | None) -> int:
        """Return the number of the level to read, 0 for the raw samples.

        Raises:
            TypeError: If level is not an integer or None.
            ValueError: If the channel has no such level.
        """
        if level is None:
            return 0
        number = integer_argument(level, "level", "an integer or None")
        if number != 0 and number not in self.levels:
            raise ValueError(self._level_choices())
        return number

    def _selected_members(
        self, number: int, members: Iterable[str] | None
    ) -> set[str]:
        """Return the members of level number that a read returns.

        The result always holds minmax, and it is empty for a raw read.
        Raises TypeError if members is a string. Raises ValueError if
        members comes with a raw read or names a member the level lacks.
        """
        if number == 0:
            if members is not None:
                raise ValueError(
                    "level 0 holds raw samples and takes members None, "
                    f"got {members!r}"
                )
            return set()
        held = tuple(member_arrays(self.levels[number]))
        if members is None:
            return set(held)
        check_not_string(members, "members", "member names")
        selected = {MINMAX_KEY}
        for name in members:
            if name not in held:
                raise ValueError(
                    f"channel {self.index} level {number} has members {held!r}; "
                    f"members must name only these, got {name!r}"
                )
            selected.add(name)
        return selected

    def _level_choices(self) -> str:
        """Return the error message for a level the channel does not hold."""
        where = f"channel {self.index}"
        raw = "0 or None for raw samples"
        count = len(self.levels)
        if count == 0:
            return f"{where} has no levels; level must be {raw}"
        if count == 1:
            return f"{where} has level 1; level must be 1, or {raw}"
        return (
            f"{where} has levels 1 through {count}; level must be one of "
            f"them, or {raw}"
        )

    def _grid(self, number: int) -> tuple[Fraction, int]:
        """Return the exact entry width and the length of a level's grid.

        Level 0 is the grid of raw samples.
        """
        if number == 0:
            return bin_period(self.rate_hz, 1), self.num_samples
        chosen = self.levels[number]
        return bin_period(self.rate_hz, chosen.samples_per_bin), chosen.bins

    def _index_range(
        self,
        start_us: int | None,
        end_us: int | None,
        number: int,
        *,
        exact: bool = False,
    ) -> tuple[int, int]:
        """Return the index range of a window on a level's grid.

        With exact true, a raw read of a channel with runs maps the window
        through the exact times of the runs. Every other range is on the
        grid, which is the one grid that all channels of a stack share.
        """
        period, length = self._grid(number)
        table = self.runs if exact and number == 0 else None
        if table is None:
            return index_range(start_us, end_us, self.offset_us, period, length)
        return run_index_range(
            start_us, end_us, table, self.offset_us, period, length
        )

    def _read_raw(
        self, first: int, stop: int, fetch: RowsFetch | None = None
    ) -> npt.NDArray[Any]:
        """Return raw samples first through stop - 1.

        Args:
            first: The first sample.
            stop: The sample after the last one to read.
            fetch: The bytes that fetch_rows returned for these samples, or
                None to fetch them here.

        Raises:
            ValueError: If the channel has runs and a sample outside every
                run is not NaN.
        """
        values = read_rows(self.raw, first, stop, fetch)
        check_raw_rows(self, first, values)
        return values

    def _populated(
        self, number: int, first: int, stop: int
    ) -> npt.NDArray[np.bool_]:
        """Return which entries from first to stop hold data on a level."""
        if number == 0:
            return np.isfinite(self._read_raw(first, stop))
        chosen = self.levels[number]
        if chosen.count is not None:
            return read_rows(chosen.count, first, stop) > 0
        envelope = read_rows(chosen.minmax, first, stop)
        return np.isfinite(envelope).any(axis=1)


def check_raw_rows(
    channel: ContinuousChannel, first: int, values: npt.NDArray[Any]
) -> None:
    """Check the raw samples first onward of a channel against its runs.

    Raises:
        ValueError: If the channel has runs and a sample outside every run is
            not NaN.
    """
    table = channel.runs
    if table is not None:
        check_outside_runs(f"channel {channel.index}", values, first, table)


def _read_member(
    array: ChannelArray | None,
    name: str,
    selected: set[str],
    first: int,
    stop: int,
) -> npt.NDArray[Any] | None:
    """Return rows first through stop - 1 of member name.

    The result is None when the level lacks the member or selected does not
    hold name.
    """
    if array is None or name not in selected:
        return None
    return read_rows(array, first, stop)


def member_arrays(level: Level) -> dict[str, ChannelArray]:
    """Return the members a level holds, keyed by name in spec order."""
    present = dict(
        zip(
            _LEVEL_MEMBERS,
            (level.minmax, level.mean, level.var, level.count),
            strict=True,
        )
    )
    return {name: array for name, array in present.items() if array is not None}


@dataclass(frozen=True, slots=True)
class EntryPlan:
    """The array and rows that read_entries reads.

    Attributes:
        first: The index of the first entry.
        stop: The index after the last entry.
        samples_per_bin: The raw samples that one entry spans.
        array: The array that holds the entries.
    """

    first: int
    stop: int
    samples_per_bin: int
    array: ChannelArray


def plan_entries(
    channel: ContinuousChannel,
    start_us: int | None,
    end_us: int | None,
    number: int,
    name: str,
) -> EntryPlan:
    """Return what read_entries reads, without reading it.

    Raises:
        ValueError: If the channel lacks the level or the level lacks name.
    """
    if number != 0 and number not in channel.levels:
        raise ValueError(channel._level_choices())
    first, stop = channel._index_range(start_us, end_us, number)
    if number == 0:
        return EntryPlan(first, stop, 1, channel.raw)
    held = member_arrays(channel.levels[number])
    array = held.get(name)
    if array is None:
        raise ValueError(
            f"channel {channel.index} level {number} has members "
            f"{tuple(held)!r}; name must be one of these, got {name!r}"
        )
    width = channel.levels[number].samples_per_bin
    return EntryPlan(first, stop, width, array)


def read_planned(
    channel: ContinuousChannel,
    plan: EntryPlan,
    fetch: RowsFetch | None = None,
) -> tuple[int, int, npt.NDArray[Any]]:
    """Return first, samples_per_bin, and the rows of a plan from plan_entries.

    Args:
        channel: The channel that plan_entries planned.
        plan: The result of plan_entries.
        fetch: The bytes that fetch_rows returned for the rows of plan, or
            None to fetch them here.

    Raises:
        ValueError: If the channel has runs and a raw sample outside every
            run is not NaN.
    """
    if plan.array is channel.raw:
        rows = channel._read_raw(plan.first, plan.stop, fetch)
    else:
        rows = read_rows(plan.array, plan.first, plan.stop, fetch)
    return plan.first, plan.samples_per_bin, rows


def read_entries(
    channel: ContinuousChannel,
    start_us: int | None,
    end_us: int | None,
    number: int,
    name: str,
) -> tuple[int, int, npt.NDArray[Any]]:
    """Return first, samples_per_bin, and the rows of one array in a window.

    number 0 reads the raw samples and ignores name. Otherwise name is the
    member of level number, and minmax returns rows of shape (n, 2). Raises
    ValueError if the channel lacks the level or the level lacks name.
    """
    plan = plan_entries(channel, start_us, end_us, number, name)
    return read_planned(channel, plan)


def _gap_us(gap_us: SupportsIndex) -> int:
    """Return gap_us as an int.

    Raises:
        TypeError: If gap_us is not an integer.
        ValueError: If gap_us is below 0.
    """
    gap = integer_argument(gap_us, "gap_us", "an integer count of microseconds")
    if gap < 0:
        raise ValueError(f"gap_us must be at least 0, got {gap}")
    return gap


def _parse_raw(
    where: str, arrays: Mapping[str, ZarrArray], channels: int | None = None
) -> ZarrArray:
    """Return the raw array of a channel or of a group of channels.

    Args:
        where: The location, which begins an error message.
        arrays: The arrays below the channel group.
        channels: The number of channels of a continuous group, or None for
            a channel group with a rank-1 raw.

    Raises:
        ValueError: Unless raw is a floating-point array of rank 1, or of
            shape (samples, channels) when channels is not None.
    """
    raw = arrays.get(RAW_KEY)
    expected_rank = 1 if channels is None else 2
    if (
        raw is None
        or raw.ndim != expected_rank
        or not np.issubdtype(raw.dtype, np.floating)
    ):
        expectation = (
            _RAW_EXPECTATION if channels is None else _GROUP_RAW_EXPECTATION
        )
        raise array_error(where, RAW_KEY, expectation, raw)
    if channels is not None and raw.shape[1] != channels:
        raise ValueError(
            f"{where}: tsz.channels lists {channels} channels and raw has "
            f"{raw.shape[1]} columns; they must match"
        )
    return raw


def _parse_runs(
    where: str, arrays: Mapping[str, ZarrArray]
) -> ZarrArray | None:
    """Return the runs array of a channel, or None when it has none.

    Raises:
        ValueError: Unless runs is an int64 array of shape (runs, 3) with at
            least 1 row.
    """
    runs = arrays.get(RUNS_KEY)
    if runs is None:
        return None
    if (
        runs.shape[1:] != (RUNS_COLUMNS,)
        or runs.shape[0] < 1
        or runs.dtype != np.int64
    ):
        raise array_error(where, RUNS_KEY, _RUNS_EXPECTATION, runs)
    return runs


def _parse_member(
    where: str,
    arrays: Mapping[str, ZarrArray],
    number: int,
    name: str,
    shape: tuple[int, ...],
    *,
    integer: bool = False,
) -> ZarrArray | None:
    """Return member name of level number, or None when the level lacks it.

    Raises:
        ValueError: Unless the member has the given shape and an integer
            dtype when integer is true, or a floating-point dtype otherwise.
    """
    array = arrays.get(f"{number}/{name}")
    if array is None:
        return None
    kind = np.integer if integer else np.floating
    if array.shape != shape or not np.issubdtype(array.dtype, kind):
        raise array_error(
            where, name, _member_expectation(shape, integer=integer), array
        )
    return array


def _member_expectation(shape: tuple[int, ...], *, integer: bool) -> str:
    """Return the phrase that names the shape and dtype kind of a member."""
    kind = "an integer" if integer else "a floating-point"
    return f"{kind} array of shape {shape}"


@dataclass(frozen=True, slots=True, eq=False)
class _LevelArrays:
    """One level of a group, as the arrays that hold every channel.

    Attributes:
        number: The level number, counted from 1.
        period_us: The bin width in microseconds that the level group states.
        samples_per_bin: The raw samples that each bin folds.
        minmax: The zarr array of shape (bins, 2), or (bins, channels, 2).
        mean: The array of the mean, or None.
        var: The array of the variance, or None.
        count: The array of the count, or None.
    """

    number: int
    period_us: float
    samples_per_bin: int
    minmax: ZarrArray
    mean: ZarrArray | None
    var: ZarrArray | None
    count: ZarrArray | None

    def for_column(self, column: int | None) -> Level:
        """Return the level of the channel at column, None for rank 1."""

        def pick(array: ZarrArray | None) -> ChannelArray | None:
            return None if array is None else ChannelArray(array, column)

        return Level(
            number=self.number,
            period_us=self.period_us,
            samples_per_bin=self.samples_per_bin,
            minmax=ChannelArray(self.minmax, column),
            mean=pick(self.mean),
            var=pick(self.var),
            count=pick(self.count),
        )


def _parse_level(
    where: str,
    number: int,
    group: ZarrGroup,
    arrays: Mapping[str, ZarrArray],
    rate_hz: float,
    num_samples: int,
    previous: _LevelArrays | None,
    channels: int | None,
) -> _LevelArrays:
    """Return one level of a channel group, given the level below it or None.

    Args:
        where: The location of the channel group.
        number: The level number.
        group: The level group.
        arrays: The arrays below the channel group.
        rate_hz: The sample rate of the channel group.
        num_samples: The length of raw.
        previous: The level below, or None for level 1.
        channels: The number of channels of a continuous group, or None for
            a channel group with rank-1 arrays.

    Raises:
        ValueError: If period_us is not a whole number of samples from 2 to
            2^32 - 1, if it is not an integer multiple of previous.period_us
            of at least 2, if minmax is missing, or if a member has the wrong
            shape or dtype kind.
    """
    where = f"{where} level {number}"
    period_us = parse_level_attrs(group.attrs, where)
    width = period_us * rate_hz / MICROSECONDS_PER_SECOND
    samples_per_bin = nearest_integer(width) if math.isfinite(width) else 0
    expected_us = samples_per_bin * MICROSECONDS_PER_SECOND / rate_hz
    if (
        not MIN_DECIMATION_FACTOR <= samples_per_bin < SAMPLES_PER_BIN_LIMIT
        or abs(period_us - expected_us)
        > LEVEL_PERIOD_TOLERANCE * abs(expected_us)
    ):
        raise ValueError(
            f"{where}: {TSZ_KEY}.period_us must be a whole number of samples, "
            f"from {MIN_DECIMATION_FACTOR} to {SAMPLES_PER_BIN_LIMIT - 1}, at "
            f"rate_hz {rate_hz!r}, within {LEVEL_PERIOD_TOLERANCE!r} "
            f"relative, got {period_us!r}"
        )
    if previous is not None and (
        samples_per_bin % previous.samples_per_bin != 0
        or samples_per_bin < MIN_DECIMATION_FACTOR * previous.samples_per_bin
    ):
        raise ValueError(
            f"{where}: {TSZ_KEY}.period_us must be an integer multiple of "
            f"level {previous.number}'s {previous.period_us!r}, at least "
            f"{MIN_DECIMATION_FACTOR} times it, got {period_us!r}"
        )
    bins = level_bins(num_samples, samples_per_bin)
    across = () if channels is None else (channels,)
    envelope = (bins, *across, ENVELOPE_PAIR_SIZE)
    column = (bins, *across)
    minmax = _parse_member(where, arrays, number, MINMAX_KEY, envelope)
    if minmax is None:
        raise array_error(
            where,
            MINMAX_KEY,
            _member_expectation(envelope, integer=False),
            None,
        )
    return _LevelArrays(
        number=number,
        period_us=period_us,
        samples_per_bin=samples_per_bin,
        minmax=minmax,
        mean=_parse_member(where, arrays, number, MEAN_KEY, column),
        var=_parse_member(where, arrays, number, VAR_KEY, column),
        count=_parse_member(
            where, arrays, number, COUNT_KEY, column, integer=True
        ),
    )


def _level_numbers(
    where: str,
    groups: Mapping[str, ZarrGroup],
    arrays: Mapping[str, ZarrArray],
) -> list[int]:
    """Return the level numbers of a channel in level order.

    Raises:
        ValueError: If a child array has a level name or if the levels are
            not numbered from 1 without a gap.
    """
    check_level_arrays(where, "level", MINMAX_KEY, arrays)
    return check_level_numbers(where, "levels", groups)


def _parse_levels(
    where: str,
    numbers: list[int],
    groups: Mapping[str, ZarrGroup],
    arrays: Mapping[str, ZarrArray],
    rate_hz: float,
    num_samples: int,
    channels: int | None,
) -> list[_LevelArrays]:
    """Return the levels of a channel group, in level order."""
    levels: list[_LevelArrays] = []
    previous: _LevelArrays | None = None
    for number in numbers:
        previous = _parse_level(
            where,
            number,
            groups[str(number)],
            arrays,
            rate_hz,
            num_samples,
            previous,
            channels,
        )
        levels.append(previous)
    return levels


def _column_levels(
    levels: list[_LevelArrays], column: int | None
) -> Mapping[int, Level]:
    """Return the levels of the channel at column, keyed by level number."""
    return MappingProxyType(
        {level.number: level.for_column(column) for level in levels}
    )


def parse_continuous_channel(
    index: int,
    attributes: Mapping[str, object],
    groups: Mapping[str, ZarrGroup],
    arrays: Mapping[str, ZarrArray],
) -> ContinuousChannel:
    """Return the continuous channel that a rank-1 channel group describes.

    The parser ignores unknown nodes and unknown tsz keys.

    Args:
        index: The name of the channel group.
        attributes: The attributes of the channel group.
        groups: The descendant groups, keyed by the path below the group,
            such as 1.
        arrays: The descendant arrays, keyed by the path below the group,
            such as 1/minmax.

    Raises:
        ValueError: If a required key or array is missing, an array has the
            wrong shape or dtype kind, runs is not an int64 array of shape
            (runs, 3), the level numbers have a gap, a level
            is stored as an array, or a level's period_us is not a whole
            number of samples or not an integer multiple of the level below
            it. The message names the channel and the level at fault.
    """
    where = f"channel {index}"
    fields = parse_continuous_attrs(attributes, where)
    numbers = _level_numbers(where, groups, arrays)
    raw = _parse_raw(where, arrays)
    levels = _parse_levels(
        where, numbers, groups, arrays, fields.rate_hz, raw.shape[0], None
    )
    return ContinuousChannel(
        index=index,
        group=index,
        column=0,
        name=fields.name,
        id=fields.id,
        unit=fields.unit,
        rate_hz=fields.rate_hz,
        offset_us=fields.offset_us,
        provenance=fields.provenance,
        raw=ChannelArray(raw),
        levels=_column_levels(levels, None),
        runs_array=_parse_runs(where, arrays),
    )


def parse_continuous_group(
    index: int,
    attributes: Mapping[str, object],
    groups: Mapping[str, ZarrGroup],
    arrays: Mapping[str, ZarrArray],
) -> list[ContinuousChannel]:
    """Return the channels of the continuous group that has name index.

    Channel k of the group has channel index index + k and sits at column k
    of every array. The parser ignores unknown nodes and unknown tsz keys.

    Args:
        index: The name of the group, which is the index of its first channel.
        attributes: The attributes of the group.
        groups: The descendant groups, keyed by the path below the group,
            such as 1.
        arrays: The descendant arrays, keyed by the path below the group,
            such as 1/minmax.

    Raises:
        ValueError: If a required key or array is missing, tsz.channels does
            not match the columns of raw, an array has the wrong shape or
            dtype kind, runs is not an int64 array of shape (runs, 3), the
            level numbers have a gap, a level is stored as an array, or a
            level's period_us is not a whole number of samples or not an
            integer multiple of the level below it. The message names the
            group and the level at fault.
    """
    where = f"channel group {index}"
    fields = parse_continuous_group_attrs(attributes, where)
    width = len(fields.channels)
    numbers = _level_numbers(where, groups, arrays)
    raw = _parse_raw(where, arrays, width)
    levels = _parse_levels(
        where, numbers, groups, arrays, fields.rate_hz, raw.shape[0], width
    )
    runs_array = _parse_runs(where, arrays)
    shared_cache: list[npt.NDArray[np.int64]] = []
    return [
        ContinuousChannel(
            index=index + column,
            group=index,
            column=column,
            name=channel.name,
            id=channel.id,
            unit=channel.unit,
            rate_hz=fields.rate_hz,
            offset_us=fields.offset_us,
            provenance=channel.provenance,
            raw=ChannelArray(raw, column),
            levels=_column_levels(levels, column),
            runs_array=runs_array,
            _runs_cache=shared_cache,
        )
        for column, channel in enumerate(fields.channels)
    ]
