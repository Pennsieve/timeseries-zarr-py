"""Open a bundle and parse its channels and its recording.json."""

import itertools
import os
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Self, SupportsIndex

import numpy as np
import numpy.typing as npt

from timeseries_zarr.attrs import parse_channel_kind, parse_version, tsz_fields
from timeseries_zarr.constants import CHANNEL_KINDS
from timeseries_zarr.read_continuous import (
    ContinuousChannel,
    parse_continuous_group,
)
from timeseries_zarr.read_event import EventChannel, parse_event_channel
from timeseries_zarr.read_recording import Recording, parse_recording_text
from timeseries_zarr.recording import RECORDING_FILE
from timeseries_zarr.stack import BinMember, Stack, stack_channels
from timeseries_zarr.windows import (
    canonical_number,
    integer_argument,
    window_bounds,
)
from timeseries_zarr.zarr_io import (
    BundleLocation,
    ZarrArray,
    ZarrGroup,
    close_store,
    descendants,
    open_root_with_object,
    read_store_bytes,
    store_location,
)

type Channel = ContinuousChannel | EventChannel

_PACKAGE_DIRECTORY = f"{Path(__file__).parent}{os.sep}"

_ABSENT = "-"
_COLUMN_SEPARATOR = "  "
_DATETIME_LIMIT_EXPONENT = 62
_DATETIME_LIMIT_US = 2**_DATETIME_LIMIT_EXPONENT
_DATETIME_BOUND = (
    "time_us must hold NaN or times below "
    f"2^{_DATETIME_LIMIT_EXPONENT} microseconds in magnitude"
)
_DESCRIBE_HEADER: tuple[str, ...] = (
    "index",
    "kind",
    "name",
    "id",
    "unit",
    "rate_hz",
    "length",
    "levels",
)


def _counted(count: int, noun: str) -> str:
    """Return count followed by noun, plural unless count is 1."""
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _level_span(count: int) -> str:
    """Return the level numbers 1 through count as a range."""
    if count == 0:
        return _ABSENT
    if count == 1:
        return "1"
    return f"1-{count}"


def _describe_row(channel: Channel) -> tuple[str, ...]:
    """Return the cells of the describe table for one channel."""
    if isinstance(channel, ContinuousChannel):
        return (
            str(channel.index),
            channel.kind,
            channel.name,
            _ABSENT if channel.id is None else channel.id,
            channel.unit,
            str(channel.rate_hz),
            _counted(channel.num_samples, "sample"),
            _level_span(len(channel.levels)),
        )
    return (
        str(channel.index),
        channel.kind,
        channel.name,
        _ABSENT if channel.id is None else channel.id,
        _ABSENT if channel.unit is None else channel.unit,
        _ABSENT,
        _counted(channel.num_events, "event"),
        _level_span(len(channel.count_levels)),
    )


def _table(rows: Sequence[tuple[str, ...]]) -> str:
    """Return rows as lines of cells padded to the widest cell of a column.

    The last column has no padding.
    """
    widths = [
        max(len(row[column]) for row in rows)
        for column in range(len(rows[0]) - 1)
    ]
    lines = []
    for row in rows:
        padded = [
            cell.ljust(width)
            for cell, width in zip(row[:-1], widths, strict=True)
        ]
        lines.append(_COLUMN_SEPARATOR.join([*padded, row[-1]]))
    return "\n".join(lines)


def _microsecond_offsets(
    time_us: npt.ArrayLike,
) -> npt.NDArray[np.timedelta64]:
    """Return time_us as whole microseconds, with NaT for a NaN.

    An integer keeps its value, and a fraction rounds half to even.

    Args:
        time_us: Times in microseconds.

    Returns:
        A timedelta64[us] array of the same shape as time_us.

    Raises:
        ValueError: A time is infinite or reaches _DATETIME_LIMIT_US in
            magnitude.
    """
    try:
        values = np.asarray(time_us)
        is_integer = np.issubdtype(values.dtype, np.integer)
        if not is_integer:
            values = np.rint(np.asarray(time_us, dtype=np.float64))
    except OverflowError as error:
        raise ValueError(
            f"{_DATETIME_BOUND}, got a number beyond the float64 range"
        ) from error
    flat = np.ravel(values)
    # The bound keeps the reference time plus an offset inside datetime64[us].
    inside = (flat > -_DATETIME_LIMIT_US) & (flat < _DATETIME_LIMIT_US)
    if not is_integer:
        inside |= np.isnan(flat)
    if not inside.all():
        outside = flat[~inside][0]
        shown = int(outside) if is_integer else float(outside)
        raise ValueError(f"{_DATETIME_BOUND}, got {shown}")
    return values.astype("timedelta64[us]")


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Bundle:
    """A bundle opened for reading.

    Attributes:
        root: The root group of the store.
        version: The tsz.version of the root group.
        recording: The parsed recording.json, or None when the bundle has
            none.
        channels: Each channel by index, in index order. A channel group whose
            kind is unknown is absent.
    """

    root: ZarrGroup
    version: str
    recording: Recording | None
    channels: Mapping[int, Channel]

    @property
    def continuous(self) -> dict[int, ContinuousChannel]:
        """Continuous channels by index, in index order."""
        return {
            index: channel
            for index, channel in self.channels.items()
            if isinstance(channel, ContinuousChannel)
        }

    @property
    def events(self) -> dict[int, EventChannel]:
        """Event channels by index, in index order."""
        return {
            index: channel
            for index, channel in self.channels.items()
            if isinstance(channel, EventChannel)
        }

    @property
    def location(self) -> str:
        """URL of the store and path that hold the root group.

        A store over an archive or a prefixed directory filesystem gives the
        URL in its outer filesystem, which need not reopen. A wrapper store
        over a local store or an FsspecStore gives the URL of the store it
        holds. Any other store, such as a MemoryStore, gives zarr's own
        string, which need not reopen.
        """
        return store_location(self.root)

    def channel(self, name_or_id: str) -> Channel:
        """Return the channel whose name, or else whose id, is name_or_id.

        A name match takes precedence over an id match.

        Args:
            name_or_id: A channel name or id.

        Returns:
            The matching channel.

        Raises:
            ValueError: Several channels share the name, or share the id when
                no name matches.
            KeyError: No channel has that name or id.
        """
        named = [
            index
            for index, channel in self.channels.items()
            if channel.name == name_or_id
        ]
        identified = [
            index
            for index, channel in self.channels.items()
            if channel.id == name_or_id
        ]
        for noun, indices in (("name", named), ("id", identified)):
            if len(indices) == 1:
                return self.channels[indices[0]]
            if indices:
                listed = ", ".join(str(index) for index in indices)
                raise ValueError(
                    f"channels {listed} share the {noun} {name_or_id!r}; "
                    "select one of them by index in channels"
                )
        raise KeyError(
            f"no channel has the name or id {name_or_id!r}; describe() lists "
            "the name and id of each channel"
        )

    def describe(self) -> str:
        """Return a plain-text table with one line per channel after a header.

        An absent value shows as a hyphen. The levels column gives the range
        of level numbers, or of count level numbers on an event channel.
        """
        rows = [_DESCRIBE_HEADER]
        rows.extend(
            _describe_row(channel) for channel in self.channels.values()
        )
        return _table(rows)

    def datetimes(self, time_us: npt.ArrayLike) -> npt.NDArray[np.datetime64]:
        """Return each time in time_us as a UTC datetime64[us].

        A fraction rounds to the nearest microsecond. A time halfway between
        two microseconds rounds to the even one.

        Args:
            time_us: Microseconds from the reference time.

        Returns:
            A datetime64[us] array of the shape of time_us, with NaT for a
            NaN.

        Raises:
            ValueError: recording.json holds no reference_time, or one whose
                UTC time falls outside years 1 through 9999. Also raised when
                a time is infinite or reaches 2^62 microseconds in magnitude.
        """
        reference = (
            None if self.recording is None else self.recording.reference_time
        )
        if reference is None:
            raise ValueError(
                f"{RECORDING_FILE} holds no reference_time; "
                "datetimes are unavailable"
            )
        try:
            utc = reference.astimezone(UTC)
        except OverflowError as error:
            raise ValueError(
                f"{RECORDING_FILE}: reference_time must fall within years 1 "
                f"through 9999 in UTC, got {reference.isoformat()!r}"
            ) from error
        # numpy warns on a datetime that carries a UTC offset.
        reference64 = np.datetime64(utc.replace(tzinfo=None), "us")
        offsets = _microsecond_offsets(time_us)
        return np.asarray(reference64 + offsets, dtype="datetime64[us]")

    def stack(
        self,
        indices: Sequence[int],
        start_us: SupportsIndex | None = None,
        end_us: SupportsIndex | None = None,
        *,
        level: SupportsIndex = 0,
        member: BinMember = "mean",
        max_workers: SupportsIndex = 1,
    ) -> Stack:
        """Return the window of each continuous channel in indices as a Stack.

        The rows follow the order of indices. The rows span every entry that
        overlaps the window on any channel. A row holds NaN past the end of
        its channel, or 0 when member is count. The result does not depend on
        max_workers.

        Args:
            indices: Channel indices of the continuous channels to stack.
            start_us: Inclusive start of the window. None leaves it open.
            end_us: Exclusive end of the window. None leaves it open.
            level: Level 0 reads the raw samples, and the member of the Stack
                is then None. A level of at least 1 reads member from the
                bins of that level.
            member: The bin member to read at a level of at least 1.
            max_workers: The number of threads that decode the channels. 1
                decodes them in order on the calling thread. One call to the
                store fetches the bytes of every channel first.

        Returns:
            The stacked window.

        Raises:
            KeyError: No channel has an index.
            ValueError: indices is empty, repeats an index, or names an event
                channel. Also raised when the channels differ in rate_hz or
                offset_us, a channel lacks the level or member, member is not
                a BinMember at a level of at least 1, end_us is before
                start_us, or max_workers is below 1.
            TypeError: A bound, level, or max_workers is not an integer.
        """
        channels = [self._continuous_channel(index) for index in indices]
        number = integer_argument(level, "level")
        start, end = window_bounds(start_us, end_us)
        return stack_channels(
            channels,
            start,
            end,
            level=number,
            member=member,
            max_workers=max_workers,
        )

    def _continuous_channel(self, index: int) -> ContinuousChannel:
        """Return the continuous channel with that index.

        Raises:
            KeyError: No channel has the index.
            ValueError: The index names an event channel.
        """
        channel = self.channels.get(index)
        if isinstance(channel, ContinuousChannel):
            return channel
        listed = ", ".join(str(known) for known in self.continuous) or "none"
        if channel is None:
            raise KeyError(
                f"the bundle has no channel {index!r}; its continuous channel "
                f"indices are {listed}"
            )
        raise ValueError(
            f"channel {index} is an event channel; the continuous channel indices "
            f"are {listed}"
        )

    def close(self) -> None:
        """Close the store that holds the bundle. A second call does nothing."""
        close_store(self.root)

    def __enter__(self) -> Self:
        """Return the bundle."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the store that holds the bundle."""
        self.close()

    def __repr__(self) -> str:
        """Return the location, the version, and the channel counts."""
        return (
            f"Bundle({self.location!r}, version={self.version!r}, "
            f"continuous={len(self.continuous)}, events={len(self.events)})"
        )


def _by_top_name[T](nodes: Mapping[str, T]) -> dict[str, dict[str, T]]:
    """Group nodes below the root by the top-level group that holds them.

    The inner dict keys each node by its path below that group, such as
    1/minmax.

    Args:
        nodes: Nodes by path below the root.

    Returns:
        The nodes by top-level group name.
    """
    grouped: dict[str, dict[str, T]] = {}
    for path, node in nodes.items():
        top, separator, below = path.partition("/")
        if separator:
            grouped.setdefault(top, {})[below] = node
    return grouped


def _parse_channels(
    index: int,
    attributes: Mapping[str, object],
    groups: Mapping[str, ZarrGroup],
    arrays: Mapping[str, ZarrArray],
    channel_count: int | None = None,
) -> list[Channel]:
    """Return the channels of channel group index.

    A continuous group holds one channel for each entry of tsz.channels, and
    any other known kind holds one channel. An unknown kind gives no channel
    and issues a UserWarning.

    Args:
        index: The name of the channel group.
        attributes: The attributes of the channel group.
        groups: The groups below the channel group, by relative path.
        arrays: The arrays below the channel group, by relative path.
        channel_count: The number of channels in the bundle, which an event
            channel checks its channels column against.

    Raises:
        ValueError: The channel group does not parse.
    """
    where = f"channel {index}"
    kind = parse_channel_kind(attributes, where)
    if kind == "continuous":
        return list(parse_continuous_group(index, attributes, groups, arrays))
    if kind == "event":
        return [
            parse_event_channel(
                index, attributes, groups, arrays, channel_count
            )
        ]
    unknown = tsz_fields(attributes, where)["kind"]
    known = " or ".join(repr(name) for name in CHANNEL_KINDS)
    # The warning names the first caller outside this package.
    warnings.warn(
        f"skipped channel {index}: tsz.kind must be {known}, got {unknown!r}",
        UserWarning,
        skip_file_prefixes=(_PACKAGE_DIRECTORY,),
    )
    return []


def _check_spans(spans: Sequence[tuple[int, int]]) -> None:
    """Raise ValueError if a channel group starts inside a group before it.

    Args:
        spans: The name and the channel count of each channel group, sorted by
            name.
    """
    for (name, width), (following, _) in itertools.pairwise(spans):
        if following < name + width:
            raise ValueError(
                f"channel group {following} lies inside channel group "
                f"{name}, which holds channels {name} through "
                f"{name + width - 1}"
            )


def parse_bundle(root: ZarrGroup) -> Bundle:
    """Return the bundle that an open root group holds.

    A channel group is a top-level group whose name is a decimal number
    without a leading zero. A continuous group holds one channel for each entry
    of its channels list, and its name is the index of the first. An event
    channel group holds one channel, and its name is its index. The
    parser ignores every other top-level node. It skips a channel group of
    unknown kind with a UserWarning. It reads recording.json through the
    store of root.

    Args:
        root: An open root group.

    Raises:
        ValueError: The root tsz.version is not a major.minor string with
            major version MAJOR_VERSION. Also raised when a channel group or
            recording.json does not parse, or when a channel group starts
            inside the channels of the group before it.
    """
    return _parse_bundle(root, lambda: read_store_bytes(root, RECORDING_FILE))


def _parse_bundle(
    root: ZarrGroup, read_recording: Callable[[], bytes | None]
) -> Bundle:
    """Return the bundle that root holds, reading recording.json last."""
    version = parse_version(dict(root.attrs))
    groups, arrays = descendants(root)
    groups_below = _by_top_name(groups)
    arrays_below = _by_top_name(arrays)
    # A nested path holds a slash, so canonical_number reads no number in it.
    numbered = sorted(
        (number, name)
        for name in groups
        if (number := canonical_number(name)) is not None
    )
    # An event channel checks its channels column against the channel count,
    # so every continuous group parses first.
    channels: dict[int, Channel] = {}
    spans: list[tuple[int, int]] = []
    for index, name in numbered:
        attributes = dict(groups[name].attrs)
        width = 1
        if parse_channel_kind(attributes, f"channel {index}") == "continuous":
            parsed = _parse_channels(
                index,
                attributes,
                groups_below.get(name, {}),
                arrays_below.get(name, {}),
            )
            width = len(parsed)
            channels.update((channel.index, channel) for channel in parsed)
        spans.append((index, width))
    _check_spans(spans)
    # The channel indices of a conforming bundle are 0 through C - 1.
    channel_count = max((name + width for name, width in spans), default=0)
    for index, name in numbered:
        attributes = dict(groups[name].attrs)
        if parse_channel_kind(attributes, f"channel {index}") != "continuous":
            parsed = _parse_channels(
                index,
                attributes,
                groups_below.get(name, {}),
                arrays_below.get(name, {}),
                channel_count,
            )
            channels.update((channel.index, channel) for channel in parsed)
    data = read_recording()
    try:
        text = None if data is None else data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{RECORDING_FILE} is not valid UTF-8 at byte {error.start}"
        ) from error
    return Bundle(
        root=root,
        version=version,
        recording=None if text is None else parse_recording_text(text),
        channels=MappingProxyType(dict(sorted(channels.items()))),
    )


def open_bundle(
    location: BundleLocation, *, storage_options: dict[str, Any] | None = None
) -> Bundle:
    """Open the bundle at location for reading.

    A relative path resolves against the working directory at the open. The
    open reads the root zarr.json and recording.json in one store call and no
    other object. It skips a channel group of unknown kind with a
    UserWarning.

    Args:
        location: A local path, a file URL, an fsspec URL, a zarr Store, or a
            StorePath.
        storage_options: Options that go to fsspec with a remote URL.

    Raises:
        ValueError: The root zarr.json carries no consolidated metadata, or
            the root tsz.version is not a major.minor string with major
            version 1. Also raised when a channel group or recording.json
            does not parse, a file URL names a host other than localhost or
            holds a query or fragment, or the root is an array.
        FileNotFoundError: location has no root zarr.json.
        TypeError: storage_options comes with a memory URL or a location that
            is not a remote URL.
        ImportError: A remote URL needs fsspec and fsspec is not installed.
    """
    root, recording = open_root_with_object(
        location, storage_options, RECORDING_FILE
    )
    return _parse_bundle(root, lambda: recording)
