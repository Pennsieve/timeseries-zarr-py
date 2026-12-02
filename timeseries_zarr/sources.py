"""Writer sources that read the channels of an open bundle.

A source gives the writer times in microseconds since the Unix epoch. It adds
epoch_us, the reference time in the same unit, to every time the bundle
stores.
"""

import copy
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import get_args

import numpy as np
import numpy.typing as npt

from timeseries_zarr.columns import decode_channels_rows, decode_event_text
from timeseries_zarr.constants import (
    CHANNELS_KEY,
    DURATIONS_KEY,
    FLOAT32_BYTES,
    LABELS_KEY,
    MAX_LABELS,
    TEXT_KEY,
    WAVEFORM_MEAN_KEY,
    WINDOW_BATCH_BYTES,
)
from timeseries_zarr.protocols import Window
from timeseries_zarr.read_bundle import Bundle
from timeseries_zarr.read_continuous import ContinuousChannel
from timeseries_zarr.read_event import EventChannel, Snippets
from timeseries_zarr.recording import epoch_us
from timeseries_zarr.runs import Run
from timeseries_zarr.types import EventColumn, RecordingMeta
from timeseries_zarr.windows import (
    check_label_range,
    check_not_string,
    integer_argument,
)
from timeseries_zarr.zarr_io import (
    ZarrArray,
    fetch_rows,
    read_columns,
    read_rows,
    zarr_array,
)

_EVENT_COLUMNS: tuple[EventColumn, ...] = get_args(EventColumn.__value__)
"""Every optional column of an event source, in EventColumn order."""


def _channel_id(channel: ContinuousChannel | EventChannel) -> str:
    """Return the id of channel, or its index as a decimal string without one."""
    return str(channel.index) if channel.id is None else channel.id


def _provenance(
    channel: ContinuousChannel | EventChannel,
) -> dict[str, object] | None:
    """Return a deep copy of the channel provenance, or None without one."""
    provenance = channel.provenance
    return None if provenance is None else copy.deepcopy(dict(provenance))


def _event_columns(names: Iterable[str], argument: str) -> set[EventColumn]:
    """Return the event columns that names holds.

    Args:
        names: Column names to check.
        argument: Name of the caller's argument, for the error message.

    Raises:
        TypeError: If names is a string.
        ValueError: If names holds a name outside EventColumn.
    """
    check_not_string(names, argument)
    given = list(names)
    for name in given:
        if name not in _EVENT_COLUMNS:
            raise ValueError(
                f"{argument} must name only the columns {_EVENT_COLUMNS!r}, "
                f"got {name!r}"
            )
    return {column for column in _EVENT_COLUMNS if column in given}


def _carried_columns(
    channel: EventChannel, wanted: set[EventColumn]
) -> frozenset[EventColumn]:
    """Return the columns of wanted that channel holds.

    The result leaves out a text column of width 0, and waveform_mean when it
    leaves out labels.
    """
    held: dict[EventColumn, bool] = {
        "durations": channel.durations is not None,
        "labels": channel.labels is not None,
        "text": channel.text is not None and channel.text.shape[1] > 0,
        "channels": channel.channels is not None,
        "waveform_mean": channel.waveform_mean is not None,
    }
    carried = {column for column in wanted if held[column]}
    if "labels" not in carried:
        carried.discard("waveform_mean")
    return frozenset(carried)


class BundleContinuousSource:
    """A continuous channel of an open bundle as a writer source.

    Sample 0 starts at epoch_us plus the offset_us of the channel. A channel
    with a runs array delivers only its recorded samples, so the NaN samples
    of each pause are not source samples, and runs states the exact start of
    each run.
    """

    __slots__ = ("_channel", "_epoch_us")

    def __init__(self, channel: ContinuousChannel, *, epoch_us: int) -> None:
        """Wrap channel with its reference time.

        Args:
            channel: The continuous channel to read.
            epoch_us: Reference time in microseconds since the Unix epoch.

        Raises:
            TypeError: If epoch_us is not an integer.
        """
        self._channel = channel
        self._epoch_us = integer_argument(epoch_us, "epoch_us")

    @property
    def id(self) -> str:
        """Id of the channel, or its index as a decimal string without one."""
        return _channel_id(self._channel)

    @property
    def name(self) -> str:
        """Name of the channel."""
        return self._channel.name

    @property
    def unit(self) -> str:
        """Unit of the samples."""
        return self._channel.unit

    def provenance(self) -> dict[str, object] | None:
        """Return a copy of the channel provenance, or None without one."""
        return _provenance(self._channel)

    def rate_hz(self) -> float:
        """Return the sample rate in hertz."""
        return self._channel.rate_hz

    def start_us(self) -> int:
        """Return the microseconds since the Unix epoch of sample 0."""
        return self._epoch_us + self._channel.offset_us

    def runs(self) -> list[Run]:
        """Return the runs of the channel in time order.

        A channel without a runs array is one run.
        """
        table = self._channel.runs
        if table is None:
            return [Run(self.start_us(), self.num_samples())]
        return [
            Run(self._epoch_us + int(time_us), int(count))
            for _, count, time_us in table.tolist()
        ]

    def num_samples(self) -> int:
        """Return the number of recorded samples."""
        table = self._channel.runs
        if table is None:
            return self._channel.num_samples
        return int(table[:, 1].sum())

    def read_samples(self, start: int, stop: int) -> npt.NDArray[np.float32]:
        """Return recorded samples start through stop - 1 as float32.

        Args:
            start: Index of the first recorded sample.
            stop: Index after the last recorded sample.

        Raises:
            ValueError: If start is negative or stop is less than start.
        """
        table = self._channel.runs
        if table is None:
            samples = read_rows(self._channel.raw, start, stop)
            return np.asarray(samples, dtype=np.float32)
        if start < 0 or stop < start:
            raise ValueError(
                f"sample range must have 0 <= start <= stop, got "
                f"[{start}, {stop})"
            )
        pieces = []
        recorded = 0
        for first, count, _ in table.tolist():
            low, high = max(start, recorded), min(stop, recorded + count)
            if low < high:
                grid = first + low - recorded
                rows = read_rows(self._channel.raw, grid, grid + high - low)
                pieces.append(np.asarray(rows, dtype=np.float32))
            recorded += count
        if not pieces:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(pieces)


def _column_runs(columns: Sequence[int]) -> list[tuple[int, int]]:
    """Return the first and stop of each run of consecutive columns."""
    runs: list[tuple[int, int]] = []
    for column in columns:
        if runs and runs[-1][1] == column:
            runs[-1] = (runs[-1][0], column + 1)
        else:
            runs.append((column, column + 1))
    return runs


def _block_rows(array: ZarrArray, columns: int) -> int:
    """Return the rows of one window of columns channels of array.

    A window holds at most one shard of rows and WINDOW_BATCH_BYTES of
    float32 samples. Its rows are a whole number of chunks.
    """
    chunk_rows = array.chunks[0]
    shard_rows = (array.shards or array.chunks)[0]
    rows = min(shard_rows, WINDOW_BATCH_BYTES // (columns * FLOAT32_BYTES))
    return max(chunk_rows, rows - rows % chunk_rows)


class BundleGroupSource:
    """The kept channels of a continuous group of an open bundle as one source.

    The channels share the rate, the first sample time, and the runs of their
    group. A window is the recorded samples of every channel over the same
    span of rows, as an array of (rows, channels). A group with a runs array
    delivers only its recorded samples, so the NaN samples of each pause are
    not source samples.
    """

    __slots__ = ("_channels", "_sources")

    def __init__(
        self, channels: Sequence[ContinuousChannel], *, epoch_us: int
    ) -> None:
        """Wrap channels with their reference time.

        Args:
            channels: The channels to read, in column order. They belong to
                one group.
            epoch_us: Reference time in microseconds since the Unix epoch.

        Raises:
            TypeError: If epoch_us is not an integer.
            ValueError: If channels is empty, or if the channels do not lie in
                increasing columns of one group.
        """
        if not channels:
            raise ValueError("a group source needs at least one channel")
        group = channels[0].group
        columns = [channel.column for channel in channels]
        if any(channel.group != group for channel in channels) or any(
            later <= earlier
            for earlier, later in zip(columns, columns[1:], strict=False)
        ):
            raise ValueError(
                "the channels of a group source must lie in increasing "
                f"columns of one group, got groups "
                f"{[channel.group for channel in channels]} and columns "
                f"{columns}"
            )
        self._channels = list(channels)
        self._sources = [
            BundleContinuousSource(channel, epoch_us=epoch_us)
            for channel in channels
        ]

    def channels(self) -> list[BundleContinuousSource]:
        """Return the channels in channel order."""
        return self._sources

    def iter_windows(self) -> Iterator[Window]:
        """Yield the recorded samples of every channel, one window at a time.

        Each window is a float32 array of (rows, channels) that one read of
        the group fills. The windows cover each run in turn, or the whole
        array for a group without a runs array.
        """
        first = self._channels[0]
        array = first.raw.source
        columns = _column_runs([channel.column for channel in self._channels])
        rows = _block_rows(zarr_array(array), len(self._channels))
        table = first.runs
        spans = (
            [(0, first.num_samples)]
            if table is None
            else [
                (int(grid), int(grid) + int(count))
                for grid, count, _ in table.tolist()
            ]
        )
        for first_row, stop_row in spans:
            for start in range(first_row, stop_row, rows):
                stop = min(start + rows, stop_row)
                requests = [
                    (array, start, stop, low, high) for low, high in columns
                ]
                parts = [
                    read_columns(array, start, stop, low, high, fetch)
                    for (low, high), fetch in zip(
                        columns, fetch_rows(requests), strict=True
                    )
                ]
                yield np.asarray(
                    parts[0] if len(parts) == 1 else np.concatenate(parts, 1),
                    dtype=np.float32,
                )


class BundleEventSource:
    """An event channel of an open bundle as a writer source.

    The source carries a named column when the channel holds it, except a text
    column of width 0, and waveform_mean when it carries no labels. The source
    never carries values or waveforms. It defines waveform_event_sample, as
    WaveformEventSampleSource declares it.
    """

    __slots__ = (
        "_arrays",
        "_channel",
        "_columns",
        "_epoch_us",
        "_ids",
        "_max_duration",
        "_num_labels",
    )

    def __init__(
        self,
        channel: EventChannel,
        ids: Mapping[int, str],
        *,
        epoch_us: int,
        columns: Iterable[str] | None = None,
    ) -> None:
        """Wrap channel with the ids of the bundle and its reference time.

        Args:
            channel: The event channel to read.
            ids: Id of each channel the writer receives, by channel index.
            epoch_us: Reference time in microseconds since the Unix epoch.
            columns: Optional columns to carry. None names every one.

        Raises:
            TypeError: If epoch_us is not an integer or columns is a string.
            ValueError: If columns names a column outside EventColumn.
        """
        wanted = (
            set(_EVENT_COLUMNS)
            if columns is None
            else _event_columns(columns, "columns")
        )
        self._channel = channel
        self._ids = dict(ids)
        self._epoch_us = integer_argument(epoch_us, "epoch_us")
        self._columns = _carried_columns(channel, wanted)
        self._arrays: dict[str, ZarrArray | None] = {
            DURATIONS_KEY: channel.durations,
            LABELS_KEY: channel.labels,
            TEXT_KEY: channel.text,
            CHANNELS_KEY: channel.channels,
        }
        # A fallback reads a whole column, and a caller can ask again.
        self._max_duration: int | None = None
        self._num_labels: int | None = None

    @property
    def id(self) -> str:
        """Id of the channel, or its index as a decimal string without one."""
        return _channel_id(self._channel)

    @property
    def name(self) -> str:
        """Name of the channel."""
        return self._channel.name

    @property
    def unit(self) -> str | None:
        """Unit of the channel, or None without one."""
        return self._channel.unit

    def provenance(self) -> dict[str, object] | None:
        """Return a copy of the channel provenance, or None without one."""
        return _provenance(self._channel)

    def num_events(self) -> int:
        """Return the number of events."""
        return self._channel.num_events

    def columns(self) -> frozenset[EventColumn]:
        """Return the optional columns the source carries."""
        return self._columns

    def label_names(self) -> list[str] | None:
        """Return the label names of the channel, or None without them."""
        names = self._channel.label_names
        return None if names is None else list(names)

    def num_labels(self) -> int:
        """Return the number of label categories, or 0 without labels.

        The number is the length of label_names. Without label_names it is one
        more than the largest label, or 1 without events.
        """
        if "labels" not in self._columns:
            return 0
        if self._num_labels is None:
            self._num_labels = self._channel.num_labels()
        return self._num_labels

    def max_duration_us(self) -> int | None:
        """Return the bound on every duration, or None without durations.

        The bound is the max_duration_us of the channel, else the largest
        duration, or 0 without events.
        """
        if "durations" not in self._columns:
            return None
        channel = self._channel
        if channel.max_duration_us is not None:
            return channel.max_duration_us
        if self._max_duration is None:
            durations = read_rows(
                self._array(DURATIONS_KEY), 0, channel.num_events
            )
            self._max_duration = int(durations.max(initial=0))
        return self._max_duration

    def text_width(self) -> int:
        """Return the byte width of the text column, or 0 without text."""
        if "text" not in self._columns:
            return 0
        return self._array(TEXT_KEY).shape[1]

    def read_events(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        """Return the times of events start through stop - 1.

        Each time is in microseconds since the Unix epoch.

        Args:
            start: Index of the first event.
            stop: Index after the last event.
        """
        times = read_rows(self._channel.events, start, stop)
        return np.asarray(times, dtype=np.int64) + self._epoch_us

    def read_durations(self, start: int, stop: int) -> npt.NDArray[np.int64]:
        """Return the durations of events start through stop - 1.

        Args:
            start: Index of the first event.
            stop: Index after the last event.

        Raises:
            ValueError: If the channel has no durations.
        """
        rows = read_rows(self._array(DURATIONS_KEY), start, stop)
        return np.asarray(rows, dtype=np.int64)

    def read_labels(self, start: int, stop: int) -> npt.NDArray[np.uint16]:
        """Return the labels of events start through stop - 1.

        Args:
            start: Index of the first event.
            stop: Index after the last event.

        Raises:
            ValueError: If the channel has no labels, or if a label is below 0
                or at least MAX_LABELS.
        """
        rows = read_rows(self._array(LABELS_KEY), start, stop)
        check_label_range(f"channel {self._channel.index}", rows, MAX_LABELS)
        return np.asarray(rows, dtype=np.uint16)

    def read_text(self, start: int, stop: int) -> list[str]:
        """Return the decoded texts of events start through stop - 1.

        Args:
            start: Index of the first event.
            stop: Index after the last event.

        Raises:
            ValueError: If the channel has no text or the text of an event is
                not valid UTF-8.
        """
        rows = read_rows(self._array(TEXT_KEY), start, stop)
        return decode_event_text(
            rows,
            range(start, start + rows.shape[0]),
            f"channel {self._channel.index}",
        )

    def read_channel_ids(self, start: int, stop: int) -> list[list[str]]:
        """Return the channel ids each event start through stop - 1 names.

        An empty list means the event applies to no channel.

        Args:
            start: Index of the first event.
            stop: Index after the last event.

        Raises:
            ValueError: If the channel has no channels column or an event
                names a channel index that ids lacks.
        """
        rows = read_rows(self._array(CHANNELS_KEY), start, stop)
        id_lists = []
        rows_indices = decode_channels_rows(rows)
        for event, indices in enumerate(rows_indices, start=start):
            for index in indices:
                if index not in self._ids:
                    raise ValueError(
                        f"channel {self._channel.index}: event {event} names "
                        f"channel index {index}, and the source maps the "
                        f"channel indices {sorted(self._ids)}"
                    )
            id_lists.append([self._ids[index] for index in indices])
        return id_lists

    def waveform_mean(self) -> npt.NDArray[np.float32]:
        """Return the mean snippet of each label, shaped (labels, samples).

        Raises:
            ValueError: If the channel has no waveform_mean.
        """
        values = self._snippets().read().values
        return np.asarray(values, dtype=np.float32)

    def waveform_period_us(self) -> float:
        """Return the microseconds between adjacent snippet samples.

        Raises:
            ValueError: If the channel has no waveform_mean.
        """
        return self._snippets().period_us

    def waveform_event_sample(self) -> int:
        """Return the index of the snippet sample at the event time.

        Raises:
            ValueError: If the channel has no waveform_mean.
        """
        return self._snippets().event_sample

    def _array(self, name: str) -> ZarrArray:
        """Return the array of the per-event column called name.

        Raises:
            ValueError: If the channel has no such column.
        """
        array = self._arrays[name]
        if array is None:
            raise ValueError(_missing_column(self._channel.index, name))
        return array

    def _snippets(self) -> Snippets:
        """Return the waveform_mean of the channel.

        Raises:
            ValueError: If the channel has none.
        """
        snippets = self._channel.waveform_mean
        if snippets is None:
            raise ValueError(
                _missing_column(self._channel.index, WAVEFORM_MEAN_KEY)
            )
        return snippets


def _missing_column(index: int, name: str) -> str:
    """Return the error message for a column that channel index lacks."""
    return (
        f"channel {index} has no {name} column; read only a column that "
        "columns() names"
    )


def bundle_epoch_us(bundle: Bundle) -> int:
    """Return the reference time in microseconds since the Unix epoch.

    The reference time is the reference_time of recording.json, and the
    arithmetic is exact in integers. A bundle without that time gives 0.

    Args:
        bundle: The open bundle.
    """
    recording = bundle.recording
    reference = None if recording is None else recording.reference_time
    return 0 if reference is None else epoch_us(reference)


def recording_meta(bundle: Bundle) -> RecordingMeta | None:
    """Return the recording input that rewrites the recording.json of bundle.

    The result holds the reference time and the session start of
    recording.json, and subject, session, and source as deep copies in plain
    dicts. The writer uses the reference time as it is, so a rewrite keeps
    every offset and a channel that begins before it gets a negative offset.
    session leaves out start_time, which the writer puts back from
    session_start_time. wall_clock is whether recording.json holds a
    reference_time, so a rewrite of a bundle without one stays without one.

    Args:
        bundle: The open bundle.

    Returns:
        The recording input, or None for a bundle without recording.json.
    """
    recording = bundle.recording
    if recording is None:
        return None
    session = copy.deepcopy(dict(recording.session))
    session.pop("start_time", None)
    return RecordingMeta(
        session_start_time=recording.session_start_time,
        reference_time=recording.reference_time,
        subject=copy.deepcopy(dict(recording.subject)),
        session=session,
        source=copy.deepcopy(dict(recording.source)),
        wall_clock=recording.reference_time is not None,
    )


def channel_ids(
    bundle: Bundle, indices: Iterable[int] | None = None
) -> dict[int, str]:
    """Return the id of each channel of bundle that indices names, in index order.

    A channel without an id gets its index as a decimal string.

    Args:
        bundle: The open bundle.
        indices: Channel indices to include. None names every channel, and an index the
            bundle lacks is left out of the result.

    Raises:
        ValueError: If two of the included channels share an id.
    """
    chosen = None if indices is None else set(indices)
    ids: dict[int, str] = {}
    owners: dict[str, int] = {}
    for index, channel in bundle.channels.items():
        if chosen is not None and index not in chosen:
            continue
        channel_id = _channel_id(channel)
        if channel_id in owners:
            raise ValueError(
                f"channels {owners[channel_id]} and {index} share the id "
                f"{channel_id!r}; indices must name at most one of them"
            )
        owners[channel_id] = index
        ids[index] = channel_id
    return ids


def bundle_sources(
    bundle: Bundle,
    indices: Iterable[int] | None = None,
    *,
    epoch_us: int | None = None,
    drop_columns: Iterable[str] = frozenset(),
) -> tuple[
    list[BundleContinuousSource | BundleGroupSource], list[BundleEventSource]
]:
    """Return writer sources for channels of bundle, each list in index order.

    The kept channels of one continuous group make one BundleGroupSource when
    there are two or more, and a lone kept channel is a BundleContinuousSource.
    A group source stands at the index of its first kept channel.

    Each event source maps the index of every kept channel to its id. An index
    whose channel has no id maps to the index as a decimal string. An event that
    names a channel outside indices then makes read_channel_ids raise ValueError
    during write_bundle, unless drop_columns holds channels. The output_path
    of write_bundle must differ from the location of bundle.

    Args:
        bundle: The open bundle.
        indices: Channel indices to keep. None keeps every channel.
        epoch_us: Reference time in microseconds since the Unix epoch. None
            takes the reference_time of recording.json, or 0 without one.
        drop_columns: Event columns that no event source carries.

    Returns:
        The continuous sources and the event sources, each list in index order.

    Raises:
        KeyError: If indices names a channel the bundle lacks.
        TypeError: If epoch_us is not an integer or drop_columns is a string.
        ValueError: If drop_columns names a column outside EventColumn or two
            kept channels share an id.
    """
    wanted = set(_EVENT_COLUMNS) - _event_columns(drop_columns, "drop_columns")
    chosen = set(bundle.channels)
    if indices is not None:
        chosen = set()
        for index in indices:
            if index not in bundle.channels:
                listed = (
                    ", ".join(str(known) for known in bundle.channels) or "none"
                )
                raise KeyError(
                    f"the bundle has no channel {index!r}; its channel indices "
                    f"are {listed}"
                )
            chosen.add(index)
    epoch = (
        bundle_epoch_us(bundle)
        if epoch_us is None
        else integer_argument(epoch_us, "epoch_us")
    )
    ids = channel_ids(bundle, chosen)
    members: dict[int, list[ContinuousChannel]] = {}
    for index, channel in bundle.channels.items():
        if index in chosen and isinstance(channel, ContinuousChannel):
            members.setdefault(channel.group, []).append(channel)
    continuous: list[BundleContinuousSource | BundleGroupSource] = []
    events: list[BundleEventSource] = []
    for index, channel in bundle.channels.items():
        if index not in chosen:
            continue
        if isinstance(channel, ContinuousChannel):
            kept = members[channel.group]
            if len(kept) == 1:
                continuous.append(
                    BundleContinuousSource(channel, epoch_us=epoch)
                )
            elif channel is kept[0]:
                continuous.append(BundleGroupSource(kept, epoch_us=epoch))
        else:
            events.append(
                BundleEventSource(channel, ids, epoch_us=epoch, columns=wanted)
            )
    return continuous, events
