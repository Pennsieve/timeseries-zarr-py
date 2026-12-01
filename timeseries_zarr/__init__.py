"""Read and write TS-Zarr bundles of neurophysiology time series."""

from timeseries_zarr.bundle import write_bundle
from timeseries_zarr.columns import (
    decode_channels_rows,
    decode_text_rows,
    text_width,
)
from timeseries_zarr.constants import (
    DEFAULT_DECIMATION_FACTOR,
    MAX_LABELS,
    UNIT_TO_UV,
    WINDOW_BATCH_BYTES,
    max_levels_for,
)
from timeseries_zarr.protocols import (
    ContinuousChannelMetadata,
    ContinuousChannelSource,
    EventChannelSource,
    MultiChannelSource,
    RunsSource,
    WaveformEventSampleSource,
)
from timeseries_zarr.read_bundle import Bundle, Channel, open_bundle
from timeseries_zarr.read_continuous import (
    Bins,
    ContinuousChannel,
    Level,
    Samples,
)
from timeseries_zarr.read_event import (
    CountLevel,
    Counts,
    EventChannel,
    EventTable,
    Snippets,
    Waveform,
)
from timeseries_zarr.read_recording import Recording
from timeseries_zarr.runs import Run
from timeseries_zarr.sizing import channel_writer_bytes
from timeseries_zarr.sources import bundle_sources, recording_meta
from timeseries_zarr.stack import BinMember, Stack
from timeseries_zarr.types import (
    EventColumn,
    Finding,
    RecordingMeta,
    VoltagePolicy,
    WriteOpts,
)
from timeseries_zarr.validator import validate_bundle
from timeseries_zarr.zarr_io import ChannelArray

try:
    from timeseries_zarr._version import version as __version__
except ImportError:
    __version__ = "0+unknown"

__all__ = [
    "DEFAULT_DECIMATION_FACTOR",
    "MAX_LABELS",
    "UNIT_TO_UV",
    "WINDOW_BATCH_BYTES",
    "BinMember",
    "Bins",
    "Bundle",
    "Channel",
    "ChannelArray",
    "ContinuousChannel",
    "ContinuousChannelMetadata",
    "ContinuousChannelSource",
    "CountLevel",
    "Counts",
    "EventChannel",
    "EventChannelSource",
    "EventColumn",
    "EventTable",
    "Finding",
    "Level",
    "MultiChannelSource",
    "Recording",
    "RecordingMeta",
    "Run",
    "RunsSource",
    "Samples",
    "Snippets",
    "Stack",
    "VoltagePolicy",
    "Waveform",
    "WaveformEventSampleSource",
    "WriteOpts",
    "__version__",
    "bundle_sources",
    "channel_writer_bytes",
    "decode_channels_rows",
    "decode_text_rows",
    "max_levels_for",
    "open_bundle",
    "recording_meta",
    "text_width",
    "validate_bundle",
    "write_bundle",
]
