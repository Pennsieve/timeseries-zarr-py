# Architecture

Data flows one way through the writer: read, plan, stream and fold, write. No stage
reaches back into an earlier one.

## Input adapters

`protocols.py` declares `ContinuousChannelSource`, `MultiChannelSource`, and
`EventChannelSource`. A continuous source exposes one channel's metadata and windowed
sample reads. A multi-channel source exposes the metadata of every channel through
`channels()` and yields one window from `iter_windows()`. A window is a `(rows, channels)`
array or a sequence with one block per channel.
`ContinuousChannelMetadata` declares the metadata that a continuous source and each
channel of a multi-channel source share. An event source exposes its metadata, its event
times, and the optional columns it provides. Its `columns()` method names them, and the
writer calls a column's reader only for a column named there. Every channel may also
define `provenance()` and `runs()`, which the protocols leave optional. `RunsSource`
declares `runs()` and `source_runs` reads it. A channel without it is one run. An event
source with `waveform_mean` may define `waveform_event_sample()`, which
`WaveformEventSampleSource` declares and `source_waveform_event_sample` reads. A source
without it places the event at sample 0.

Everything downstream depends on the protocols. An adapter for an input format lives in
its own package and implements them. The NWB adapter is
[timeseries-zarr-nwb](https://github.com/Pennsieve/timeseries-zarr-nwb). The writer
scales a voltage channel to microvolts and keeps any other unit, so every channel
carries the unit its group attribute names. For an event channel the scale applies to
`waveform_mean`. The writer is tested against the in-memory
sources in `tests/conftest.py`.

## Decision layer

`planning.py`, `sizing.py`, `counts.py`, `columns.py`, and `units.py` are pure
functions with no I/O. `planning.py` decides how many levels a continuous
channel gets, numbered from 1, and each level's bin count and `period_us`. The
width of level k is the product of the first k ratios of the channel's
decimation ladder, and the last ratio repeats. `sizing.py` decides the inner
chunk and outer shard shapes for one array in either layout. `channel_sizing`
adds a channel axis of length 1 to the sizing of one channel. `time_sizing`
sizes an array whose chunks span several channels. In the channel layout every
member of a level takes the row counts of its `minmax` array. In the time layout
each member sizes its own shard by its bytes.

`counts.py` plans the count levels of a dense event channel. Level 1 takes an integer
period from a ladder of `1000 * event_factor^j` microseconds, and each level
above it spans `event_factor` times the time. `event_factor` is
`event_decimation_factor` of `WriteOpts`, or `decimation_factor` when that is
unset. A count level takes one factor and never a ladder. Every count level
carries an `offset_us` that is a multiple of its period.
`columns.py` encodes the fixed-width `text` rows and the `channels` bitmask rows. An
event that names no channel gets a row of zero bytes.
`units.py` resolves the factor and stored unit of a channel. It matches `V`, `mV`, `uV`, and
`nV` exactly and the spelled-out names in any case.
`runs.py` holds `Run`, the span of samples that a source states, and `place_runs`, which
puts the runs of a channel on its sample grid. It picks the grid index of each run in exact
fractions and checks every bound of the table in binary64. It returns the offset,
the grid length, and the table of the `runs` array. The same module checks the table
and the NaN samples outside the runs. The reader checks the table on the first access of
`runs` and the samples outside the runs on each raw read.

Keeping these separate from the write path means the format's arithmetic is unit-testable
without touching a store.

## Numeric core

`fold.py` reduces one level to the next over disjoint blocks of rows.
`LevelFolder` takes one ratio per level. Level 1 folds the raw samples in blocks
of the first ratio, and each higher level folds the level below it in blocks of
its own ratio.
`Statistics` holds the minimum, maximum, mean, population variance, and count of the
finite samples of consecutive bins, as one float64 array each. A bin with no finite
sample has a count of 0 and NaN in the other four. `fold_raw` and
`fold_statistics` fold it on column views, and `Statistics.members` converts it to the
member arrays a level stores. A `LevelFolder` holds the state of one channel's pyramid.
It folds raw samples into every level as they arrive and emits one chunk of every member
each time a level fills `inner_len` rows. A level never holds more than one chunk of
pending rows. A level folds from the children
with a count above 0. See [the format spec](./spec.md#44-statistics) for the exact rules.

`streaming.py` reads a source in blocks and re-cuts block streams. The count levels of an
event channel use it.

## Write path

`write_continuous.py` writes continuous channels in one pass. A continuous group
is a root child named by the channel index of its first channel. It holds `raw`
with one column per channel, a `runs` array when the channels have two or more
runs, and level groups whose members have the same columns.
`write_continuous_channels` cuts the channels of a multi-channel source into
runs of consecutive channels that have the same rate, first sample time, grid
length, and runs table. Each run is a group, and a channel that differs from the
one before it starts a new group. A `ContinuousChannelSource` is a group of one,
and channels of two sources never share a group. A group of C channels takes C
channel indices, so the next group, or event channel, is named by the index
after its last channel.

A `ChannelWriter` holds the state of one channel, which is one column of its
group. Each block of samples is scaled to the stored unit, appended to its
column of `raw`, and folded into every level. Each chunk that the folder emits
goes to its column of the member array. Nothing is read back from the store. A
channel with several runs also gets the NaN samples of each pause, pushed
through the same path before the first sample of the next run. `_write_runs`
writes the `runs` array of a group once, through `zarr_io.write_region`, in
blocks of one shard of rows. The array is sized like the event columns, with an
inner chunk of `inner_len` rows. `write_var` decides only whether the `var`
member is stored, because every level folds from float64 statistics and the
variance stays exact on a channel with a large DC offset.

`write_continuous_channels` places the runs of each channel, builds the metadata
of every channel group, `raw` array, level group, and level member, and
`zarr_io.create_nodes` creates them all in one concurrent call.
`zarr_io.array_metadata` and `zarr_io.group_metadata` build the metadata, and a
test pins that they store the same `zarr.json` as `create_array` and
`create_group_with_attrs`. The writer then makes one pass over the windows of
the source. The loop gathers consecutive windows into a batch of
`WINDOW_BATCH_ROWS` rows or `WINDOW_BATCH_BYTES`, whichever comes first. Each
batch runs one job per channel on a pool of `WriteOpts.max_workers` threads, and
each job joins its channel's blocks and pushes them to the `ChannelWriter` of
the channel as one block. The loop transposes a `(rows, channels)` window once
into contiguous rows for each channel. It gathers the next batch while the jobs
run and waits for them before it dispatches the next. In the channel layout, a
window with fewer channels than threads also encodes the chunks of each job in
groups on the idle threads. `write_continuous_channel` builds the same nodes and
writer for one source and pushes blocks of one `raw` shard. In the channel
layout it encodes their chunks in groups on the pool. A channel is written by
one job at a time, so the bytes on disk do not depend on the thread count.

`WriteOpts.layout` sets how the arrays of a group chunk the channel axis. The
channel layout gives every chunk and shard one column. Each `ChannelWriter`
appends the chunks of its own column to the shards of that column through an
`ArrayWriter`. The time layout gives a chunk `channels_per_chunk` columns and
gives a shard every column, rounded up to a whole number of chunks.
`channels_per_chunk` defaults to the smaller of `CHANNELS_PER_CHUNK` and the
width of the group. A `raw` chunk holds `TIME_CHUNK_SECONDS` of samples unless
`inner_len` is set, and every other chunk holds `INNER_CHUNK_SAMPLES` rows.
`time_sizing` sets the rows of a shard so that its index stays within
`INDEX_TARGET_BYTES` and its data within `TARGET_SHARD_BYTES`. Inside a time
shard the chunks lie in slot order, then column order. A slot is the chunks that
span the same rows.

In the time layout the channels of a group write through one `TimeSlotWriter`
for each array. A `ColumnWriter` gives a `ChannelWriter` the `RowWriter`
interface over one column of it. The slot writer holds the rows of each column
until every column of a chunk holds a whole slot, then encodes the chunk in the
thread that completed it. It appends a slot to its shard when that slot and
every slot before it are encoded, so the bytes of a shard do not depend on the
order or the split of the pushes. A short last slot and the columns past the
last channel hold the fill value. One lock covers the slot state and the shard
append. The slot writers of a group finish after every channel has finished.

`shards.py` writes the shards of one array as its rows arrive. A `ChunkEncoder`
turns the rows of an inner chunk into little-endian bytes and compresses them
with a `ChunkCodec`. The codec is blosc with cname zstd or lz4, bitshuffle, an
automatic block size, and a typesize equal to the item size, or plain Zstd with
no frame checksum. `WriteOpts.compressor` picks it, and every array of a bundle
uses the one chain. A `ShardWriter` appends encoded chunks to a `ShardSink`,
then writes the shard index and its CRC-32C. An `ArrayWriter` cuts blocks of any
length into chunks and holds at most one partial chunk. In the channel layout
`_channel_writer` gives all the `ArrayWriter` objects of a channel one
`AppendBudget` of `CHANNEL_APPEND_BYTES`. Each shard sink then holds encoded
chunks and writes them in one append when the budget runs out or the shard
closes. The sink that holds the most is written first. The module imports
`numcodecs` and `google_crc32c` and never zarr, and its shards match the bytes
that zarr writes for the same array. `zarr_io.shard_layout` reads the layout and
the shard sinks of one column of an existing array from its metadata, and
`zarr_io.time_shard_layout` reads the layout of a time array. Both raise
`ValueError` for any codec chain other than the one `shards.py` encodes. zarr
creates the nodes of a continuous group and reads them back. It does not encode
a chunk of one. Every array declares the bytes codec with `endian` set to
`little`, and zarr omits the setting for a one-byte dtype.

`write_event.py` writes one event channel: the `events` array, each optional column the
source names, and the count levels of a dense channel. Event times are stored from the
reference time. The `waveform_mean` array is sized by its row width like `text`, and the
`count` array of a count level names its axes `time` and `label`. Every write covers a
whole shard. A narrower write makes the sharding
codec read the shard back, re-encode every inner chunk, and rewrite it. That costs about
10x the store traffic on a 16-chunk shard.

`zarr_io.py` is the only module that imports `zarr`. Other modules handle zarr groups
and arrays through the `ZarrGroup` and `ZarrArray` aliases.

`attrs.py` builds the attribute dicts. The format keeps them all under one `tsz` key.
`recording.py` writes `recording.json`, the one plain file that holds identity and
datetimes.

## Orchestration

`bundle.py` runs the whole job. It assigns each channel an index, counting
continuous channels first in source order and then event channels. A
multi-channel source takes one index for each channel. It finds the reference
time, the earlier of the session start and the first sample, and maps channel
ids to channel indices. Event channels use that map to name the channels they
apply to. It checks each channel's unit and provenance before it clears
`output_path`. It then writes each source, consolidates the metadata, and writes
`recording.json`.

A converter calls `write_bundle` with its sources, a `WriteOpts`, and an optional
`RecordingMeta`.

## Read path

`read_bundle.py` opens a bundle. `open_bundle` opens the root group through
`zarr_io.py`, which fetches the root `zarr.json` and `recording.json` in one
store call and never calls `zarr.open_group`. `parse_bundle` builds every
channel record from the consolidated metadata in the root `zarr.json`. A
continuous group parses from the JSON of that metadata, and an `ArrayHandle`
in `zarr_io.py` holds each of its arrays. A handle reports the shape and dtype
from the JSON and builds the zarr array on first use. `Bundle.root` builds a
root group that holds the continuous nodes on its first access.
`read_recording.py` parses `recording.json` into a `Recording`.

`read_continuous.py` and `read_event.py` each parse one kind of channel group
and hold the window reads of that kind. `parse_continuous_group` turns a
continuous group into one `ContinuousChannel` for each entry of `tsz.channels`.
Each channel records its group and its column. Its `raw` and level members are
`ChannelArray` objects over the arrays of the group, and the channels of a group
share one runs table. A rank-1 `raw` is a bundle from before continuous groups,
and the parser raises `ValueError` that names the rewrite. `windows.py` maps a
time window to a range of samples or bins in exact fractions and computes the
float64 time axis of a result. For a channel with a `runs` table it maps windows
and indices through the exact times of the runs. The parsers also read channel
and level numbers from group names through it. `attrs.py` parses the `tsz`
attributes beside its builders and applies the time bound `TIME_LIMIT_US`.
`read_continuous.py` checks the period of each level against the sample rate
within `LEVEL_PERIOD_TOLERANCE`. `columns.py` decodes the `text` and `channels`
rows.

`convert.py` turns read results into pandas and xarray objects. `extras.py`
imports each package when a conversion runs and raises `ImportError` naming the
extra when the package is missing. `stack.py` reads one window of several
continuous channels that share a grid into one array, with one `read_columns`
request for each run of consecutive columns of a group. `sources.py` wraps the
channels of an open bundle as writer sources for `write_bundle`, which then
rewrites the bundle or a subset of it. The kept channels of a group with two or
more kept channels form one `BundleGroupSource`, so a rewrite writes them as a
group again.

`read_rows` in `zarr_io.py` reads every raw, level, and event column array. An
array that holds the chain `shards.py` writes, which `read_layout` checks, reads
through `shard_read.py` and `read_plan.py`. `read_plan.py` turns a shard index
and a block of chunks into byte ranges. It joins chunks that touch, splits a
range above `RANGE_MAX_BYTES`, and lists the chunks the shard lacks.
`shard_read.py` parses the shard index and decodes one chunk with `numcodecs`
in whichever thread calls it. Neither module imports zarr. `store_read.py`
fetches the ranges. An `FsspecStore` reads with one call to its filesystem, a
`LocalStore` reads with `os.pread`, and any other store takes one gather of
`get`. `zarr_io.py` keeps the shard indexes of an open bundle in a cache of
`SHARD_INDEX_CACHE_BYTES`. A cold index read also fetches the indexes of the
nearest shards of the same array, up to `SHARD_INDEX_PREFETCH_BYTES`.
`close_store` drops the cache. An array with any other chain, the `runs` array,
and `read_int` read through zarr.

An array with a channel axis may have chunks and shards that split axis 1. A
shard index lists its chunks in slot-major order whatever order the chunks lie
in the shard object. `read_columns` reads a range of channels, and
`ChannelArray` reads one channel through `read_rows`. `fetch_rows` fetches the
shards of many reads. It takes every cold index in one store call and every
data range in a second.

`read_into` reads many requests into arrays the caller owns. It takes every
cold index in one store call. It then splits the data ranges into tasks of at
most `READ_BATCH_BYTES`. Each task fetches its ranges and decodes their chunks
into the arrays. The tasks run on the pool of `read_pool.py`, which has
`READ_WORKERS` threads. A read of one task has no other task beside it, so a
range of at least `SPLIT_DECODE_CHUNKS` chunks decodes in up to
`SPLIT_DECODE_GROUPS` groups at once. `read_rows` and `read_columns` read
through the same tasks, and `stack_channels` calls `read_into` with
`max_workers` as the number of tasks in flight.

## Validation

`validator.py` holds `validate_bundle`, which checks a bundle against sections
8.3 and 8.4 of the specification and returns a list of `Finding` records. It
reads each `zarr.json` and `recording.json` as plain JSON and reports every
violation it finds instead of raising on the first. It raises `ValueError` for a
store that cannot list its keys. It walks the sorted integer group names and
reports a group whose name is not the index that the widths of the groups before
it give. For a continuous group it checks the channel objects and passes the
channel count to the checks of each array. `validate_arrays.py` checks the
shape, dtype, fill value, chunk grid, and codec chain of one array, and reads
the shard indexes to find missing chunks. It accepts both layouts and a blosc
chain with a typesize equal to the item size. `validate_full.py` recomputes the
statistics from `raw`, the events, and the waveforms in blocks. It runs only
when `full` is set. `validate.py` is the entry point of `python -m
timeseries_zarr.validate`. It stays out of `__init__.py`.

`scripts/build_fixtures.py` writes the conformance fixtures into `conformance/`, with a
`manifest.json` that lists what each fixture exercises, the values a reader can assert,
and the findings that full validation reports. `make fixtures` runs it, and
Git tracks only the manifest and ignores the bundles. `tests/test_conformance.py` builds
the bundles in a temporary directory, checks that two runs write the same bytes, and
checks that the committed manifest is what the script writes.
