# Writing bundles

## Write options

`WriteOpts` fields:

| Field | Description | Default |
|---|---|---|
| `compressor` | compression of every chunk: `"blosc-zstd"`, `"blosc-lz4"`, or `"zstd"` | `"blosc-zstd"` |
| `blosc_level` | blosc compression level, 0 through 9 | 3 |
| `zstd_level` | Zstd compression level, used when `compressor` is `"zstd"` | 5 |
| `decimation_factor` | base ratio between the bin widths of consecutive levels, an integer of at least 2 | 4 |
| `continuous_decimation_factor` | an integer, or a sequence of integers that is a ladder, for continuous channels; `None` uses `decimation_factor` | `None` |
| `event_decimation_factor` | an integer of at least 2 for the count levels of event channels; `None` uses `decimation_factor` | `None` |
| `max_levels` | most levels; `None` is the most the factors allow, 15 at a factor of 4 | `None` |
| `min_bins` | fewest bins a level may hold | 1024 |
| `layout` | how a continuous group chunks its channels: `"channel"` or `"time"` | `"channel"` |
| `channels_per_chunk` | channels in one inner chunk of the time layout; the channel layout takes `None` or 1 | `None`, which is 8 or the channels of the group if fewer |
| `inner_len` | inner Zarr chunk length in rows; `None` gives 8192 rows, and 2 seconds of samples for `raw` in the time layout | `None` |
| `target_shard_bytes` | target outer shard size in bytes | 16 MiB |
| `write_var` | include per-bin variance | `False` |
| `voltage_policy` | `"convert"` or `"require_uv"` | `"convert"` |
| `max_workers` | threads that fold and encode the channels of a window | available CPUs |

Each factor field accepts any integer-like value, such as a numpy integer, and
stores a Python `int`. A `bool`, a float, a string, and an array raise
`TypeError`.

`max_levels=0` writes the raw samples and the event arrays with no levels or count
levels.
A positive `max_levels` caps continuous levels and count levels separately. It
must not exceed the larger of the two limits that the factors allow, and a
channel kind with a lower limit stops at that limit.

`max_workers` is 1 or more. `None` uses the CPUs that the process may run on: the CPU
affinity where the platform reports it, and `os.cpu_count()` elsewhere. The bytes written
do not depend on it.

`write_var=True` adds the `var` member to every level and costs no extra memory. The
writer folds every level from float64 statistics whatever the setting, so the variance
stays exact on a channel with a large DC offset.

The writer holds about 5.8 MiB per channel at the defaults, which write 15
levels, whatever the length of the recording. That is one partial chunk of `raw`
and, for each level, up to `inner_len` rows of float64 statistics, plus the
index of each open shard and up to 1 MiB of encoded chunks that wait to be
written. `max_levels=8` lowers the figure to about 3.6 MiB. The time layout
holds about 9.4 MiB per channel at the defaults and 2000 Hz, because each
channel holds the rows of up to two time slots of every array. A channel that
runs ahead of the other channels of its chunk also holds the rows of up to one
batch of windows until they catch up, which is up to 64 MiB for the group. A
pause holds the channels of a group to one piece of the pause, which is one
shard of `raw`, so its length adds no memory.
`timeseries_zarr.channel_writer_bytes(opts, rate_hz)` returns the estimate in
bytes for the levels that `opts` allows. The time layout needs `rate_hz` unless
`inner_len` is set, because the rows of a `raw` chunk follow the rate. A
`MultiChannelSource` also holds two batches of windows, the one that the writer
folds and the one that it gathers. The writer gathers consecutive windows until
they hold 262,144 rows of a channel or 64 MiB, so a batch holds at most 64 MiB
plus one window.

`voltage_policy="convert"` scales a voltage channel to microvolts and labels it `uV`.
A voltage unit is exactly `V`, `mV`, `uV`, or `nV`, which scale by `1e6`, `1e3`, `1`,
and `1e-3`, or one of the names `volts`, `millivolts`, `microvolts`, and `nanovolts` in
any case. `MV` and `Mv` are not voltage units. The policy applies to the `unit` of a
continuous channel, which scales `raw`, and to the `unit` of an event channel, which
scales `waveform_mean`. An event channel with no `unit` stays without one.
`"require_uv"` raises `ValueError` for a voltage channel in any other unit, including
`nV`, before `write_bundle` clears `output_path`.
`timeseries_zarr.UNIT_TO_UV` maps each voltage unit name to its factor to microvolts.
The writer keeps every other unit as given.

### Compression and layout

`compressor` sets the codec of every chunk of every array, `text` included. The
default, `"blosc-zstd"`, is blosc with the Zstandard codec and bit shuffle, at
the level that `blosc_level` gives. `"blosc-lz4"` uses the LZ4 codec in blosc.
It decodes faster and compresses less. `"zstd"` is plain Zstandard at
`zstd_level`, the chain of earlier releases. A reader opens all three. [Section
7.2](./spec.md#72-codecs) of the specification lists the chains that a reader
must accept.

`layout` sets how the arrays of a continuous group chunk the channel axis. The
[specification](./spec.md#74-chunk-shapes) states both layouts. In the channel
layout every chunk and shard holds one channel, so each channel has its own
shard files. In the time layout a chunk holds `channels_per_chunk` channels over
2 seconds of samples, and a shard holds every channel of the group, so one shard
file covers all of them for a span of time.

Choose the time layout when readers fetch every channel of a group, or a subset
of them, for a window of time. A window of all channels then takes one range
request for each shard it touches, where the channel layout takes one for each
channel. Choose the channel layout, the default, when readers fetch long spans
of single channels. A read of one channel in the time layout fetches and decodes
the chunks of the up to `channels_per_chunk` channels beside it, and the time
layout needs more writer memory. The values a reader returns do not depend on
the layout.

This example writes eight channels in the time layout. It uses a 1000 Hz rate,
so a `raw` chunk holds 2000 rows of 8 channels.

```python
from pathlib import Path

import numpy as np

from timeseries_zarr import WriteOpts, open_bundle, write_bundle

RATE_HZ = 1000.0
SAMPLES = 20_000
CHANNELS = 8


class Channel:
    unit = "uV"

    def __init__(self, index):
        self.id = f"ch-{index}"
        self.name = f"channel {index}"

    def rate_hz(self):
        return RATE_HZ

    def start_us(self):
        return 0

    def num_samples(self):
        return SAMPLES


class Stream:
    def __init__(self, data):
        self._data = data
        self._channels = [Channel(index) for index in range(CHANNELS)]

    def channels(self):
        return self._channels

    def iter_windows(self):
        yield self._data


rng = np.random.default_rng(0)
data = rng.normal(0.0, 50.0, size=(SAMPLES, CHANNELS)).astype(np.float32)

write_bundle(
    [Stream(data)],
    [],
    output_path=Path("time_layout.zarr"),
    opts=WriteOpts(layout="time", min_bins=4),
)

with open_bundle("time_layout.zarr") as bundle:
    first = bundle.continuous[0]
    print(first.raw.shape, first.raw[100:103])
```

The example prints the length of one channel, `(20000,)`, and three of its
samples.

### Decimation ladder

A continuous channel folds each level from the level below it, and the ratio can
differ from level to level. Set `continuous_decimation_factor` to a sequence of
ints to write such a ladder. Element 0 is the ratio of level 1 to the raw
samples, which is the number of samples in a bin of level 1. Each later element
is the ratio of a level to the level below it. The last element repeats for
every further level, so `(8, 4)` gives bins of 8, 32, 128, 512, 2048 samples,
and so on. An int is a ladder of one element, so `4` gives 4, 16, 64 samples,
the same as the default. Every ratio is at least 2, and the width of a level
stays below 2^32 samples.

`continuous_decimation_factor` is the only field that accepts a sequence.
`decimation_factor` and `event_decimation_factor` raise `TypeError` for one.
`event_decimation_factor` sets the ratio between the periods of the count levels
of event channels and leaves the continuous levels alone.
`continuous_decimation_factor` leaves the count levels alone. Each falls back to
`decimation_factor` when unset.

This example writes 2,000,000 samples at 1000 Hz with a ladder of `(8, 4)` and a
factor of 8 for count levels. The channel has four levels, because the writer
stops when the next level would hold fewer than `min_bins` bins. The example has
no event channel, so the event factor has no effect on it.

```python
from pathlib import Path

import numpy as np

from timeseries_zarr import WriteOpts, open_bundle, write_bundle


class NoiseChannel:
    id = "noise-0"
    name = "noise"
    unit = "uV"

    def __init__(self):
        rng = np.random.default_rng(0)
        self._samples = rng.normal(0.0, 50.0, size=2_000_000).astype(np.float32)

    def rate_hz(self):
        return 1000.0

    def start_us(self):
        return 0

    def num_samples(self):
        return self._samples.shape[0]

    def read_samples(self, start, stop):
        return self._samples[start:stop]


write_bundle(
    [NoiseChannel()],
    [],
    output_path=Path("ladder.zarr"),
    opts=WriteOpts(
        continuous_decimation_factor=(8, 4),
        event_decimation_factor=8,
    ),
)

with open_bundle("ladder.zarr") as bundle:
    channel = bundle.continuous[0]
    for number, level in channel.levels.items():
        print(number, level.samples_per_bin)
```

The example prints `1 8`, `2 32`, `3 128`, and `4 512`.

The writer applies one ladder to every continuous channel of a bundle, so a
level has the same width in samples on every channel that holds it.
`stack_channels` at a level of 1 or more needs channels whose level has the same
width in samples.

## Times

A source gives every time in microseconds since the Unix epoch. The writer stores each
time as an offset from the reference time, the earlier of the session start and the
first sample, so a time before it is negative. Every stored time, duration, interval
end, and channel offset must lie in the open interval (-2^53, 2^53) microseconds, and
an event channel must hold fewer than 2^32 events. `write_bundle` raises `ValueError`
for a value outside these bounds. It checks what it can before it clears
`output_path`, and it checks each event time and interval end as it writes the arrays.

An interval covers the half-open span `[time, time + duration)`. An event channel with
enough events also gets count levels. The `period_us` of a count level is an integer
and a multiple of at least 2 of the `period_us` of the level below it. Its `offset_us`
is a multiple of its `period_us`. A count level counts an interval in the bin of its
start only. The `count` array of a count level names its axes `time` and `label`.

## Recording metadata

A `RecordingMeta` passed to `write_bundle` as `recording` adds a
`recording.json` to the bundle. The file holds the `reference_time` as a
datetime, and the `subject`, `session`, and `source` details that you give.
`session_start_time` is the acquisition time. The writer stores it as
`session.start_time`, and it places no data. Pass `reference_time` to keep the t
= 0 of an existing bundle when you write it again.

`session_start_time` and `reference_time` must be timezone-aware `datetime`
values whose UTC offset is a whole number of minutes. Set `wall_clock=False`
when your times do not count from the Unix epoch, and leave `reference_time`
unset. `recording.json` then holds no `reference_time`. The [recording
metadata](./spec.md#66-recording-metadata) section of the specification lists
what the file can hold.

## Pauses and runs

A recording that pauses and resumes is a list of runs. A run is a span of samples one
sample period apart. A source states its runs by defining `runs()`, which returns
`Run(start_us, num_samples)` entries in time order. `start_us` is the time of the first
sample of the run in microseconds since the Unix epoch.

The first run starts at `start_us()` of the channel, and the run lengths total
`num_samples()`. A pause adds no sample to `num_samples()`, so `read_samples` and the
blocks of a `MultiChannelSource` hold recorded samples only. A source without `runs()`
is one run. A NaN sample inside a run is an ordinary gap, and the source delivers it.

The writer places each run on the sample grid of the channel and fills each pause with
NaN samples. It stores the runs in a `runs` array when the channel has two or more. The array takes
the inner chunk length `inner_len`, and the writer stores a long table in several
shards. The
[sample times](./spec.md#42-sample-times) section of the specification
defines the array and its rules. The `raw` array and every level cover the grid,
so `raw` is longer than `num_samples()` by the NaN samples of the pauses.

`write_bundle` raises `ValueError` before it clears `output_path` when the runs do not
fit. The message names the position of the channel. The causes are an empty list, a first
run that does not start at `start_us()`, run lengths that do not total `num_samples()`,
a run with no samples, runs out of time order, and a run that starts before the samples
of the previous run end. The last cause means samples arrive closer together than the
sample period.

The writer places a run at the grid sample nearest the time of its first sample, or at
the sample after the previous run ends when that is later. Three things have no
place in the format, and a source decides them before it states its runs.

- Jitter. A sample whose time deviates from the grid of its run has no place of its
  own. Choose a tolerance and keep a sample within it in its run. Beyond the
  tolerance, start a new run or reject the input.
- Drift. A sample clock slower or faster than `rate_hz` moves the samples of a run
  off its grid by an amount that grows with the run. A source that measures a uniform
  drift reports the measured rate as `rate_hz`. Split a run where the deviation
  reaches the tolerance, or reject the input.
- Rate changes. A channel has one `rate_hz`. Store a recording whose sample rate
  changes as one channel per rate, each with its own runs.

This example writes one channel of two runs at 256 Hz. The first run lasts 15 s. The
second run starts 5 s after it ends, plus 1 ms, which is off the sample grid.

```python
from pathlib import Path

import numpy as np

from timeseries_zarr import Run, WriteOpts, open_bundle, write_bundle

RATE_HZ = 256.0
FIRST_US = 1_700_000_000_000_000


class PausedChannel:
    id = "paused-0"
    name = "paused"
    unit = "uV"

    def __init__(self):
        rng = np.random.default_rng(0)
        self._samples = rng.normal(0.0, 50.0, size=7_680).astype(np.float32)
        self._runs = [
            Run(FIRST_US, 3_840),
            Run(FIRST_US + 15_000_000 + 5_000_000 + 1_000, 3_840),
        ]

    def rate_hz(self):
        return RATE_HZ

    def start_us(self):
        return FIRST_US

    def num_samples(self):
        return self._samples.shape[0]

    def runs(self):
        return self._runs

    def read_samples(self, start, stop):
        return self._samples[start:stop]


write_bundle(
    [PausedChannel()],
    [],
    output_path=Path("paused.zarr"),
    opts=WriteOpts(),
)

with open_bundle("paused.zarr") as bundle:
    channel = bundle.continuous[0]
    print(channel.num_samples)
    print(channel.runs)
```

## Multi-channel sources

A `ContinuousChannelSource` serves one channel, and `write_bundle` finishes a channel
before it starts the next. Some formats, such as EDF, store every channel in one
stream, so reading one channel's window decodes the bytes of every channel. Reading
such a format through one `ContinuousChannelSource` per channel decodes the whole
stream once per channel. A source that implements `MultiChannelSource` lets the writer
decode the stream once and fill every channel as it goes. Use `ContinuousChannelSource`
for a format that stores each channel in its own file.

A `MultiChannelSource` has two methods.

`channels()` returns the channels in channel order. Each channel implements
`ContinuousChannelMetadata`, which holds `id`, `name`, `unit`, `rate_hz()`,
`start_us()`, and `num_samples()`. A channel needs no `read_samples`. It may define
`provenance()` and `runs()`.

`iter_windows()` yields one window at a time, and the writer calls it once per write. The
writer reads the next windows while it writes the previous batch, so a source must not
overwrite the arrays of a window it has yielded.

A window is a `(rows, channels)` array, or a sequence with one rank-1 block per channel in
channel order. The columns of the array are the blocks, so `data[start:stop]` is a window.
The writer copies an array into channel-major order once, so each channel reads contiguous
rows. It casts each block to float32, so an int16 array works. The sequence form takes
strided column views, such as `list(data[start:stop].T)`. In the sequence form, the
blocks of one window may differ in length, and a block may be empty. A channel whose
samples end before the others gives an empty block in each later window. For each
channel, the blocks concatenate to its recorded samples, and their lengths total
`num_samples()`. A pause between runs is not a block.

Blocks may differ in length, so one source can hold channels of different sample rates.
A one-second EDF record, for example, holds 256 samples of an EEG channel beside 1 sample
of an SpO2 channel.

Before it clears or writes anything, `write_bundle` checks that every entry of `continuous`
implements `ContinuousChannelSource` or `MultiChannelSource`, that every channel of a
`MultiChannelSource` implements `ContinuousChannelMetadata`, and that every entry of
`events` implements `EventChannelSource`. A source with a member missing raises
`ValueError` with the list position and the missing member names.

This example writes four channels of one 256 Hz stream in windows of 4096 rows:

```python
from pathlib import Path

import numpy as np

from timeseries_zarr import WriteOpts, write_bundle

RATE_HZ = 256.0
WINDOW_ROWS = 4096


class Channel:
    unit = "uV"

    def __init__(self, index, num_samples):
        self.id = f"eeg-{index}"
        self.name = f"EEG {index}"
        self._num_samples = num_samples

    def rate_hz(self):
        return RATE_HZ

    def start_us(self):
        return 0

    def num_samples(self):
        return self._num_samples


class Stream:
    def __init__(self, data):
        self._data = data
        self._channels = [
            Channel(index, data.shape[0]) for index in range(data.shape[1])
        ]

    def channels(self):
        return self._channels

    def iter_windows(self):
        for start in range(0, self._data.shape[0], WINDOW_ROWS):
            yield self._data[start : start + WINDOW_ROWS]


rng = np.random.default_rng(0)
data = rng.normal(0.0, 50.0, size=(100_000, 4)).astype(np.float32)

write_bundle(
    [Stream(data)],
    [],
    output_path=Path("stream.zarr"),
    opts=WriteOpts(),
)
```

Each channel has a channel index. Indices count up from 0 through the continuous
sources in list order and then the event sources. A multi-channel source takes
one index for each channel, in channel order. A list of one single-channel
source and one three-channel source, with one event source, uses the indices 0
through 3 for the continuous channels and the index 4 for the event channel. An
event source names the channels of each event by id, and the writer sets the bit
of each channel index in the `channels` column. An event that names no channel
gets a row of zero bytes, which means it applies to no channel.

While it sweeps, the writer holds `channel_writer_bytes(opts, rate_hz)` for each
channel, plus two batches of windows. At the defaults in the channel layout, 256
channels hold about 1.4 GiB of channel state, and the time layout at 2000 Hz
holds about 2.4 GiB. Each shard file is written once, as its chunks complete,
and nothing is read back.

The writer raises `ValueError` when a source breaks the window contract in one of three
ways:

- A window does not hold one block for each channel, or one column for each channel in the
  array form. The message gives the window index and both counts.
- A block is not rank 1. The message names the channel.
- The blocks of a channel do not total its `num_samples()`. The message names the
  channel and gives both counts.

Each error comes before the writer folds any level. A failed write leaves a partial
bundle that a reader rejects.

### Channel groups

The writer stores consecutive channels of one source that have the same rate,
first sample time, number of samples, and runs as one continuous group. The
group holds one `raw` array with a column for each channel and is named by the
index of its first channel. A channel that differs from the one before it starts
a new group, so a source with channels at two rates writes two groups. A group
of C channels uses C indices, and the group or event channel after it is named
by the index after its last channel. A single-channel source is a group of one,
and channels of two sources never share a group. The stream example above writes
one group named `0` with four columns.

## De-identifying a bundle

Identity can sit in two places of a bundle: `recording.json` and the `text` column of
an event channel. The [privacy considerations](./spec.md#10-privacy-considerations)
section of the specification states the rule, and the producer is responsible for
keeping identity out of `name`, `id`, and `provenance`.

To remove the structured identity and every datetime, delete `recording.json`. No
other object changes, and a reader opens the bundle without it. To shift the dates
instead, edit `reference_time` and `session.start_time` in `recording.json` by the
same amount. Every other time in the bundle is relative to `reference_time`.

To redact free text, rewrite the bundle. `bundle_sources` reads every channel of a
bundle as sources for `write_bundle`; wrap the event sources so that `read_text`
returns the redacted texts, and write to a new path. The `text` array is compressed
like every other array, so editing the stored object in place is not an option.
Object storage keeps earlier versions of an object when versioning is on, and caches
keep copies, so check what the store retains after a rewrite.
