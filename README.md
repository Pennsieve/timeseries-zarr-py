# timeseries-zarr-py

Python library that reads and writes Zarr bundles of neurophysiology time
series. It is a reference writer and reader for the
[TS-Zarr specification][spec].

## Installation

Requires Python 3.12 or later, `zarr>=3.2.1`, and `numpy`.

```bash
pip install timeseries-zarr
```

## Usage

### Writing

`write_bundle` reads channel sources, computes per-bin statistics for a ladder
of levels of time resolution, and writes the bundle to disk.

A source implements `ContinuousChannelSource` or `EventChannelSource`, which
[`timeseries_zarr.protocols`][protocols] defines. A source that decodes every
channel from one stream, such as an EDF file, implements
[`MultiChannelSource`][multi] instead and yields one window of every channel.

This example writes a minute of a 10 Hz sine sampled at 1000 Hz:

```python
from pathlib import Path

import numpy as np

from timeseries_zarr import WriteOpts, write_bundle


class SineSource:
    id = "sine-0"
    name = "sine"
    unit = "uV"

    def __init__(self):
        t = np.arange(60_000) / 1000.0
        self._samples = (100.0 * np.sin(2 * np.pi * 10 * t)).astype(np.float32)

    def rate_hz(self):
        return 1000.0

    def start_us(self):
        return 0

    def num_samples(self):
        return self._samples.shape[0]

    def read_samples(self, start, stop):
        return self._samples[start:stop]


write_bundle(
    [SineSource()], [], output_path=Path("sine.zarr"), opts=WriteOpts()
)
```

Sources give times in microseconds since the Unix epoch. The writer stores each
time as an offset from the reference time, the earlier of the session start you
declare and the first sample, so a time before it is negative. A unit of `V`,
`mV`, `uV`, or `nV` is stored as microvolts under the unit `uV`.

Consecutive channels of one `MultiChannelSource` that share a rate, first
sample time, length, and runs form a continuous group. A group stores its
samples in one `raw` array of shape `(samples, channels)`. Every array is
compressed with blosc, using the Zstandard codec, bit shuffle, and level 3,
unless `WriteOpts(compressor=...)` names another codec.
`WriteOpts(layout="time")` puts 8 channels in each chunk and every channel of a
group in each shard, which suits reads of many channels over one window. The
default, `layout="channel"`, suits long reads of single channels.

[Write options][options], [pauses and runs][runs], and
[recording metadata][recording] cover the rest of what a source and a
`WriteOpts` can state.

### Reading

```python
from timeseries_zarr import open_bundle

with open_bundle("sine.zarr") as bundle:
    channel = bundle.continuous[0]
    print(channel.name, channel.unit, channel.rate_hz, channel.num_samples)
    samples = channel.read(0, 2_000_000)
    print(samples.time_s[:3], samples.values[:3])
    level = channel.level_for(0, 60_000_000, bins=2000)
    bins = channel.read(0, 60_000_000, level=level)
    print(level, len(bins), bins.min[:3], bins.max[:3])
```

The `start_us` and `end_us` arguments are integer microseconds from the
reference time. `channel.raw[1000:2000]` returns the samples of one channel
from the `raw` array of its group. `open_bundle` raises `ValueError` for a
bundle from before continuous groups, which has a one-axis `raw`. Write such a
bundle again from its source.

[Reading bundles][reading] covers windows, levels, groups, event channels,
stacking, remote stores, and rewriting. The `pandas`, `xarray`, and `remote`
extras add dataframe, xarray, and remote URL support.

### Validating

`validate_bundle` returns one `Finding` for each violation of the
specification, and `full=True` also recomputes the statistics from the samples.
The command line exits with status 1 when it finds any:

```bash
python -m timeseries_zarr.validate sine.zarr --full
```

## Development

`make venv` creates the virtualenv, and `make check` runs ruff, mypy, and
pytest. `conformance/manifest.json` lists the values a reader can assert and
the findings a validator reports for small test bundles in both layouts, which
`make fixtures` writes. [Releasing][releasing] describes how to publish.

## Related projects

[timeseries-zarr-nwb][nwb] converts NWB recordings to TS-Zarr bundles with this
library. [`@pennsieve/timeseries-zarr-reader`][ts-reader] is a TypeScript
reader for TS-Zarr bundles.

## License

Apache-2.0. See [LICENSE][license].

[spec]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/spec.md
[protocols]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/timeseries_zarr/protocols.py
[multi]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/writing.md#multi-channel-sources
[options]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/writing.md#write-options
[runs]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/writing.md#pauses-and-runs
[recording]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/writing.md#recording-metadata
[reading]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/reading.md
[releasing]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/docs/releasing.md
[nwb]: https://github.com/Pennsieve/timeseries-zarr-nwb
[ts-reader]: https://github.com/Pennsieve/timeseries-zarr-reader
[license]: https://github.com/Pennsieve/timeseries-zarr-py/blob/main/LICENSE
