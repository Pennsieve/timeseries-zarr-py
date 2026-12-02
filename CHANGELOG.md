# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

Writes TS-Zarr 1.0 bundles from continuous and event channel sources, and
reads them, with extras for pandas, xarray, and remote stores. Requires zarr
3.2.1 or later.

### Format

Channels that share a sample grid are the columns of one continuous channel
group. The `raw` array of a group has shape `(samples, channels)`, and each
level member has one column per channel. The group attribute `channels` lists
the name, unit, id, and provenance of each column. A root child is named by the
index of the first channel of the group, and the next child is named by that
index plus the channel count of the group.

The writer starts a new group when the sample rate, offset, length, or runs
table of a channel differs from the group before it. A `MultiChannelSource`
whose channels share a grid is one group.

A reader rejects a rank-1 `raw` with an error that says to write the bundle
again from its source. A bundle written by an earlier release is not readable.

The default compression of every array is blosc with the zstd compressor,
bitshuffle, and level 3. Plain zstd stays valid. `WriteOpts.compressor` takes
`"blosc-zstd"` (the default), `"blosc-lz4"`, or `"zstd"`, and
`WriteOpts.blosc_level` sets the blosc level.

`WriteOpts.zstd_level` now applies only with `compressor="zstd"`. A caller that
sets `zstd_level` writes blosc unless it also sets `compressor="zstd"`.

`WriteOpts.layout` picks how a group chunks the channel axis. The `"channel"`
layout (the default) stores one channel in each chunk, as before. The `"time"`
layout stores a time slot of `channels_per_chunk` channels in each chunk. That
is 8 channels by default, or every channel of a smaller group, and 2 s of
samples. A read of every channel over a short window fetches one byte range
for each shard that the window touches. `WriteOpts.inner_len` now
defaults to `None`, which means 8192 rows in the channel layout and 2 s of
samples in the time layout.

`timeseries_zarr.channel_writer_bytes(opts, rate_hz=None)` takes the sample
rate. It needs the rate for the time layout when `inner_len` is `None`.

### Writing

Writes every channel of a `MultiChannelSource` in one pass over its windows.
A window may be a `(rows, channels)` array, which the writer transposes once.

Writes each continuous channel in one pass. The writer folds every level while
the samples are in memory, encodes each shard as its chunks complete, and reads
nothing back from the store. The memory of a channel does not grow with the
shard size, and `write_var` does not change the memory or the algorithm. The
stored `minmax` and `count` match the earlier writer. Without `write_var`,
`mean` matches it to float32 rounding.

The writer gathers consecutive windows into batches of up to 262,144 rows of a
channel or 64 MiB and folds each batch in one call per channel. It holds up to
1 MiB of encoded chunks per channel and appends them to their shard files in
batches.

`WriteOpts.max_workers` sets the threads that fold and encode the channels of a
window. It defaults to the CPUs available to the process. The writer reads the
next window while the threads write the previous one, so a source must not
overwrite the arrays of a window it has yielded. A bundle is byte-identical at
any thread count.

`bundle_sources` returns a source for each group that a rewrite keeps, so a
rewrite preserves groups, and it can change the layout or the compressor.

### Reading

`ContinuousChannel.raw` and the level members are `ChannelArray` objects, one
column of an array. `ContinuousChannel` has `group` and `column`. The array of
a group is shared by its channels.

`ContinuousChannel.read` takes `members`, the level members to read. A read
with `members=()` holds `min` and `max` alone.

The reader reads shards without zarr's sharding codec. It decodes zstd and
blosc chunks with `numcodecs`, which releases the GIL, so the reader adds no
dependency. A process that holds a bundle open across a rewrite reads stale
indexes.

A read fetches the index of a shard once and keeps it in memory. It plans
the byte ranges of the chunks it needs from the index and merges ranges that
touch. A cold read also fetches the indexes of the neighboring shards, up to
512 KiB for each array. Each round of a read is one call to the store, and
`Bundle.stack` fetches the shards of every channel in one call.

Chunks decode on a shared pool of 32 threads straight into the array that a
read returns. `Bundle.stack` and `stack_channels` read each run of consecutive
columns of a group as one block, and take `max_workers`, the tasks in flight.

`open_bundle` reads the root metadata and `recording.json` in one request and
no longer opens each array. It parses the metadata of a continuous group from
the root `zarr.json` without zarr, and builds the zarr array of a continuous
channel on its first read. `Level` objects of a channel build on first access.
`Bundle.root` holds every node, and its first access parses the continuous
groups through zarr. `ContinuousChannel.runs_array` and `Bundle.root` are
read-only properties and no longer constructor fields, so passing either as a
keyword or to `dataclasses.replace` raises `TypeError`.
