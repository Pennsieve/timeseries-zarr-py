"""Reads of a bundle in the time layout equal reads in the channel layout."""

import dataclasses

import numpy as np
import pytest
from zarr.abc.store import RangeByteRequest, SuffixByteRequest

from tests.conftest import (
    ArrayContinuousSource,
    ArrayMultiChannelSource,
    RunsContinuousSource,
)
from timeseries_zarr import open_bundle, zarr_io
from timeseries_zarr.bundle import write_bundle
from timeseries_zarr.types import WriteOpts

_GROUP_CHANNELS = 10
_RUNS_CHANNEL = _GROUP_CHANNELS
_ALL = list(range(_GROUP_CHANNELS))
_OPTS = WriteOpts(
    min_bins=2,
    max_levels=3,
    inner_len=64,
    target_shard_bytes=16384,
    write_var=True,
)
_WINDOWS = [
    (None, None),
    (50_000, 400_000),
    (130_000, 190_000),
    (590_000, None),
]


def _series(seed):
    rng = np.random.default_rng(seed)
    samples = (5000.0 + 8.0 * rng.standard_normal(600)).astype(np.float32)
    samples[7] = np.nan
    samples[100:140] = np.nan
    samples[300] = np.inf
    return samples


def _sources():
    group = ArrayMultiChannelSource(
        [
            ArrayContinuousSource(
                _series(index),
                id=f"c{index}",
                name=f"name {index}",
                rate_hz=1000.0,
            )
            for index in range(_GROUP_CHANNELS)
        ],
        window_rows=37,
    )
    runs = RunsContinuousSource(
        [(0, _series(50)[:300]), (400_300, _series(51)[:200])],
        id="runs",
        name="runs",
        rate_hz=1000.0,
    )
    return [group, runs]


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """Return the bundle of one source in each layout, opened for reading."""
    root = tmp_path_factory.mktemp("layouts")
    opened = {}
    for layout in ("channel", "time"):
        path = root / layout
        opts = dataclasses.replace(_OPTS, layout=layout)
        write_bundle(_sources(), [], output_path=path, opts=opts)
        opened[layout] = open_bundle(path)
    yield opened
    for bundle in opened.values():
        bundle.close()


def _assert_same_fields(actual, expected):
    for field in dataclasses.fields(expected):
        got, want = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(want, np.ndarray):
            assert got.dtype == want.dtype, field.name
            np.testing.assert_array_equal(got, want, err_msg=field.name)
        else:
            assert got == want, field.name


def test_the_layouts_chunk_the_raw_array_differently(bundles):
    channel = bundles["channel"].continuous[0].raw.array
    time = bundles["time"].continuous[0].raw.array
    assert channel.chunks == (64, 1)
    assert time.chunks == (64, 8)
    assert time.shards == (256, 16)
    assert channel.shape == time.shape == (600, _GROUP_CHANNELS)


@pytest.mark.parametrize("index", [0, 3, 9, _RUNS_CHANNEL])
@pytest.mark.parametrize("level", [0, 1, 2, 3])
@pytest.mark.parametrize(("start_us", "end_us"), _WINDOWS)
def test_read_returns_the_same_values_in_both_layouts(
    bundles, index, level, start_us, end_us
):
    expected = (
        bundles["channel"].continuous[index].read(start_us, end_us, level=level)
    )
    actual = (
        bundles["time"].continuous[index].read(start_us, end_us, level=level)
    )
    _assert_same_fields(actual, expected)


@pytest.mark.parametrize("members", [["mean"], ["count", "var"]])
def test_read_of_chosen_members_matches_in_both_layouts(bundles, members):
    expected = bundles["channel"].continuous[9].read(level=2, members=members)
    actual = bundles["time"].continuous[9].read(level=2, members=members)
    _assert_same_fields(actual, expected)


@pytest.mark.parametrize("index", [0, 9, _RUNS_CHANNEL])
@pytest.mark.parametrize("level", [None, 0, 1])
@pytest.mark.parametrize("gap_us", [0, 5000])
def test_spans_match_in_both_layouts(bundles, index, level, gap_us):
    expected = (
        bundles["channel"].continuous[index].spans(level=level, gap_us=gap_us)
    )
    actual = bundles["time"].continuous[index].spans(level=level, gap_us=gap_us)
    assert actual == expected


@pytest.mark.parametrize(("start_us", "end_us"), _WINDOWS)
def test_level_for_matches_in_both_layouts(bundles, start_us, end_us):
    expected = (
        bundles["channel"].continuous[2].level_for(start_us, end_us, bins=20)
    )
    actual = bundles["time"].continuous[2].level_for(start_us, end_us, bins=20)
    assert actual == expected


_STACK_OPTIONS = [
    {},
    {"level": 1, "member": "min"},
    {"level": 1, "member": "mean"},
    {"level": 2, "member": "count"},
    {"level": 3, "member": "max"},
]


@pytest.mark.parametrize("max_workers", [1, 4])
@pytest.mark.parametrize("options", _STACK_OPTIONS)
@pytest.mark.parametrize("indices", [_ALL, [1, 4, 9], [3], [9, 0, 8]])
@pytest.mark.parametrize(("start_us", "end_us"), _WINDOWS)
def test_stack_returns_the_same_values_in_both_layouts(
    bundles, indices, options, max_workers, start_us, end_us
):
    expected = bundles["channel"].stack(
        indices, start_us, end_us, **options, max_workers=max_workers
    )
    actual = bundles["time"].stack(
        indices, start_us, end_us, **options, max_workers=max_workers
    )
    _assert_same_fields(actual, expected)


def _count_data_requests(monkeypatch):
    """Return a list that gets one entry for each request of array data."""
    requests = []
    real = zarr_io.get_objects

    def counting(batch):
        for path, byte_range in batch:
            if isinstance(byte_range, SuffixByteRequest):
                continue
            if path.path.endswith(".json"):
                continue
            requests.append(byte_range)
        return real(batch)

    monkeypatch.setattr(zarr_io, "get_objects", counting)
    return requests


def test_a_short_read_of_all_channels_sends_one_request_in_the_time_layout(
    bundles, monkeypatch
):
    time = bundles["time"]
    zarr_io._SHARD_INDEXES.evict_store(time.root.store)
    requests = _count_data_requests(monkeypatch)
    time.stack(_ALL, 0, 60_000)
    assert len(requests) == 1
    assert isinstance(requests[0], RangeByteRequest)


def test_a_short_read_of_all_channels_sends_a_request_per_channel(
    bundles, monkeypatch
):
    channel = bundles["channel"]
    zarr_io._SHARD_INDEXES.evict_store(channel.root.store)
    requests = _count_data_requests(monkeypatch)
    channel.stack(_ALL, 0, 60_000)
    assert len(requests) == _GROUP_CHANNELS
