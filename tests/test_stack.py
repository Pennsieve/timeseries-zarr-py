import dataclasses
import re
import sys
import threading
import time

import numpy as np
import pytest
from zarr.abc.store import SuffixByteRequest

from tests.conftest import (
    ODD_OFFSET_US,
    SECOND_SEED,
    _level_statistics,
    _odd_signal,
    group_samples,
    write_group_bundle,
    write_pair_bundle,
)
from tests.test_read_continuous import _hand_build, _hand_nodes
from timeseries_zarr import read_pool, stack, zarr_io
from timeseries_zarr.convert import CHANNEL_DIMENSION, TIME_COLUMN
from timeseries_zarr.extras import missing_extra_message
from timeseries_zarr.read_bundle import open_bundle
from timeseries_zarr.read_continuous import parse_continuous_group
from timeseries_zarr.stack import Stack, check_shared_grid, stack_channels
from timeseries_zarr.zarr_io import descendants

_RAW_PERIOD_US = 1953.125
_LEVEL_1_PERIOD_US = 7812.5
_PAIR_LEVEL_1_BINS = (1024, 750)


@pytest.fixture(scope="module")
def odd(odd_bundle):
    return open_bundle(odd_bundle)


@pytest.fixture(scope="module")
def mixed(mixed_bundle):
    return open_bundle(mixed_bundle)


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Open the pair bundle of tests/conftest.py."""
    path = tmp_path_factory.mktemp("pair") / "bundle"
    return open_bundle(write_pair_bundle(path))


@pytest.fixture
def pd():
    return pytest.importorskip("pandas")


@pytest.fixture
def xr():
    return pytest.importorskip("xarray")


def _padded(values, length, fill):
    """Return values followed by fill up to length entries."""
    row = np.full(length, fill, dtype=values.dtype)
    row[: values.shape[0]] = values
    return row


def _stack(units=("uV", "uV")):
    return Stack(
        indices=(0, 3),
        names=("LA1", "LA2"),
        units=units,
        level=2,
        member="mean",
        offset_us=500,
        first=4,
        rate_hz=512.0,
        samples_per_bin=16,
        values=np.array([[1.0, 2.0, 3.0], [4.0, np.nan, 6.0]], np.float32),
    )


def test_raw_stack_pads_the_shorter_channel_with_nan(odd):
    stack = odd.stack([0, 2])
    short = odd.continuous[0].raw[:]
    full = odd.continuous[2].raw[:]
    assert stack.values.shape == (2, 3000)
    assert stack.values.dtype == np.float32
    np.testing.assert_array_equal(stack.values[0], _padded(short, 3000, np.nan))
    np.testing.assert_array_equal(stack.values[1], full)
    assert stack.first == 0
    assert stack.offset_us == 0
    assert stack.period_us == _RAW_PERIOD_US


def test_raw_stack_records_level_0_and_member_none(odd):
    stack = odd.stack([0, 2], member="count")
    assert (stack.level, stack.member) == (0, None)
    assert np.isnan(stack.values[0, 1001:]).all()


@pytest.mark.parametrize("member", [None, "median"])
def test_raw_stack_ignores_member(odd, member):
    channels = [odd.continuous[0], odd.continuous[2]]
    stack = stack_channels(channels, None, None, member=member)
    _assert_same_stack(stack, odd.stack([0, 2]))
    assert stack.member is None


def test_stack_holds_the_indices_names_and_units_in_the_order_given(odd):
    stack = odd.stack([2, 0])
    assert stack.indices == (2, 0)
    assert stack.names == ("full", "short")
    assert stack.units == ("uV", "uV")
    np.testing.assert_array_equal(stack.values[0], odd.continuous[2].raw[:])


def test_stack_starts_every_row_at_the_window_on_the_shared_grid(odd):
    stack = odd.stack([0, 2], 1_900_000, 2_100_000)
    assert stack.first == 972
    assert len(stack) == 104
    short = odd.continuous[0].raw[972:1001]
    np.testing.assert_array_equal(stack.values[0], _padded(short, 104, np.nan))
    np.testing.assert_array_equal(
        stack.values[1], odd.continuous[2].raw[972:1076]
    )


def test_stack_fills_the_row_of_a_channel_that_ends_before_the_window(odd):
    stack = odd.stack([0, 2], 2_000_000, 3_000_000)
    assert stack.first == 1024
    assert stack.values.shape == (2, 512)
    assert np.isnan(stack.values[0]).all()
    np.testing.assert_array_equal(
        stack.values[1], odd.continuous[2].raw[1024:1536]
    )


def test_stack_after_every_channel_is_empty_at_the_longest_end(odd):
    stack = odd.stack([0, 2], 10_000_000, 11_000_000)
    assert stack.first == 3000
    assert stack.values.shape == (2, 0)
    assert stack.time_us.shape == (0,)


def test_stack_before_a_channel_is_empty(odd):
    stack = odd.stack([5], 0, ODD_OFFSET_US)
    assert (stack.first, len(stack)) == (0, 0)
    assert stack.offset_us == ODD_OFFSET_US


def test_stack_of_a_channel_without_samples_is_empty(odd):
    stack = odd.stack([7])
    assert stack.values.shape == (1, 0)
    assert stack.values.dtype == np.float32


def test_level_1_mean_stack_holds_the_mean_of_each_bin(odd):
    stack = odd.stack([2], level=1)
    bins = odd.continuous[2].read(level=1)
    assert (stack.level, stack.member) == (1, "mean")
    assert stack.period_us == _LEVEL_1_PERIOD_US
    np.testing.assert_array_equal(stack.values[0], bins.mean)


@pytest.mark.parametrize(("member", "column"), [("min", 0), ("max", 1)])
def test_level_1_envelope_stack_pads_the_shorter_channel_with_nan(
    odd, member, column
):
    stack = odd.stack([0, 2], level=1, member=member)
    short = odd.continuous[0].levels[1].minmax[:][:, column]
    full = odd.continuous[2].levels[1].minmax[:][:, column]
    assert stack.values.shape == (2, 750)
    np.testing.assert_array_equal(stack.values[0], _padded(short, 750, np.nan))
    np.testing.assert_array_equal(stack.values[1], full)


def test_level_2_count_stack_holds_the_count_of_each_bin(odd):
    stack = odd.stack([0], level=2, member="count")
    np.testing.assert_array_equal(
        stack.values[0], odd.continuous[0].levels[2].count[:]
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_count_stack_pads_the_shorter_channel_with_zero(pair):
    stack = pair.stack([0, 1], level=1, member="count")
    longer, shorter = _PAIR_LEVEL_1_BINS
    assert stack.values.shape == (2, longer)
    assert stack.values.dtype == np.uint32
    np.testing.assert_array_equal(
        stack.values[0], pair.continuous[0].levels[1].count[:]
    )
    np.testing.assert_array_equal(
        stack.values[1],
        _padded(pair.continuous[1].levels[1].count[:], longer, 0),
    )
    assert (stack.values[1, shorter:] == 0).all()


def test_mean_stack_pads_the_shorter_channel_with_nan(pair):
    stack = pair.stack([0, 1], level=1)
    longer, shorter = _PAIR_LEVEL_1_BINS
    np.testing.assert_array_equal(
        stack.values[1, :shorter], pair.continuous[1].levels[1].mean[:]
    )
    assert np.isnan(stack.values[1, shorter:]).all()
    assert stack.values.shape == (2, longer)


def test_time_us_at_512_hz_is_exactly_each_index_times_1953_125(odd):
    stack = odd.stack([0, 2])
    np.testing.assert_array_equal(
        stack.time_us, np.arange(3000, dtype=np.float64) * _RAW_PERIOD_US
    )
    np.testing.assert_array_equal(stack.time_s, stack.time_us / 1e6)


def test_time_us_counts_from_first_and_offset_us(odd):
    stack = odd.stack([5], 3_000_000, 3_100_000)
    expected = ODD_OFFSET_US + (stack.first + np.arange(len(stack))) * (
        _RAW_PERIOD_US
    )
    assert stack.first == 512
    np.testing.assert_array_equal(stack.time_us, expected)


def test_time_us_at_30_khz_follows_the_evaluation_order_of_the_spec():
    stack = Stack(
        indices=(0,),
        names=("LA1",),
        units=("uV",),
        level=0,
        member=None,
        offset_us=123,
        first=7,
        rate_hz=30_000.0,
        samples_per_bin=1,
        values=np.zeros((1, 1000), np.float32),
    )
    expected = [123 + (i * 1e6) / 30_000.0 for i in range(7, 1007)]
    assert stack.time_us.tolist() == expected
    np.testing.assert_array_equal(stack.time_s, stack.time_us / 1e6)


def test_time_us_of_a_level_starts_each_entry_at_its_first_sample():
    stack = Stack(
        indices=(0,),
        names=("LA1",),
        units=("uV",),
        level=2,
        member="mean",
        offset_us=-40,
        first=3,
        rate_hz=24414.0625,
        samples_per_bin=16,
        values=np.zeros((1, 1000), np.float32),
    )
    expected = [-40 + ((16 * i) * 1e6) / 24414.0625 for i in range(3, 1003)]
    assert stack.time_us.tolist() == expected


def test_period_us_is_the_duration_of_one_entry():
    raw = dataclasses.replace(_stack(), level=0, member=None, samples_per_bin=1)
    assert raw.period_us == 1953.125
    assert _stack().period_us == 31250.0


def test_columns_hold_time_us_then_one_row_per_decimal_index(odd):
    stack = odd.stack([2, 0], 0, 10_000)
    columns = stack.columns()
    assert list(columns) == [TIME_COLUMN, "2", "0"]
    np.testing.assert_array_equal(columns[TIME_COLUMN], stack.time_us)
    np.testing.assert_array_equal(columns["2"], stack.values[0])
    np.testing.assert_array_equal(columns["0"], stack.values[1])


def test_stack_rejects_channels_of_different_rates(mixed):
    message = (
        "channel 1 has rate_hz 512.0 and channel 0 has 256.0; stack needs "
        "channels that share rate_hz, offset_us, and level 2"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        mixed.stack([0, 1], level=2)


def _hand_channel(index, widths):
    """Return a 512 Hz channel whose levels fold widths samples per bin."""
    channel = _hand_build(_hand_nodes(widths=widths))["0"]
    groups, arrays = descendants(channel)
    attributes = {path: dict(group.attrs) for path, group in groups.items()}
    (parsed,) = parse_continuous_group(index, channel.attrs, attributes, arrays)
    return parsed


def test_stack_rejects_channels_whose_level_widths_differ():
    channels = [_hand_channel(0, [4, 16]), _hand_channel(1, [16, 64])]
    message = (
        "level 1 of channel 1 holds 16 samples per bin and channel 0 holds "
        "4; stack needs channels whose level has the same width in samples"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        check_shared_grid(channels, 1, "min")
    with pytest.raises(ValueError, match=re.escape(message)):
        stack_channels(channels, None, None, level=1, member="min")


def test_stack_accepts_channels_whose_level_widths_match():
    channels = [_hand_channel(0, [4, 16]), _hand_channel(1, [4, 16])]
    assert check_shared_grid(channels, 1, "min") is None
    assert check_shared_grid(channels, 2, "min") is None


def test_stack_compares_the_widths_of_the_level_it_reads():
    channels = [_hand_channel(0, [4, 16]), _hand_channel(1, [4, 64])]
    assert check_shared_grid(channels, 1, "min") is None
    with pytest.raises(ValueError, match="level 2 of channel 1 holds 64"):
        check_shared_grid(channels, 2, "min")


def test_stack_rejects_channels_of_different_offsets(odd):
    message = (
        "channel 5 has offset_us 2000000 and channel 0 has 0; stack needs "
        "channels that share rate_hz and offset_us"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([0, 5])


def test_stack_rejects_a_channel_without_the_level(odd):
    message = (
        "channel 2 has no level 2; stack needs a level that every channel holds"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([0, 2], level=2, member="count")


def test_stack_rejects_a_level_without_the_member(odd):
    message = (
        "level 1 of channel 0 has no var; stack needs a member that every "
        "channel holds at level 1"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([2, 0], level=1, member="var")


def test_stack_rejects_an_unknown_member_at_a_level(odd):
    message = (
        "member must be one of 'min', 'max', 'mean', 'var', 'count' at "
        "level 1, got 'median'"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([2], level=1, member="median")


def test_stack_rejects_a_level_that_is_not_an_integer(odd):
    with pytest.raises(TypeError, match="level must be an integer, got 1.0"):
        odd.stack([2], level=1.0)


def test_stack_rejects_a_window_that_ends_before_it_starts(odd):
    with pytest.raises(ValueError, match="end_us must be at or after"):
        odd.stack([0, 2], 2_000_000, 1_000_000)


def test_stack_rejects_an_index_given_twice(odd):
    message = "stack needs distinct channels, got channel 0 more than once"
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([0, 2, 0])


def test_stack_rejects_an_empty_index_list(odd):
    with pytest.raises(ValueError, match="stack needs at least one channel"):
        odd.stack([])


def test_stack_raises_index_error_for_an_unknown_index(odd):
    message = (
        "the bundle has no channel 3; its continuous channel indices are "
        "0, 2, 5, 7"
    )
    with pytest.raises(KeyError, match=re.escape(message)):
        odd.stack([0, 3])


def test_stack_rejects_the_index_of_an_event_channel(mixed):
    message = (
        "channel 2 is an event channel; the continuous channel indices are 0, 1"
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        mixed.stack([0, 2])


def test_stack_channels_rejects_an_empty_channel_list():
    with pytest.raises(ValueError, match="stack needs at least one channel"):
        stack_channels([], None, None)


def test_stack_accepts_numpy_integer_bounds_and_level(odd):
    stack = odd.stack(
        [0, 2], np.int64(0), np.uint32(50_000), level=np.int64(1), member="max"
    )
    expected = odd.stack([0, 2], 0, 50_000, level=1, member="max")
    np.testing.assert_array_equal(stack.values, expected.values)
    assert (stack.first, stack.level) == (expected.first, 1)
    assert type(stack.level) is int


def test_stack_channels_matches_bundle_stack(odd):
    channels = [odd.continuous[0], odd.continuous[2]]
    direct = stack_channels(channels, 0, 50_000, level=1, member="max")
    through = odd.stack([0, 2], 0, 50_000, level=1, member="max")
    np.testing.assert_array_equal(direct.values, through.values)
    assert (direct.first, direct.indices) == (through.first, through.indices)


def _wrap_reads(monkeypatch, before):
    """Call before with each array that a stack reads, once for each task.

    A decode task fetches and decodes a batch of byte ranges. The argument has
    the path of an array that the batch reads.
    """
    real = zarr_io._decode_batch

    def wrapped(batch, placements, *rest):
        for number in dict.fromkeys(item.read for item in batch):
            before(placements[number]._layout)
        return real(batch, placements, *rest)

    monkeypatch.setattr(zarr_io, "_decode_batch", wrapped)


def _record_paths(monkeypatch):
    """Record the path of every array that read_continuous.read_rows reads."""
    paths = []
    _wrap_reads(monkeypatch, lambda array: paths.append(array.path))
    return paths


def _assert_same_stack(stack, expected):
    np.testing.assert_array_equal(stack.values, expected.values)
    assert stack.values.dtype == expected.values.dtype
    assert (stack.first, stack.period_us) == (
        expected.first,
        expected.period_us,
    )


@pytest.mark.parametrize("max_workers", [2, 8, 32])
@pytest.mark.parametrize(
    ("fixture", "options"),
    [
        ("odd", {}),
        ("odd", {"level": 1, "member": "max"}),
        ("pair", {"level": 1, "member": "count"}),
    ],
)
def test_stack_does_not_depend_on_max_workers(
    request, fixture, options, max_workers
):
    bundle = request.getfixturevalue(fixture)
    indices = [0, 2] if fixture == "odd" else [0, 1]
    serial = bundle.stack(indices, **options)
    threaded = bundle.stack(indices, **options, max_workers=max_workers)
    _assert_same_stack(threaded, serial)


def test_stack_rejects_max_workers_below_1(odd):
    message = "max_workers must be at least 1, got 0"
    with pytest.raises(ValueError, match=re.escape(message)):
        odd.stack([0, 2], max_workers=0)


@pytest.mark.parametrize("max_workers", [2.5, "2"])
def test_stack_rejects_max_workers_that_is_not_an_integer(odd, max_workers):
    with pytest.raises(TypeError, match="max_workers must be an integer"):
        odd.stack([0, 2], max_workers=max_workers)


def test_stack_accepts_a_numpy_integer_max_workers(odd):
    stack = odd.stack([0, 2], max_workers=np.int64(2))
    _assert_same_stack(stack, odd.stack([0, 2]))


@pytest.mark.parametrize(
    ("fixture", "indices", "member", "array"),
    [("odd", [0, 2], "max", "minmax"), ("pair", [0, 1], "count", "count")],
)
def test_stack_reads_the_array_of_each_channel(
    request, monkeypatch, fixture, indices, member, array
):
    bundle = request.getfixturevalue(fixture)
    paths = _record_paths(monkeypatch)
    bundle.stack(indices, level=1, member=member, max_workers=2)
    assert sorted(set(paths)) == [f"{index}/1/{array}" for index in indices]


def test_stack_rejects_channels_before_it_reads(odd, monkeypatch):
    paths = _record_paths(monkeypatch)
    with pytest.raises(ValueError, match="has no mean"):
        odd.stack([2, 0], level=1, member="mean", max_workers=2)
    assert paths == []


def _fail_reads(monkeypatch, indices):
    """Raise RuntimeError naming the channel for each read of an index in indices."""

    def fail(array):
        index = int(array.path.partition("/")[0])
        if index in indices:
            raise RuntimeError(f"read of channel {index} failed")

    _wrap_reads(monkeypatch, fail)


@pytest.mark.parametrize(
    ("indices", "failing", "raised"),
    [([2, 0], {0, 2}, 2), ([0, 2], {0, 2}, 0), ([0, 2], {2}, 2)],
)
def test_threaded_stack_raises_the_first_failure_in_index_order(
    odd, monkeypatch, indices, failing, raised
):
    _fail_reads(monkeypatch, failing)
    message = f"read of channel {raised} failed"
    with pytest.raises(RuntimeError, match=message):
        odd.stack(indices, max_workers=2)


def _count_tasks_at_once(monkeypatch):
    """Return a dict whose most key is the most decode tasks running at once."""
    state = {"now": 0, "most": 0}
    lock = threading.Lock()

    def hold(array):
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.02)
        with lock:
            state["now"] -= 1

    _wrap_reads(monkeypatch, hold)
    return state


def test_threaded_stack_reads_two_channels_at_once(odd, monkeypatch):
    state = _count_tasks_at_once(monkeypatch)
    stack = odd.stack([0, 2], max_workers=2)
    assert stack.values.shape == (2, 3000)
    assert state["most"] == 2


def test_stack_runs_no_more_tasks_at_once_than_max_workers(odd, monkeypatch):
    state = _count_tasks_at_once(monkeypatch)
    odd.stack([0, 2], max_workers=3)
    assert 2 <= state["most"] <= 3


def test_stack_with_one_worker_reads_one_task_at_a_time(odd, monkeypatch):
    state = _count_tasks_at_once(monkeypatch)
    odd.stack([0, 2], max_workers=1)
    assert state["most"] == 1


def test_stack_with_one_worker_reads_on_the_calling_thread(odd, monkeypatch):
    threads = []
    _wrap_reads(
        monkeypatch, lambda array: threads.append(threading.get_ident())
    )
    odd.stack([0, 2], max_workers=1)
    assert threads
    assert set(threads) == {threading.get_ident()}


def test_stack_builds_no_thread_pool_for_each_call(odd, monkeypatch):
    pool = read_pool.read_pool()

    def refuse(*args, **kwargs):
        raise AssertionError("a pool was built")

    monkeypatch.setattr(read_pool, "ThreadPoolExecutor", refuse)
    odd.stack([0, 2], max_workers=4)
    odd.stack([0, 2], max_workers=4)
    assert read_pool.read_pool() is pool


def test_stack_channels_matches_bundle_stack_with_max_workers(odd):
    channels = [odd.continuous[0], odd.continuous[2]]
    direct = stack_channels(channels, None, None, max_workers=2)
    _assert_same_stack(odd.stack([0, 2], max_workers=2), direct)


def test_check_shared_grid_accepts_channels_that_share_a_level(odd):
    channels = [odd.continuous[0], odd.continuous[2]]
    assert check_shared_grid(channels, 1, "min") is None
    assert check_shared_grid(channels, 0, None) is None


def test_check_shared_grid_rejects_a_member_at_level_0(odd):
    message = "level 0 holds raw samples and takes member None, got 'mean'"
    with pytest.raises(ValueError, match=re.escape(message)):
        check_shared_grid([odd.continuous[0]], 0, "mean")


def test_check_shared_grid_rejects_member_none_at_a_level(odd):
    with pytest.raises(ValueError, match="at level 1, got None"):
        check_shared_grid([odd.continuous[2]], 1, None)


def test_check_shared_grid_rejects_a_negative_level(odd):
    with pytest.raises(ValueError, match="channel 2 has no level -1"):
        check_shared_grid([odd.continuous[2]], -1, "mean")


def test_stack_fields_are_frozen(odd):
    stack = odd.stack([0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        stack.first = 1


def test_stack_to_dataframe_holds_one_column_per_index(pd, odd):
    stack = odd.stack([0, 2], 0, 100_000)
    frame = stack.to_dataframe()
    assert list(frame.columns) == ["0", "2"]
    assert frame.index.name == TIME_COLUMN
    np.testing.assert_array_equal(frame.index, stack.time_us)
    np.testing.assert_array_equal(frame.to_numpy().T, stack.values)
    assert all(dtype == np.float32 for dtype in frame.dtypes)
    assert frame.attrs == {
        "names": ("short", "full"),
        "units": ("uV", "uV"),
        "level": 0,
        "member": None,
    }


def test_stack_to_dataframe_matches_a_frame_of_its_columns(pd):
    stack = _stack()
    frame = pd.DataFrame(stack.columns()).set_index(TIME_COLUMN)
    pd.testing.assert_frame_equal(frame, stack.to_dataframe())
    assert stack.to_dataframe().attrs["member"] == "mean"


def test_count_stack_to_dataframe_keeps_the_count_dtype(pd, pair):
    frame = pair.stack([0, 1], level=1, member="count").to_dataframe()
    assert all(dtype == np.uint32 for dtype in frame.dtypes)
    assert frame.attrs["level"] == 1


def test_stack_to_xarray_has_channel_and_time_us_dimensions(xr, odd):
    stack = odd.stack([2, 0], 0, 100_000)
    array = stack.to_xarray()
    assert array.dims == (CHANNEL_DIMENSION, TIME_COLUMN)
    assert array.dtype == np.float32
    np.testing.assert_array_equal(array.values, stack.values)
    np.testing.assert_array_equal(array[TIME_COLUMN], stack.time_us)
    assert array[CHANNEL_DIMENSION].values.tolist() == [2, 0]
    assert array.coords["name"].dims == (CHANNEL_DIMENSION,)
    assert array.coords["name"].values.tolist() == ["full", "short"]
    assert array.coords["unit"].values.tolist() == ["uV", "uV"]
    assert array.attrs == {
        "level": 0,
        "period_us": _RAW_PERIOD_US,
        "offset_us": 0,
        "units": "uV",
    }


def test_stack_to_xarray_names_the_member_of_a_level(xr):
    assert _stack().to_xarray().attrs == {
        "level": 2,
        "member": "mean",
        "period_us": 31250.0,
        "offset_us": 500,
        "units": "uV",
    }


def test_stack_to_xarray_omits_units_when_the_channels_differ(xr):
    array = _stack(units=("uV", "mV")).to_xarray()
    assert "units" not in array.attrs
    assert array.coords["unit"].values.tolist() == ["uV", "mV"]


@pytest.mark.parametrize(
    ("package", "method"),
    [("pandas", "to_dataframe"), ("xarray", "to_xarray")],
)
def test_stack_conversion_without_its_package_names_the_extra(
    monkeypatch, package, method
):
    monkeypatch.setitem(sys.modules, package, None)
    message = missing_extra_message(package, package)
    with pytest.raises(ImportError, match=re.escape(message)) as info:
        getattr(_stack(), method)()
    assert info.value.name == package


_PAIR_OPTIONS = [
    {},
    {"level": 1, "member": "min"},
    {"level": 1, "member": "mean"},
    {"level": 1, "member": "count"},
]


@pytest.mark.parametrize("max_workers", [1, 3])
@pytest.mark.parametrize("options", _PAIR_OPTIONS)
@pytest.mark.parametrize(
    ("start_us", "end_us"),
    [(None, None), (500_000, 2_500_000), (1_000_000, None)],
)
def test_stack_matches_the_zarr_path(
    pair, monkeypatch, options, max_workers, start_us, end_us
):
    batched = pair.stack(
        [0, 1], start_us, end_us, **options, max_workers=max_workers
    )
    monkeypatch.setattr(
        "timeseries_zarr.zarr_io.read_layout", lambda array: None
    )
    expected = pair.stack(
        [0, 1], start_us, end_us, **options, max_workers=max_workers
    )
    assert batched.values.tobytes() == expected.values.tobytes()
    _assert_same_stack(batched, expected)


def _count_index_rounds(monkeypatch):
    """Return a list that gets one entry for each call that reads indexes."""
    rounds = []
    real = zarr_io.get_objects

    def counting(requests):
        if any(
            isinstance(byte_range, SuffixByteRequest)
            for _, byte_range in requests
        ):
            rounds.append(len(requests))
        return real(requests)

    monkeypatch.setattr(zarr_io, "get_objects", counting)
    return rounds


@pytest.mark.parametrize("max_workers", [1, 4])
def test_stack_reads_every_cold_index_in_one_call(
    odd, monkeypatch, max_workers
):
    zarr_io._SHARD_INDEXES.evict_store(odd.root.store)
    rounds = _count_index_rounds(monkeypatch)
    odd.stack([0, 2], 0, 100_000, max_workers=max_workers)
    assert len(rounds) == 1


def test_stack_reads_a_warm_index_in_no_call(odd, monkeypatch):
    odd.stack([0, 2], 0, 100_000)
    rounds = _count_index_rounds(monkeypatch)
    odd.stack([0, 2], 0, 100_000)
    assert rounds == []


def test_each_task_of_a_stack_fetches_before_it_decodes(odd, monkeypatch):
    events = []
    real = zarr_io.get_objects

    def recording(requests):
        events.append("fetch")
        return real(requests)

    monkeypatch.setattr(zarr_io, "get_objects", recording)
    decode = zarr_io._Placement.place_range

    def decoding(self, *args):
        events.append("decode")
        return decode(self, *args)

    monkeypatch.setattr(zarr_io._Placement, "place_range", decoding)
    odd.stack([0, 2], max_workers=1)
    assert events[0] == "fetch"
    assert "decode" in events


# Continuous groups

_GROUP_SAMPLES = group_samples(3)
_SECOND_SAMPLES = group_samples(2, first=SECOND_SEED)
_PLAIN_SAMPLES = _odd_signal(1001, 99)
_BY_INDEX = {
    0: _GROUP_SAMPLES[:, 0],
    1: _GROUP_SAMPLES[:, 1],
    2: _GROUP_SAMPLES[:, 2],
    4: _SECOND_SAMPLES[:, 0],
    5: _SECOND_SAMPLES[:, 1],
    6: _PLAIN_SAMPLES,
}
"""The raw samples of each continuous channel of the group stack bundle."""


@pytest.fixture(scope="module")
def grouped(tmp_path_factory):
    """Open a bundle of groups 0 and 4, event channel 3, and channel 6."""
    path = tmp_path_factory.mktemp("grouped") / "bundle"
    return open_bundle(
        write_group_bundle(path, channels=3, second=2, plain=True)
    )


@pytest.fixture
def block_reads(monkeypatch):
    """Record the channel range of each read of a block of channels."""
    reads = []
    read_into = stack.read_into

    def recorded(requests, max_workers=1):
        reads.extend(
            (read.array.path, read.first_column, read.stop_column)
            for read in requests
        )
        return read_into(requests, max_workers)

    monkeypatch.setattr(stack, "read_into", recorded)
    return reads


@pytest.mark.parametrize("max_workers", [1, 3])
def test_stack_reads_every_channel_of_a_group_in_one_block(
    grouped, block_reads, max_workers
):
    result = grouped.stack([0, 1, 2], max_workers=max_workers)
    assert result.indices == (0, 1, 2)
    np.testing.assert_array_equal(result.values, _GROUP_SAMPLES.T)
    assert block_reads == [("0/raw", 0, 3)]


def test_stack_reads_a_subset_of_a_group_in_runs_of_consecutive_channels(
    grouped, block_reads
):
    result = grouped.stack([0, 2])
    np.testing.assert_array_equal(result.values, _GROUP_SAMPLES.T[[0, 2]])
    assert block_reads == [("0/raw", 0, 1), ("0/raw", 2, 3)]
    block_reads.clear()
    result = grouped.stack([1, 2])
    np.testing.assert_array_equal(result.values, _GROUP_SAMPLES.T[[1, 2]])
    assert block_reads == [("0/raw", 1, 3)]


def test_stack_keeps_the_order_of_the_indices_of_a_group(grouped, block_reads):
    result = grouped.stack([2, 0, 1])
    assert result.indices == (2, 0, 1)
    assert result.names == ("g2", "g0", "g1")
    np.testing.assert_array_equal(result.values, _GROUP_SAMPLES.T[[2, 0, 1]])
    assert block_reads == [("0/raw", 0, 3)]


@pytest.mark.parametrize("max_workers", [1, 4])
def test_stack_reads_two_groups_on_one_grid(grouped, block_reads, max_workers):
    result = grouped.stack([4, 1, 5, 0], max_workers=max_workers)
    expected = [_BY_INDEX[index] for index in (4, 1, 5, 0)]
    np.testing.assert_array_equal(result.values, np.stack(expected))
    assert sorted(block_reads) == [("0/raw", 0, 2), ("4/raw", 0, 2)]


def test_stack_reads_a_group_and_a_group_of_one_channel(grouped, block_reads):
    result = grouped.stack([6, 2, 1])
    expected = [_BY_INDEX[index] for index in (6, 2, 1)]
    np.testing.assert_array_equal(result.values, np.stack(expected))
    assert sorted(block_reads) == [("0/raw", 1, 3), ("6/raw", 0, 1)]


@pytest.mark.parametrize("member", ["min", "max", "mean", "var", "count"])
def test_stack_reads_the_members_of_a_level_of_a_group(grouped, member):
    result = grouped.stack([5, 0, 6, 2], level=1, member=member)
    statistics = {
        index: _level_statistics(_BY_INDEX[index], 4) for index in (5, 0, 6, 2)
    }
    if member in ("min", "max"):
        column = 0 if member == "min" else 1
        expected = [
            statistics[index]["minmax"][:, column] for index in (5, 0, 6, 2)
        ]
    else:
        expected = [statistics[index][member] for index in (5, 0, 6, 2)]
    np.testing.assert_array_equal(result.values, np.stack(expected))
    assert result.values.dtype == expected[0].dtype


def test_stack_reads_a_window_of_a_group_at_a_coarser_level(grouped):
    result = grouped.stack([0, 1], 500_000, 1_500_000, level=2, member="max")
    expected = [
        _level_statistics(_GROUP_SAMPLES[:, k], 16)["minmax"][:, 1]
        for k in (0, 1)
    ]
    first = result.first
    np.testing.assert_array_equal(
        result.values, np.stack(expected)[:, first : first + len(result)]
    )
    assert 0 < len(result) < 63


def test_stack_of_a_group_does_not_depend_on_max_workers(grouped):
    serial = grouped.stack([5, 0, 6, 2, 1], 200_000, 900_000)
    threaded = grouped.stack([5, 0, 6, 2, 1], 200_000, 900_000, max_workers=4)
    _assert_same_stack(threaded, serial)


def test_stack_rejects_a_level_that_a_channel_of_another_group_lacks(grouped):
    with pytest.raises(ValueError, match="channel 6 has no level 2"):
        grouped.stack([0, 6], level=2, member="min")


def test_stack_of_a_group_with_runs_checks_the_samples_between_runs(tmp_path):
    path = write_group_bundle(tmp_path / "bundle", with_runs=True)
    with open_bundle(path) as bundle:
        result = bundle.stack([0, 1, 2])
        np.testing.assert_array_equal(
            result.values, group_samples(3, with_runs=True).T
        )
