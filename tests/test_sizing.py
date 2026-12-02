import pytest

from timeseries_zarr.constants import (
    ENVELOPE_PAIR_SIZE,
    FLOAT32_BYTES,
    INDEX_TARGET_BYTES,
    INNER_CHUNK_SAMPLES,
    SHARD_INDEX_ENTRY_BYTES,
    TARGET_SHARD_BYTES,
    chunk_rows_for,
)
from timeseries_zarr.sizing import (
    channel_sizing,
    channel_writer_bytes,
    channels_per_chunk_for,
    chunk_and_shard,
    chunk_shape_for_level,
    group_level_sizing,
    group_raw_sizing,
    level_sizing,
    member_sizing,
    raw_sizing,
    shard_shape_for_level,
    time_sizing,
)
from timeseries_zarr.types import ChunkShard, WriteOpts


@pytest.mark.parametrize(
    ("level_shape", "inner_len", "expected"),
    [
        ((1000,), 256, (256,)),
        ((100,), 256, (100,)),
        ((256,), 256, (256,)),
        ((1000, 2), 256, (256, 2)),
        ((100, 2), 256, (100, 2)),
        ((0,), 256, (1,)),  # zero-length level -> one-bin floor
        ((0, 2), 256, (1, 2)),
    ],
)
def test_chunk_shape_for_level(level_shape, inner_len, expected):
    assert chunk_shape_for_level(level_shape, inner_len) == expected


def test_chunk_shape_for_level_default_inner_len_rank1():
    assert chunk_shape_for_level((10**9,)) == (INNER_CHUNK_SAMPLES,)


def test_chunk_shape_for_level_default_inner_len_rank2():
    assert chunk_shape_for_level((10**9, 2)) == (INNER_CHUNK_SAMPLES, 2)


@pytest.mark.parametrize(
    ("chunk_shape", "level_shape", "dtype_size", "target", "expected"),
    [
        (
            (262144,),
            (100_000_000,),
            4,
            16 * 2**20,
            (4194304,),
        ),  # target caps the shard
        ((256,), (100_000,), 4, 16 * 2**20, (100096,)),  # target exceeds array
        ((1024,), (100_000,), 4, 1024, (1024,)),  # chunk > target -> one chunk
        (
            (131072, 2),
            (100_000_000, 2),
            4,
            16 * 2**20,
            (2097152, 2),
        ),  # rank-2, 2-axis kept
        ((100,), (100,), 4, 16 * 2**20, (100,)),  # tiny -> one chunk
        ((1,), (0,), 4, 16 * 2**20, (1,)),  # zero-length level -> one chunk
    ],
)
def test_shard_shape_for_level(
    chunk_shape, level_shape, dtype_size, target, expected
):
    assert (
        shard_shape_for_level(chunk_shape, level_shape, dtype_size, target)
        == expected
    )


def test_shard_shape_for_level_default_target():
    assert shard_shape_for_level((262144,), (100_000_000,), 4) == (4194304,)


@pytest.mark.parametrize(
    ("chunk_shape", "level_shape", "dtype_size", "target"),
    [
        ((262144,), (100_000_000,), 4, 16 * 2**20),
        ((256,), (100_000,), 4, 16 * 2**20),
        ((131072, 2), (100_000_000, 2), 4, 16 * 2**20),
        ((1024,), (100_000,), 4, 1024),
    ],
)
def test_shard_shape_is_multiple_of_chunk(
    chunk_shape, level_shape, dtype_size, target
):
    shard = shard_shape_for_level(chunk_shape, level_shape, dtype_size, target)
    assert shard[0] % chunk_shape[0] == 0
    assert shard[1:] == chunk_shape[1:]


@pytest.mark.parametrize(
    ("level_shape", "dtype_size"),
    [
        ((100_000_000,), 4),
        ((100_000_000, 2), 4),
        ((1000,), 8),
        ((500, 2), 1),
    ],
)
def test_chunk_and_shard_composes(level_shape, dtype_size):
    result = chunk_and_shard(level_shape, dtype_size)
    chunk = chunk_shape_for_level(level_shape)
    shard = shard_shape_for_level(chunk, level_shape, dtype_size)
    assert result == ChunkShard(chunk_shape=chunk, shard_shape=shard)


def test_chunk_and_shard_custom_params():
    level_shape = (100_000_000,)
    result = chunk_and_shard(
        level_shape, 4, inner_len=1024, target_shard_bytes=64 * 1024
    )
    chunk = chunk_shape_for_level(level_shape, 1024)
    shard = shard_shape_for_level(chunk, level_shape, 4, 64 * 1024)
    assert result == ChunkShard(chunk_shape=chunk, shard_shape=shard)


def test_chunk_and_shard_concrete():
    result = chunk_and_shard((100_000_000,), 4)
    assert result.chunk_shape == (8192,)
    assert result.shard_shape == (4194304,)


@pytest.mark.parametrize(
    ("level_shape", "expected"),
    [
        ((0,), ChunkShard(chunk_shape=(1,), shard_shape=(1,))),
        ((0, 2), ChunkShard(chunk_shape=(1, 2), shard_shape=(1, 2))),
    ],
)
def test_chunk_and_shard_zero_length_level(level_shape, expected):
    assert chunk_and_shard(level_shape, 4) == expected


@pytest.mark.parametrize(
    ("level_shape", "dtype_size", "expected_shard"),
    [((100_000_000,), 4, (4194304,)), ((100_000_000, 2), 4, (2097152, 2))],
)
def test_chunk_and_shard_fills_the_shard_target(
    level_shape, dtype_size, expected_shard
):
    result = chunk_and_shard(level_shape, dtype_size)
    assert result.shard_shape == expected_shard
    assert result.chunk_shape[0] == INNER_CHUNK_SAMPLES


def test_level_sizing_fills_the_default_shard_target():
    result = level_sizing(100_000_000)
    assert result.chunk_shape == (INNER_CHUNK_SAMPLES, ENVELOPE_PAIR_SIZE)
    assert result.shard_shape == (2097152, ENVELOPE_PAIR_SIZE)


def test_level_sizing_matches_chunk_and_shard_of_the_minmax_shape():
    result = level_sizing(
        100_000_000, inner_len=1024, target_shard_bytes=64 * 1024
    )
    assert result == chunk_and_shard(
        (100_000_000, ENVELOPE_PAIR_SIZE),
        FLOAT32_BYTES,
        inner_len=1024,
        target_shard_bytes=64 * 1024,
    )


def test_level_sizing_caps_the_shard_at_the_chunks_the_level_holds():
    result = level_sizing(10_000)
    assert result.chunk_shape == (INNER_CHUNK_SAMPLES, ENVELOPE_PAIR_SIZE)
    assert result.shard_shape == (2 * INNER_CHUNK_SAMPLES, ENVELOPE_PAIR_SIZE)


@pytest.mark.parametrize("bins", [1, 1000, 8193, 100_000_000])
def test_level_sizing_shard_rows_are_a_multiple_of_chunk_rows(bins):
    result = level_sizing(bins)
    assert result.shard_shape[0] % result.chunk_shape[0] == 0


def test_level_sizing_never_chunks_the_pair_axis():
    result = level_sizing(100_000_000)
    assert result.chunk_shape[1] == result.shard_shape[1] == ENVELOPE_PAIR_SIZE


def test_level_sizing_empty_level_takes_one_row_chunks():
    assert level_sizing(0) == ChunkShard(
        chunk_shape=(1, ENVELOPE_PAIR_SIZE),
        shard_shape=(1, ENVELOPE_PAIR_SIZE),
    )


def test_raw_sizing_matches_chunk_and_shard_of_a_rank_one_float32_array() -> (
    None
):
    default = raw_sizing(100_000_000)
    assert default == chunk_and_shard((100_000_000,), FLOAT32_BYTES)
    assert default == ChunkShard(chunk_shape=(8192,), shard_shape=(4194304,))
    small = raw_sizing(
        100_000_000, inner_len=1024, target_shard_bytes=64 * 1024
    )
    assert small == chunk_and_shard(
        (100_000_000,),
        FLOAT32_BYTES,
        inner_len=1024,
        target_shard_bytes=64 * 1024,
    )
    assert small == ChunkShard(chunk_shape=(1024,), shard_shape=(16384,))


def test_raw_sizing_of_no_samples_takes_one_row_chunks_and_shards() -> None:
    assert raw_sizing(0) == ChunkShard(chunk_shape=(1,), shard_shape=(1,))


def test_member_sizing_drops_the_pair_axis():
    result = member_sizing(level_sizing(100_000_000))
    assert result == ChunkShard(chunk_shape=(8192,), shard_shape=(2097152,))


def test_member_sizing_leaves_a_one_dimensional_sizing_equal():
    sizing = ChunkShard(chunk_shape=(8192,), shard_shape=(65536,))
    assert member_sizing(sizing) == sizing


@pytest.mark.parametrize("bins", [1, 1000, 10_000, 100_000_000])
def test_member_sizing_shares_the_minmax_row_counts(bins):
    minmax = level_sizing(bins)
    member = member_sizing(minmax)
    assert member.chunk_shape == minmax.chunk_shape[:1]
    assert member.shard_shape == minmax.shard_shape[:1]


def test_member_sizing_differs_from_sizing_a_member_by_its_own_width():
    own_width = chunk_and_shard((100_000_000,), FLOAT32_BYTES)
    shared = member_sizing(level_sizing(100_000_000))
    assert own_width.shard_shape[0] == 2 * shared.shard_shape[0]


def test_channel_sizing_gives_raw_one_channel_per_chunk_and_shard():
    assert channel_sizing(raw_sizing(100_000_000)) == ChunkShard(
        chunk_shape=(8192, 1), shard_shape=(4194304, 1)
    )


def test_channel_sizing_keeps_the_pair_axis_of_minmax():
    assert channel_sizing(level_sizing(100_000_000)) == ChunkShard(
        chunk_shape=(8192, 1, 2), shard_shape=(2097152, 1, 2)
    )


def test_channel_sizing_gives_a_member_the_row_counts_of_minmax():
    minmax = channel_sizing(level_sizing(100_000_000))
    member = channel_sizing(member_sizing(level_sizing(100_000_000)))
    assert member == ChunkShard(chunk_shape=(8192, 1), shard_shape=(2097152, 1))
    assert member.shard_shape[0] == minmax.shard_shape[0]


def test_channel_sizing_follows_the_inner_length_and_shard_target():
    sizing = channel_sizing(raw_sizing(10_000, 256, 4096))
    assert sizing == ChunkShard(chunk_shape=(256, 1), shard_shape=(1024, 1))


def test_channel_sizing_of_an_empty_array_takes_one_row():
    assert channel_sizing(raw_sizing(0)) == ChunkShard(
        chunk_shape=(1, 1), shard_shape=(1, 1)
    )


def test_channel_writer_bytes_at_the_defaults_with_8_levels_is_3_6_mib():
    opts = WriteOpts(max_levels=8)
    chunk = 8192
    raw = chunk * 4 + 512 * 16
    level = chunk * 40 + 256 * 16
    assert channel_writer_bytes(opts) == raw + 8 * level + 2**20
    assert 3.5 < channel_writer_bytes(opts) / 2**20 < 3.7


def test_channel_writer_bytes_without_levels_is_raw_and_the_append_bytes():
    opts = WriteOpts(max_levels=0)
    assert channel_writer_bytes(opts) == 8192 * 4 + 512 * 16 + 2**20


@pytest.mark.parametrize("max_levels", [1, 5, 15])
def test_channel_writer_bytes_grows_by_one_level_for_each_level(max_levels):
    one = channel_writer_bytes(WriteOpts(max_levels=1))
    none = channel_writer_bytes(WriteOpts(max_levels=0))
    assert channel_writer_bytes(WriteOpts(max_levels=max_levels)) == (
        none + max_levels * (one - none)
    )


def test_channel_writer_bytes_counts_the_level_cap_of_the_factor():
    per_level = channel_writer_bytes(
        WriteOpts(max_levels=1)
    ) - channel_writer_bytes(WriteOpts(max_levels=0))
    none = channel_writer_bytes(WriteOpts(max_levels=0))
    assert channel_writer_bytes(WriteOpts()) == none + 15 * per_level
    assert channel_writer_bytes(WriteOpts(decimation_factor=2)) == (
        none + 31 * per_level
    )
    assert channel_writer_bytes(WriteOpts(decimation_factor=10)) == (
        none + 9 * per_level
    )


def test_channel_writer_bytes_counts_the_level_cap_of_a_ladder():
    none = channel_writer_bytes(WriteOpts(max_levels=0))
    per_level = channel_writer_bytes(WriteOpts(max_levels=1)) - none
    ladder = WriteOpts(continuous_decimation_factor=(256, 16))
    assert ladder.level_cap == 6
    assert channel_writer_bytes(ladder) == none + 6 * per_level


def test_channel_writer_bytes_ignores_the_event_factor():
    assert channel_writer_bytes(
        WriteOpts(event_decimation_factor=2)
    ) == channel_writer_bytes(WriteOpts())


def test_channel_writer_bytes_scales_with_the_chunk_length():
    def estimate(inner_len):
        opts = WriteOpts(
            inner_len=inner_len, target_shard_bytes=1, max_levels=8
        )
        return channel_writer_bytes(opts)

    assert estimate(200) - estimate(100) == 100 * (4 + 8 * 40)


def test_channel_writer_bytes_counts_one_slot_for_a_shard_of_one_chunk():
    opts = WriteOpts(inner_len=100, target_shard_bytes=1, max_levels=2)
    assert channel_writer_bytes(opts) == (
        100 * 4 + 16 + 2 * (100 * 40 + 16) + 2**20
    )


def test_channel_writer_bytes_does_not_depend_on_write_var_or_workers():
    base = channel_writer_bytes(WriteOpts())
    assert channel_writer_bytes(WriteOpts(write_var=True)) == base
    assert channel_writer_bytes(WriteOpts(max_workers=3)) == base


def test_channel_writer_bytes_of_the_time_layout_counts_two_slots_of_rows():
    opts = WriteOpts(layout="time", inner_len=100, max_levels=2)
    assert channel_writer_bytes(opts) == 2 * 100 * 4 + 2 * 100 * (40 + 2 * 20)


def test_channel_writer_bytes_of_the_time_layout_follows_the_raw_chunk_rate():
    opts = WriteOpts(layout="time", max_levels=0)
    assert channel_writer_bytes(opts, 100.0) == 2 * 200 * 4
    assert channel_writer_bytes(opts, 30000.0) == 2 * 60000 * 4


def test_channel_writer_bytes_of_the_time_layout_counts_the_level_cap():
    opts = WriteOpts(layout="time", inner_len=10, max_levels=0)
    one = WriteOpts(layout="time", inner_len=10, max_levels=3)
    assert channel_writer_bytes(one) - channel_writer_bytes(opts) == (
        3 * 10 * (40 + 2 * 20)
    )


def test_channel_writer_bytes_of_the_time_layout_needs_a_rate_or_inner_len():
    with pytest.raises(ValueError, match="rate_hz is required"):
        channel_writer_bytes(WriteOpts(layout="time"))


def test_channel_writer_bytes_of_the_time_layout_ignores_shards_and_var():
    base = channel_writer_bytes(WriteOpts(layout="time"), 1000.0)
    other = WriteOpts(
        layout="time", write_var=True, target_shard_bytes=1, max_workers=3
    )
    assert channel_writer_bytes(other, 1000.0) == base


def test_channel_writer_bytes_of_the_channel_layout_ignores_the_rate():
    assert channel_writer_bytes(WriteOpts(), 30000.0) == channel_writer_bytes(
        WriteOpts()
    )


def _index_bytes_of(sizing: ChunkShard) -> int:
    chunks = 1
    for chunk, shard in zip(sizing.chunk_shape, sizing.shard_shape):
        chunks *= shard // chunk
    return chunks * SHARD_INDEX_ENTRY_BYTES + 4


@pytest.mark.parametrize(
    ("rate_hz", "rows"),
    [(2000.0, 4000), (512.0, 1024), (30000.0, 60000), (0.1, 1), (0.25, 1)],
)
def test_chunk_rows_for_holds_two_seconds_with_a_floor_of_one(rate_hz, rows):
    assert chunk_rows_for(rate_hz) == rows


@pytest.mark.parametrize(
    ("channels", "requested", "expected"),
    [(200, None, 8), (3, None, 3), (32, 4, 4), (1, None, 1), (3, 8, 8)],
)
def test_channels_per_chunk_for(channels, requested, expected):
    assert channels_per_chunk_for(channels, requested) == expected


@pytest.mark.parametrize(("channels", "requested"), [(0, None), (4, 0)])
def test_channels_per_chunk_for_rejects_a_count_below_one(channels, requested):
    with pytest.raises(ValueError, match="1 or more"):
        channels_per_chunk_for(channels, requested)


@pytest.mark.parametrize(
    ("channels", "rate_hz", "shard", "index_bytes"),
    [
        (200, 2000.0, (20000, 200), 2004),
        (32, 512.0, (131072, 32), 8196),
        (384, 30000.0, (60000, 384), 772),
    ],
)
def test_time_sizing_of_the_reference_recordings(
    channels, rate_hz, shard, index_bytes
):
    sizing = time_sizing(
        10**9,
        channels,
        FLOAT32_BYTES,
        chunk_rows_for(rate_hz),
        channels_per_chunk_for(channels),
    )
    assert sizing.chunk_shape == (chunk_rows_for(rate_hz), 8)
    assert sizing.shard_shape == shard
    assert _index_bytes_of(sizing) == index_bytes


def test_time_sizing_pads_the_shard_to_a_whole_number_of_chunks():
    sizing = time_sizing(10**9, 10, FLOAT32_BYTES, 1000, 8)
    assert sizing.chunk_shape == (1000, 8)
    assert sizing.shard_shape[1] == 16
    assert sizing.shard_shape[0] % 1000 == 0


def test_time_sizing_of_one_channel_has_one_column():
    sizing = time_sizing(10**9, 1, FLOAT32_BYTES, 4096, 1)
    assert sizing.chunk_shape == (4096, 1)
    assert sizing.shard_shape[1] == 1


def test_time_sizing_keeps_the_trailing_axis_whole():
    sizing = time_sizing(10**9, 10, FLOAT32_BYTES, 8192, 8, (2,))
    assert sizing.chunk_shape == (8192, 8, 2)
    assert sizing.shard_shape[1:] == (16, 2)
    data = sizing.shard_shape[0] * 16 * 2 * FLOAT32_BYTES
    assert data <= TARGET_SHARD_BYTES


def test_time_sizing_data_bytes_stay_within_the_target():
    sizing = time_sizing(10**9, 200, FLOAT32_BYTES, 4000, 8)
    data = sizing.shard_shape[0] * sizing.shard_shape[1] * FLOAT32_BYTES
    assert data <= TARGET_SHARD_BYTES


def test_time_sizing_index_stays_within_the_target_for_a_small_item():
    sizing = time_sizing(10**12, 8, 1, 100, 8)
    assert _index_bytes_of(sizing) <= INDEX_TARGET_BYTES


def test_time_sizing_takes_one_slot_when_a_slot_exceeds_the_target():
    sizing = time_sizing(10**9, 384, FLOAT32_BYTES, 60000, 8)
    assert sizing.shard_shape == (60000, 384)


def test_time_sizing_takes_no_more_slots_than_the_array_holds():
    sizing = time_sizing(2500, 32, FLOAT32_BYTES, 1000, 8)
    assert sizing.shard_shape == (3000, 32)


def test_time_sizing_of_an_empty_array_takes_one_slot():
    sizing = time_sizing(0, 4, FLOAT32_BYTES, 1000, 4)
    assert sizing.shard_shape == (1000, 4)


def test_time_sizing_rejects_a_chunk_without_rows():
    with pytest.raises(ValueError, match="chunk_rows"):
        time_sizing(10, 4, FLOAT32_BYTES, 0, 4)


def test_group_raw_sizing_in_the_channel_layout_gives_each_channel_a_chunk():
    sizing = group_raw_sizing(WriteOpts(), 100_000, 4, 30000.0)
    assert sizing.chunk_shape == (8192, 1)
    assert sizing.shard_shape[1] == 1
    assert sizing == channel_sizing(raw_sizing(100_000))


def test_group_raw_sizing_in_the_time_layout_follows_the_rate():
    opts = WriteOpts(layout="time")
    sizing = group_raw_sizing(opts, 4_000_000, 200, 2000.0)
    assert sizing == ChunkShard((4000, 8), (20000, 200))


def test_group_raw_sizing_in_the_time_layout_takes_channels_per_chunk():
    opts = WriteOpts(layout="time", channels_per_chunk=4, inner_len=64)
    sizing = group_raw_sizing(opts, 1000, 10, 2000.0)
    assert sizing.chunk_shape == (64, 4)
    assert sizing.shard_shape[1] == 12


def test_group_level_sizing_in_the_channel_layout_shares_the_row_counts():
    sizing = group_level_sizing(WriteOpts(), 100_000, 4)
    assert sizing.minmax.chunk_shape == (8192, 1, 2)
    assert sizing.member.chunk_shape == (8192, 1)
    assert sizing.member.shard_shape[0] == sizing.minmax.shard_shape[0]


def test_group_level_sizing_in_the_time_layout_sizes_each_member_by_its_bytes():
    opts = WriteOpts(layout="time")
    sizing = group_level_sizing(opts, 1_000_000, 200)
    assert sizing.minmax.chunk_shape == (8192, 8, 2)
    assert sizing.minmax.shard_shape == (8192, 200, 2)
    assert sizing.member.chunk_shape == (8192, 8)
    assert sizing.member.shard_shape == (8192 * 2, 200)


def test_group_level_sizing_in_the_time_layout_uses_inner_len_for_the_rows():
    opts = WriteOpts(layout="time", inner_len=32)
    assert group_level_sizing(opts, 1000, 3).minmax.chunk_shape == (32, 3, 2)
