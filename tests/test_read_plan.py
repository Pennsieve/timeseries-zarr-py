import numpy as np
import pytest

from timeseries_zarr.read_plan import batch_ranges, nearest_shards, plan_shard

MISSING = 2**64 - 1


def make_index(entries):
    """Return an index table from (offset, length) pairs or None."""
    table = np.array(
        [(MISSING, MISSING) if entry is None else entry for entry in entries],
        dtype=np.uint64,
    )
    table.setflags(write=False)
    return table


def spans(plan):
    return [(item.start, item.stop) for item in plan.ranges]


def test_adjacent_chunks_join_one_range():
    index = make_index([(0, 10), (10, 20), (30, 5)])
    plan = plan_shard(index, 1, (0, 3), (0, 1))
    assert spans(plan) == [(0, 35)]
    only = plan.ranges[0]
    assert only.offsets.tolist() == [0, 10, 30]
    assert only.lengths.tolist() == [10, 20, 5]
    assert only.slots.tolist() == [0, 1, 2]
    assert only.columns.tolist() == [0, 0, 0]
    assert plan.missing == ()


def test_a_gap_between_chunks_ends_a_range():
    index = make_index([(0, 10), (11, 10), (21, 4)])
    plan = plan_shard(index, 1, (0, 3), (0, 1))
    assert spans(plan) == [(0, 10), (11, 25)]
    assert plan.ranges[1].slots.tolist() == [1, 2]


def test_overlapping_chunks_join_one_range():
    index = make_index([(0, 30), (10, 5), (25, 20)])
    plan = plan_shard(index, 1, (0, 3), (0, 1))
    assert spans(plan) == [(0, 45)]


def test_a_range_ends_before_the_chunk_that_passes_the_maximum():
    index = make_index([(0, 10), (10, 10), (20, 10), (30, 10)])
    plan = plan_shard(index, 1, (0, 4), (0, 1), max_bytes=25)
    assert spans(plan) == [(0, 20), (20, 40)]
    assert [item.slots.tolist() for item in plan.ranges] == [[0, 1], [2, 3]]


def test_a_range_may_end_exactly_at_the_maximum():
    index = make_index([(0, 10), (10, 10), (20, 10)])
    plan = plan_shard(index, 1, (0, 3), (0, 1), max_bytes=20)
    assert spans(plan) == [(0, 20), (20, 30)]


def test_one_chunk_above_the_maximum_is_one_range():
    index = make_index([(0, 10), (10, 100), (110, 10)])
    plan = plan_shard(index, 1, (0, 3), (0, 1), max_bytes=25)
    assert spans(plan) == [(0, 10), (10, 110), (110, 120)]


def test_a_split_leaves_no_chunk_out_of_a_range():
    index = make_index([(10 * k, 10) for k in range(20)])
    plan = plan_shard(index, 1, (0, 20), (0, 1), max_bytes=35)
    slots = np.concatenate([item.slots for item in plan.ranges])
    assert slots.tolist() == list(range(20))
    assert all(item.stop - item.start <= 35 for item in plan.ranges)


def test_missing_chunks_are_listed_and_leave_the_ranges():
    index = make_index([(0, 10), None, (10, 10), None])
    plan = plan_shard(index, 1, (0, 4), (0, 1))
    assert plan.missing == ((1, 0), (3, 0))
    assert spans(plan) == [(0, 20)]


def test_a_block_of_missing_chunks_has_no_range():
    index = make_index([None, None])
    plan = plan_shard(index, 1, (0, 2), (0, 1))
    assert plan.ranges == ()
    assert plan.missing == ((0, 0), (1, 0))


def test_an_empty_block_has_no_range_and_no_missing_chunk():
    index = make_index([(0, 10), (10, 10)])
    plan = plan_shard(index, 1, (1, 1), (0, 1))
    assert plan.ranges == ()
    assert plan.missing == ()


def test_chunks_out_of_slot_order_plan_by_offset():
    index = make_index([(20, 10), (0, 10), (10, 10)])
    plan = plan_shard(index, 1, (0, 3), (0, 1))
    assert spans(plan) == [(0, 30)]
    assert plan.ranges[0].slots.tolist() == [1, 2, 0]
    assert plan.ranges[0].offsets.tolist() == [0, 10, 20]


def test_a_slot_range_selects_the_slots_it_names():
    index = make_index([(0, 10), (10, 10), (20, 10), (30, 10)])
    plan = plan_shard(index, 1, (1, 3), (0, 1))
    assert spans(plan) == [(10, 30)]
    assert plan.ranges[0].slots.tolist() == [1, 2]


def slot_major_index(slots, columns, size=10):
    """Return the index of a shard whose chunks lie in slot order."""
    return make_index([(size * k, size) for k in range(slots * columns)])


def test_a_column_subset_of_a_slot_major_shard_gives_one_range_per_slot():
    index = slot_major_index(slots=3, columns=4)
    plan = plan_shard(index, 4, (0, 3), (1, 3))
    assert spans(plan) == [(10, 30), (50, 70), (90, 110)]
    for item, slot in zip(plan.ranges, range(3), strict=True):
        assert item.slots.tolist() == [slot, slot]
        assert item.columns.tolist() == [1, 2]


def test_every_column_of_a_slot_major_shard_gives_one_range():
    index = slot_major_index(slots=3, columns=4)
    plan = plan_shard(index, 4, (0, 3), (0, 4))
    assert spans(plan) == [(0, 120)]


def test_one_column_of_a_slot_major_shard_gives_a_range_per_slot():
    index = slot_major_index(slots=3, columns=4)
    plan = plan_shard(index, 4, (0, 3), (2, 3))
    assert spans(plan) == [(20, 30), (60, 70), (100, 110)]


def test_one_column_of_a_column_major_shard_gives_one_range():
    entries = [
        (10 * (column * 3 + slot), 10)
        for slot in range(3)
        for column in range(4)
    ]
    plan = plan_shard(make_index(entries), 4, (0, 3), (1, 2))
    assert spans(plan) == [(30, 60)]
    assert plan.ranges[0].slots.tolist() == [0, 1, 2]


def test_missing_chunks_of_a_column_block_name_slot_and_column():
    entries = [(0, 10), None, (10, 10), (20, 10), None, None]
    plan = plan_shard(make_index(entries), 3, (0, 2), (1, 3))
    assert plan.missing == ((0, 1), (1, 1), (1, 2))
    assert spans(plan) == [(10, 20)]
    assert plan.ranges[0].columns.tolist() == [2]


@pytest.mark.parametrize(
    ("slots", "columns"),
    [
        ((-1, 2), (0, 1)),
        ((0, 4), (0, 1)),
        ((2, 1), (0, 1)),
        ((0, 1), (0, 2)),
        ((0, 1), (-1, 1)),
    ],
)
def test_plan_shard_rejects_a_block_outside_the_shard(slots, columns):
    index = slot_major_index(slots=3, columns=1)
    with pytest.raises(ValueError, match="must lie within"):
        plan_shard(index, 1, slots, columns)


def test_plan_shard_rejects_an_index_that_does_not_divide_into_rows():
    index = slot_major_index(slots=3, columns=1)
    with pytest.raises(ValueError, match="does not divide"):
        plan_shard(index, 2, (0, 1), (0, 1))


def never(number):
    return False


def test_nearest_shards_alternate_outward_from_the_wanted_span():
    assert nearest_shards({5}, 20, 4, never) == [6, 4, 7, 3]


def test_nearest_shards_skip_a_cached_shard_and_keep_the_count():
    assert nearest_shards({5}, 20, 3, lambda number: number == 6) == [4, 7, 3]


def test_nearest_shards_stop_at_the_edges_of_the_grid():
    assert nearest_shards({0}, 4, 10, never) == [1, 2, 3]
    assert nearest_shards({3}, 4, 10, never) == [2, 1, 0]


def test_nearest_shards_surround_every_wanted_shard():
    assert nearest_shards({4, 6}, 20, 3, never) == [7, 3, 8]


def test_nearest_shards_return_nothing_for_no_budget_or_no_request():
    assert nearest_shards({5}, 20, 0, never) == []
    assert nearest_shards(set(), 20, 3, never) == []


def test_batch_ranges_of_no_range_is_no_task():
    assert batch_ranges([], 4) == []


def test_batch_ranges_gives_every_range_a_task_when_there_are_few():
    assert batch_ranges([10, 10, 10], 4, 100) == [[0], [1], [2]]


def test_batch_ranges_gives_a_worker_about_two_tasks():
    tasks = batch_ranges([1] * 40, 4, 100)
    assert len(tasks) == 8
    assert {len(task) for task in tasks} == {5}


def test_batch_ranges_cut_a_task_at_the_byte_limit():
    tasks = batch_ranges([40, 40, 40, 40], 1, 100)
    assert tasks == [[0, 1], [2, 3]]


def test_batch_ranges_keep_one_range_above_the_limit_alone():
    assert batch_ranges([500, 10, 10], 1, 100) == [[0], [1, 2]]


def test_batch_ranges_with_one_worker_hold_as_many_as_the_bytes_allow():
    assert batch_ranges([1] * 50, 1, 1000) == [list(range(50))]


def test_batch_ranges_cover_every_range_once_in_order():
    spans = [7, 300, 5, 5, 90, 90, 90, 1, 2, 3]
    tasks = batch_ranges(spans, 3, 100)
    assert [position for task in tasks for position in task] == list(
        range(len(spans))
    )
