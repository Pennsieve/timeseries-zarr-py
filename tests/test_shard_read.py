import gc
import struct
import threading
import time

import google_crc32c
import numpy as np
import pytest
from numcodecs.blosc import Blosc
from numcodecs.zstd import Zstd

from timeseries_zarr.shard_read import (
    ShardIndexCache,
    _frame_content_size,
    chunk_span,
    decode_blosc_frame,
    decode_chunk,
    decode_chunks,
    parse_index,
)
from timeseries_zarr.shards import (
    BufferShardSink,
    ChunkCodec,
    ChunkEncoder,
    ShardLayout,
    ShardWriter,
)

MISSING = 2**64 - 1
CHUNK_ROWS = 64
SLOTS = 4
PATH = "channels/0/raw"
SHARD = 7


def make_encoder(
    dtype=np.float32, trailing=(), fill=float("nan"), rows=CHUNK_ROWS
):
    layout = ShardLayout(
        dtype=np.dtype(dtype),
        chunk_rows=rows,
        chunks_per_shard=SLOTS,
        trailing_shape=trailing,
        length=rows * SLOTS,
        codec=ChunkCodec("zstd", 3),
        fill_value=fill,
        open_sink=lambda index: BufferShardSink(lambda data: None),
    )
    return ChunkEncoder(layout)


def write_shard(chunks, slots=SLOTS):
    """Return the bytes of a shard that ShardWriter wrote from encoded chunks."""
    saved = []
    writer = ShardWriter(BufferShardSink(saved.append), slots)
    for chunk in chunks:
        writer.append(chunk)
    writer.close()
    return saved[0]


def make_values(rows, dtype=np.float32, trailing=(), seed=0):
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 500, (rows, *trailing))
    return values.astype(dtype)


def assemble(payload, entries):
    """Return a shard of payload then an index that holds entries."""
    table = np.array(entries, dtype="<u8").reshape(-1, 2).tobytes()
    return payload + table + struct.pack("<I", google_crc32c.value(table))


def index_of(shard, slots=SLOTS):
    size = 16 * slots + 4
    return parse_index(shard[-size:], slots, PATH, SHARD)


def decode(
    shard, first, stop, out, fill=float("nan"), rows=CHUNK_ROWS, slots=SLOTS
):
    index = index_of(shard, slots)
    span = chunk_span(index, first, stop)
    start, end = span if span is not None else (0, 0)
    decode_chunks(
        shard[start:end],
        start,
        index,
        first,
        stop,
        out,
        fill,
        rows,
        PATH,
        SHARD,
    )


# parse_index


def test_parse_index_returns_the_pairs_of_a_full_shard():
    encoder = make_encoder()
    chunks = [
        encoder.encode(make_values(CHUNK_ROWS, seed=k)) for k in range(SLOTS)
    ]
    index = index_of(write_shard(chunks))
    offsets = np.cumsum([0] + [len(chunk) for chunk in chunks[:-1]])
    assert index.dtype == np.uint64
    assert index.shape == (SLOTS, 2)
    assert index[:, 0].tolist() == offsets.tolist()
    assert index[:, 1].tolist() == [len(chunk) for chunk in chunks]


def test_parse_index_marks_the_missing_slots_of_a_last_shard():
    encoder = make_encoder()
    chunks = [encoder.encode(make_values(CHUNK_ROWS, seed=k)) for k in range(2)]
    index = index_of(write_shard(chunks))
    assert index[2:].tolist() == [[MISSING, MISSING]] * 2
    assert index[:2, 1].tolist() == [len(chunk) for chunk in chunks]


def test_parse_index_reads_a_shard_of_one_chunk():
    chunk = make_encoder().encode(make_values(CHUNK_ROWS))
    index = index_of(write_shard([chunk], slots=1), slots=1)
    assert index.tolist() == [[0, len(chunk)]]


def test_parse_index_returns_a_read_only_array_that_owns_its_data():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    raw = bytearray(shard[-(16 * SLOTS + 4) :])
    index = parse_index(raw, SLOTS, PATH, SHARD)
    before = index.copy()
    raw[:] = bytes(len(raw))
    assert not index.flags.writeable
    assert np.array_equal(index, before)


def test_parse_index_rejects_a_wrong_checksum():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    data = bytearray(shard[-(16 * SLOTS + 4) :])
    data[0] ^= 1
    with pytest.raises(
        ValueError, match=rf"shard {SHARD} of array {PATH}.*CRC-32C"
    ):
        parse_index(bytes(data), SLOTS, PATH, SHARD)


def test_parse_index_names_a_shard_by_its_coordinates():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    data = bytearray(shard[-(16 * SLOTS + 4) :])
    data[0] ^= 1
    with pytest.raises(ValueError, match=rf"shard 3/1 of array {PATH}"):
        parse_index(bytes(data), SLOTS, PATH, (3, 1))


def test_parse_index_rejects_an_index_one_byte_short():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    data = shard[-(16 * SLOTS + 4) + 1 :]
    with pytest.raises(
        ValueError,
        match=rf"shard {SHARD} of array {PATH} has 67 bytes, expected 68",
    ):
        parse_index(data, SLOTS, PATH, SHARD)


def test_parse_index_rejects_an_index_one_byte_long():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    data = shard[-(16 * SLOTS + 4) - 1 :]
    with pytest.raises(
        ValueError,
        match=rf"shard {SHARD} of array {PATH} has 69 bytes, expected 68",
    ):
        parse_index(data, SLOTS, PATH, SHARD)


def test_parse_index_rejects_an_entry_that_ends_past_the_uint64_range():
    shard = assemble(b"", [(2**63, 2**63), (MISSING, MISSING)])
    with pytest.raises(
        ValueError, match=rf"shard {SHARD} of array {PATH}.*ends past"
    ):
        parse_index(shard, 2, PATH, SHARD)


# chunk_span


def test_chunk_span_returns_none_for_slots_without_a_chunk():
    chunk = make_encoder().encode(make_values(CHUNK_ROWS))
    index = index_of(write_shard([chunk]))
    assert chunk_span(index, 1, SLOTS) is None
    assert chunk_span(index, 2, 2) is None


def test_chunk_span_returns_the_range_of_one_chunk():
    encoder = make_encoder()
    chunks = [encoder.encode(make_values(CHUNK_ROWS, seed=k)) for k in range(3)]
    index = index_of(write_shard(chunks))
    start = len(chunks[0])
    assert chunk_span(index, 1, 2) == (start, start + len(chunks[1]))


def test_chunk_span_returns_the_range_of_a_run_of_chunks():
    encoder = make_encoder()
    chunks = [
        encoder.encode(make_values(CHUNK_ROWS, seed=k)) for k in range(SLOTS)
    ]
    index = index_of(write_shard(chunks))
    assert chunk_span(index, 1, 4) == (len(chunks[0]), sum(map(len, chunks)))


def test_chunk_span_skips_a_missing_slot_in_the_middle_of_a_run():
    payload = b"a" * 10 + b"b" * 20
    shard = assemble(payload, [(0, 10), (MISSING, MISSING), (10, 20)])
    index = parse_index(shard[len(payload) :], 3, PATH, SHARD)
    assert chunk_span(index, 0, 3) == (0, 30)
    assert chunk_span(index, 1, 3) == (10, 30)
    assert chunk_span(index, 1, 2) is None


def test_chunk_span_covers_chunks_out_of_slot_order():
    shard = assemble(b"x" * 60, [(40, 20), (0, 10), (10, 30)])
    index = parse_index(shard[60:], 3, PATH, SHARD)
    assert chunk_span(index, 0, 3) == (0, 60)
    assert chunk_span(index, 0, 1) == (40, 60)


def test_chunk_span_covers_overlapping_chunks():
    shard = assemble(b"x" * 30, [(0, 20), (10, 20)])
    index = parse_index(shard[30:], 2, PATH, SHARD)
    assert chunk_span(index, 0, 2) == (0, 30)


@pytest.mark.parametrize(("first", "stop"), [(-1, 2), (3, 2), (0, SLOTS + 1)])
def test_chunk_span_rejects_slots_outside_the_index(first, stop):
    index = index_of(
        write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    )
    with pytest.raises(ValueError, match="must lie within"):
        chunk_span(index, first, stop)


# decode_chunks


@pytest.mark.parametrize(
    ("dtype", "trailing"),
    [(np.float32, ()), (np.float32, (2,)), (np.uint32, ())],
)
def test_decode_matches_numcodecs_decode(dtype, trailing):
    encoder = make_encoder(dtype, trailing, fill=0)
    values = [
        make_values(CHUNK_ROWS, dtype, trailing, seed=k) for k in range(SLOTS)
    ]
    shard = write_shard([encoder.encode(rows) for rows in values])
    out = np.zeros((SLOTS * CHUNK_ROWS, *trailing), dtype=dtype)
    decode(shard, 0, SLOTS, out, fill=0)
    index = index_of(shard)
    for slot, rows in enumerate(values):
        offset, length = (int(v) for v in index[slot])
        expected = np.frombuffer(
            Zstd().decode(shard[offset : offset + length]), dtype=dtype
        ).reshape(rows.shape)
        got = out[slot * CHUNK_ROWS : (slot + 1) * CHUNK_ROWS]
        assert got.tobytes() == expected.tobytes() == rows.tobytes()


def codec_frame(values, name):
    """Return the frame of one chunk under a codec of the tests."""
    if name == "zstd":
        return bytes(Zstd(level=3, checksum=False).encode(values))
    cname = name.removeprefix("blosc-")
    size = values.dtype.itemsize
    codec = Blosc(cname, 3, Blosc.BITSHUFFLE, 0, typesize=size)
    return bytes(codec.encode(values))


CODECS = ["zstd", "blosc-zstd", "blosc-lz4"]


def decode_frames(frames, name, out, rows=CHUNK_ROWS):
    """Decode a shard of the frames, which lie in slot order, into out."""
    shard = write_shard(frames, slots=len(frames))
    index = index_of(shard, len(frames))
    decode_chunks(
        shard,
        0,
        index,
        0,
        len(frames),
        out,
        0.0,
        rows,
        PATH,
        SHARD,
        codec="zstd" if name == "zstd" else "blosc",
    )


@pytest.mark.parametrize("name", CODECS)
@pytest.mark.parametrize(
    ("dtype", "trailing"),
    [(np.float32, ()), (np.float32, (2,)), (np.int64, ()), (np.uint8, ())],
)
def test_decode_reads_the_frames_of_each_codec(name, dtype, trailing):
    values = [
        make_values(CHUNK_ROWS, dtype, trailing, seed=k) for k in range(3)
    ]
    out = np.zeros((3 * CHUNK_ROWS, *trailing), dtype=dtype)
    decode_frames([codec_frame(rows, name) for rows in values], name, out)
    assert out.tobytes() == np.concatenate(values).tobytes()


@pytest.mark.parametrize("cname", ["zstd", "lz4"])
def test_decode_reads_a_blosc_frame_of_another_shuffle_and_block_size(cname):
    values = make_values(CHUNK_ROWS)
    codec = Blosc(cname, 5, Blosc.SHUFFLE, 64, typesize=4)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    decode_frames([bytes(codec.encode(values))], "blosc-" + cname, out)
    assert out.tobytes() == values.tobytes()


@pytest.mark.parametrize("name", ["blosc-zstd", "blosc-lz4"])
@pytest.mark.parametrize("delta", [-1, 1])
def test_decode_rejects_a_blosc_chunk_of_the_wrong_size(name, delta):
    frame = codec_frame(make_values(CHUNK_ROWS + delta), name)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    expected = 4 * CHUNK_ROWS
    with pytest.raises(
        ValueError,
        match=rf"chunk 0 of shard {SHARD} of array {PATH}.*decodes to "
        rf"{expected + 4 * delta} bytes, expected {expected} bytes",
    ):
        decode_frames([frame], name, out)
    assert (out == 0).all()


@pytest.mark.parametrize("name", ["blosc-zstd", "blosc-lz4"])
@pytest.mark.parametrize("cut", [1, 5, 100])
def test_decode_rejects_a_blosc_frame_cut_short(name, cut):
    frame = codec_frame(make_values(CHUNK_ROWS), name)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(
        ValueError, match=rf"chunk 0 of shard {SHARD} of array {PATH}.*Blosc"
    ):
        decode_frames([frame[:-cut]], name, out)


@pytest.mark.parametrize("name", ["blosc-zstd", "blosc-lz4"])
def test_decode_blosc_frame_decodes_a_sound_frame(name):
    values = make_values(CHUNK_ROWS)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    frame = memoryview(codec_frame(values, name))
    assert decode_blosc_frame(frame, out.view(np.uint8), values.nbytes)
    assert out.tobytes() == values.tobytes()


@pytest.mark.parametrize("delta", [-1, 1])
def test_decode_blosc_frame_refuses_a_chunk_of_the_wrong_size(delta):
    frame = memoryview(
        codec_frame(make_values(CHUNK_ROWS + delta), "blosc-zstd")
    )
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    assert not decode_blosc_frame(frame, out.view(np.uint8), out.nbytes)
    assert (out == 0).all()


@pytest.mark.parametrize("cut", [1, 5, 100])
def test_decode_blosc_frame_refuses_a_frame_cut_short(cut):
    frame = codec_frame(make_values(CHUNK_ROWS), "blosc-zstd")
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    short = memoryview(frame[:-cut])
    assert not decode_blosc_frame(short, out.view(np.uint8), out.nbytes)


@pytest.mark.parametrize("length", [0, 15])
def test_decode_blosc_frame_refuses_a_frame_shorter_than_a_header(length):
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    frame = memoryview(b"b" * length)
    assert not decode_blosc_frame(frame, out.view(np.uint8), out.nbytes)


def test_decode_blosc_frame_refuses_a_target_of_another_size():
    values = make_values(CHUNK_ROWS)
    out = np.zeros(CHUNK_ROWS + 1, dtype=np.float32)
    frame = memoryview(codec_frame(values, "blosc-zstd"))
    assert not decode_blosc_frame(frame, out.view(np.uint8), values.nbytes)


@pytest.mark.parametrize("length", [0, 15])
def test_decode_rejects_a_blosc_chunk_shorter_than_a_header(length):
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="fewer than the 16 of a header"):
        decode_frames([b"b" * length], "blosc-zstd", out)


def test_decode_rejects_bytes_that_are_not_a_blosc_frame():
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="Blosc"):
        decode_frames([b"z" * 40], "blosc-zstd", out)


def test_decode_fills_a_missing_float_chunk_with_nan():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    out = np.zeros(SLOTS * CHUNK_ROWS, dtype=np.float32)
    decode(shard, 0, SLOTS, out)
    assert np.isnan(out[CHUNK_ROWS:]).all()
    assert not np.isnan(out[:CHUNK_ROWS]).any()


def test_decode_fills_a_missing_count_chunk_with_zero():
    encoder = make_encoder(np.uint32, fill=0)
    shard = write_shard([encoder.encode(make_values(CHUNK_ROWS, np.uint32))])
    out = np.ones(SLOTS * CHUNK_ROWS, dtype=np.uint32)
    decode(shard, 0, SLOTS, out, fill=0)
    assert (out[CHUNK_ROWS:] == 0).all()
    assert (out[:CHUNK_ROWS] == make_values(CHUNK_ROWS, np.uint32)).all()


def test_decode_fills_a_run_that_holds_no_chunk():
    shard = write_shard([])
    out = np.zeros(2 * CHUNK_ROWS, dtype=np.float32)
    decode(shard, 1, 3, out)
    assert np.isnan(out).all()


def test_decode_reads_a_run_from_data_that_starts_inside_the_shard():
    encoder = make_encoder()
    values = [make_values(CHUNK_ROWS, seed=k) for k in range(SLOTS)]
    shard = write_shard([encoder.encode(rows) for rows in values])
    out = np.zeros(2 * CHUNK_ROWS, dtype=np.float32)
    decode(shard, 1, 3, out)
    assert out.tobytes() == np.concatenate(values[1:3]).tobytes()


def test_decode_reads_chunks_out_of_slot_order():
    encoder = make_encoder()
    values = [make_values(CHUNK_ROWS, seed=k) for k in range(3)]
    frames = [encoder.encode(rows) for rows in values]
    payload = frames[2] + frames[0] + frames[1]
    entries = [
        (len(frames[2]), len(frames[0])),
        (len(frames[2]) + len(frames[0]), len(frames[1])),
        (0, len(frames[2])),
    ]
    shard = assemble(payload, entries)
    out = np.zeros(3 * CHUNK_ROWS, dtype=np.float32)
    decode(shard, 0, 3, out, slots=3)
    assert out.tobytes() == np.concatenate(values).tobytes()


def test_decode_reads_overlapping_chunks():
    frame = make_encoder().encode(make_values(CHUNK_ROWS))
    shard = assemble(frame, [(0, len(frame)), (0, len(frame))])
    out = np.zeros(2 * CHUNK_ROWS, dtype=np.float32)
    decode(shard, 0, 2, out, slots=2)
    assert out[:CHUNK_ROWS].tobytes() == out[CHUNK_ROWS:].tobytes()
    assert out[:CHUNK_ROWS].tobytes() == make_values(CHUNK_ROWS).tobytes()


def test_decode_writes_only_the_rows_of_the_run():
    encoder = make_encoder()
    shard = write_shard(
        [encoder.encode(make_values(CHUNK_ROWS, seed=k)) for k in range(2)]
    )
    out = np.full(2 * CHUNK_ROWS, -1, dtype=np.float32)
    index = index_of(shard)
    decode_chunks(
        shard[: int(index[0, 1])],
        0,
        index,
        0,
        1,
        out[:CHUNK_ROWS],
        0.0,
        CHUNK_ROWS,
        PATH,
        SHARD,
    )
    assert (out[CHUNK_ROWS:] == -1).all()


@pytest.mark.parametrize("delta", [-1, 1])
def test_decode_rejects_a_chunk_of_one_row_too_few_or_too_many(delta):
    encoder = make_encoder(rows=CHUNK_ROWS + delta)
    frame = encoder.encode(make_values(CHUNK_ROWS + delta))
    shard = assemble(frame, [(0, len(frame))])
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(
        ValueError,
        match=rf"chunk 0 of shard {SHARD} of array {PATH}.*decodes to",
    ):
        decode(shard, 0, 1, out, slots=1)
    assert (out == 0).all()


def test_decode_reads_a_one_byte_content_size():
    encoder = make_encoder(rows=16)
    values = make_values(16)
    frame = encoder.encode(values)
    assert _frame_content_size(memoryview(frame)) == 64
    shard = assemble(frame, [(0, len(frame))])
    out = np.zeros(16, dtype=np.float32)
    decode(shard, 0, 1, out, rows=16, slots=1)
    assert out.tobytes() == values.tobytes()


def raw_frame(data):
    """Return a Zstd frame of one raw block, with no declared content size."""
    header = (len(data) << 3) | 1
    return bytes.fromhex("28b52ffd0058") + header.to_bytes(3, "little") + data


def test_decode_reads_a_frame_with_no_declared_content_size():
    values = make_values(CHUNK_ROWS)
    frame = raw_frame(values.tobytes())
    assert _frame_content_size(memoryview(frame)) is None
    shard = assemble(frame, [(0, len(frame))])
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    decode(shard, 0, 1, out, slots=1)
    assert out.tobytes() == values.tobytes()


def test_decode_rejects_a_frame_with_no_declared_size_and_the_wrong_length():
    frame = raw_frame(make_values(CHUNK_ROWS - 1).tobytes())
    shard = assemble(frame, [(0, len(frame))])
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="decodes to 252 bytes, expected 256"):
        decode(shard, 0, 1, out, slots=1)


@pytest.mark.parametrize("cut", [1, 5, 100])
def test_decode_rejects_a_frame_cut_short(cut):
    frame = make_encoder().encode(make_values(CHUNK_ROWS))
    short = frame[:-cut]
    shard = assemble(short, [(0, len(short))])
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(
        ValueError, match=rf"chunk 0 of shard {SHARD} of array {PATH}.*Zstd"
    ):
        decode(shard, 0, 1, out, slots=1)


def test_decode_rejects_bytes_that_are_not_a_frame():
    shard = assemble(b"z" * 40, [(0, 40)])
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="does not decode as Zstd"):
        decode(shard, 0, 1, out, slots=1)


def test_decode_rejects_a_chunk_that_runs_past_the_data():
    frame = make_encoder().encode(make_values(CHUNK_ROWS))
    index = index_of(
        assemble(frame, [(0, len(frame) + 10)] + [(MISSING, MISSING)] * 3)
    )
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(
        ValueError,
        match=rf"chunk 0 of shard {SHARD} of array {PATH}.*cut short",
    ):
        decode_chunks(frame, 0, index, 0, 1, out, 0.0, CHUNK_ROWS, PATH, SHARD)


def test_decode_rejects_a_chunk_that_starts_before_the_data():
    frame = make_encoder().encode(make_values(CHUNK_ROWS))
    shard = assemble(frame, [(0, len(frame))] + [(MISSING, MISSING)] * 3)
    index = index_of(shard)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="lies at bytes"):
        decode_chunks(frame, 5, index, 0, 1, out, 0.0, CHUNK_ROWS, PATH, SHARD)


@pytest.mark.parametrize(
    "make_out",
    [
        lambda: np.zeros(CHUNK_ROWS + 1, dtype=np.float32),
        lambda: np.zeros(2 * CHUNK_ROWS, dtype=np.float32)[::2],
        lambda: np.frombuffer(bytes(4 * CHUNK_ROWS), dtype=np.float32),
        lambda: np.zeros(CHUNK_ROWS, dtype=">f4"),
    ],
    ids=["rows", "strided", "read-only", "big-endian"],
)
def test_decode_rejects_an_out_array_that_does_not_fit(make_out):
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    index = index_of(shard)
    with pytest.raises(ValueError, match="out must be"):
        decode_chunks(
            shard, 0, index, 0, 1, make_out(), 0.0, CHUNK_ROWS, PATH, SHARD
        )


def test_decode_rejects_slots_outside_the_index():
    shard = write_shard([make_encoder().encode(make_values(CHUNK_ROWS))])
    index = index_of(shard)
    out = np.zeros(CHUNK_ROWS, dtype=np.float32)
    with pytest.raises(ValueError, match="must lie within"):
        decode_chunks(shard, 0, index, 4, 5, out, 0.0, CHUNK_ROWS, PATH, SHARD)


def test_decode_runs_on_several_threads_into_separate_arrays():
    encoder = make_encoder()
    values = [make_values(CHUNK_ROWS, seed=k) for k in range(SLOTS)]
    shard = write_shard([encoder.encode(rows) for rows in values])
    expected = np.concatenate(values).tobytes()
    results = []

    def work():
        out = np.zeros(SLOTS * CHUNK_ROWS, dtype=np.float32)
        decode(shard, 0, SLOTS, out)
        results.append(out.tobytes())

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [expected] * 8


# frame header


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("28b52ffd2007", 7),
        ("28b52ffd600100", 257),
        ("28b52ffda000000100", 65536),
        ("28b52ffde00000000001000000", 2**32),
        ("28b52ffd0058", None),
        ("28b52ffd4158090500", 5 + 256),
        ("28b52ffd62aabb0100", 257),
        ("28b52ffd63aabbccdd0100", 257),
        ("28b52ffd20", None),
        ("28b52ffde00000", None),
        ("0102030405060708", None),
        ("28b52f", None),
    ],
)
def test_frame_content_size_reads_every_header_form(header, expected):
    frame = bytes.fromhex(header)
    assert _frame_content_size(memoryview(frame)) == expected


# decode_chunk


@pytest.mark.parametrize("name", CODECS)
def test_decode_chunk_decodes_one_chunk_at_its_offset(name):
    values = [make_values(CHUNK_ROWS, seed=k) for k in range(3)]
    frames = [codec_frame(rows, name) for rows in values]
    shard = write_shard(frames, slots=3)
    index = index_of(shard, 3)
    codec = "zstd" if name == "zstd" else "blosc"
    offset, length = (int(v) for v in index[1])
    out = np.empty(CHUNK_ROWS, np.float32)
    decode_chunk(
        shard[offset : offset + length],
        offset,
        offset,
        length,
        out,
        codec,
        1,
        PATH,
        SHARD,
    )
    assert out.tobytes() == values[1].tobytes()


def test_decode_chunk_rejects_a_chunk_outside_the_data():
    frame = codec_frame(make_values(CHUNK_ROWS), "zstd")
    out = np.empty(CHUNK_ROWS, np.float32)
    with pytest.raises(
        ValueError, match=rf"chunk 2/1 of shard 3/4 of array {PATH} lies at"
    ):
        decode_chunk(
            frame, 100, 90, len(frame), out, "zstd", (2, 1), PATH, (3, 4)
        )


def test_decode_chunk_names_a_chunk_that_does_not_decode_by_its_coordinates():
    out = np.empty(CHUNK_ROWS, np.float32)
    with pytest.raises(
        ValueError, match=rf"chunk 2/1 of shard 3 of array {PATH}"
    ):
        decode_chunk(bytes(40), 0, 0, 40, out, "zstd", (2, 1), PATH, 3)


def test_decode_chunk_rejects_an_output_that_is_not_contiguous():
    frame = codec_frame(make_values(CHUNK_ROWS), "zstd")
    out = np.empty((CHUNK_ROWS, 2), np.float32)[:, 0]
    with pytest.raises(ValueError, match="C-contiguous"):
        decode_chunk(frame, 0, 0, len(frame), out, "zstd", 0, PATH, SHARD)


# shard index cache

INDEX_512_BYTES = 16 * 512 + 4
KEY = (SHARD,)


class Store:
    """A stand-in for a store that Python can weakly reference."""


class SlottedStore:
    """A stand-in for a store that Python cannot weakly reference."""

    __slots__ = ()


def make_index(slots=512):
    index = np.zeros((slots, 2), dtype=np.uint64)
    index.setflags(write=False)
    return index


def test_cache_returns_the_index_that_it_stores():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    index = make_index()
    cache.put(store, PATH, KEY, index)
    assert cache.get(store, PATH, KEY) is index


def test_cache_returns_none_for_a_key_it_does_not_hold():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    cache.put(store, PATH, KEY, make_index())
    assert cache.get(store, PATH, (SHARD + 1,)) is None
    assert cache.get(store, "other", KEY) is None
    assert cache.get(Store(), PATH, SHARD) is None


def test_cache_keys_a_shard_by_every_coordinate():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    index = make_index()
    cache.put(store, PATH, (1, 0), index)
    assert cache.get(store, PATH, (1, 0)) is index
    assert cache.get(store, PATH, (0, 1)) is None
    assert cache.get(store, PATH, (1,)) is None


def test_cache_counts_8196_bytes_for_an_index_of_512_slots():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    cache.put(store, PATH, KEY, make_index(512))
    assert cache.size_bytes == 8196
    assert len(cache) == 1


def test_cache_replaces_the_index_of_a_key_it_holds():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    cache.put(store, PATH, KEY, make_index(512))
    replacement = make_index(8)
    cache.put(store, PATH, KEY, replacement)
    assert cache.get(store, PATH, KEY) is replacement
    assert cache.size_bytes == 16 * 8 + 4
    assert len(cache) == 1


def test_cache_evicts_the_least_recently_used_entry_over_budget():
    cache = ShardIndexCache(3 * INDEX_512_BYTES)
    store = Store()
    for shard in range(3):
        cache.put(store, PATH, (shard,), make_index())
    assert cache.get(store, PATH, (0,)) is not None
    cache.put(store, PATH, (3,), make_index())
    assert cache.get(store, PATH, (1,)) is None
    assert cache.get(store, PATH, (0,)) is not None
    assert cache.get(store, PATH, (2,)) is not None
    assert cache.get(store, PATH, (3,)) is not None
    assert cache.size_bytes == 3 * INDEX_512_BYTES


def test_cache_evicts_several_small_entries_for_one_large_entry():
    cache = ShardIndexCache(2 * INDEX_512_BYTES)
    store = Store()
    for shard in range(4):
        cache.put(store, PATH, (shard,), make_index(256))
    cache.put(store, PATH, (9,), make_index(512))
    assert cache.size_bytes <= cache.budget_bytes
    assert cache.get(store, PATH, (9,)) is not None
    assert len(cache) == 2


def test_cache_does_not_store_an_index_larger_than_the_budget():
    cache = ShardIndexCache(INDEX_512_BYTES - 1)
    store = Store()
    cache.put(store, PATH, KEY, make_index(512))
    assert cache.get(store, PATH, KEY) is None
    assert cache.size_bytes == 0


def test_cache_stores_nothing_for_a_store_that_has_no_weak_reference():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = SlottedStore()
    cache.put(store, PATH, KEY, make_index())
    assert cache.get(store, PATH, KEY) is None
    assert len(cache) == 0
    assert cache.size_bytes == 0


def test_cache_evicts_every_entry_of_one_store_and_none_of_another():
    cache = ShardIndexCache(100 * INDEX_512_BYTES)
    first, second = Store(), Store()
    for shard in range(3):
        cache.put(first, PATH, (shard,), make_index())
        cache.put(first, "other", (shard,), make_index())
        cache.put(second, PATH, (shard,), make_index())
    cache.evict_store(first)
    assert len(cache) == 3
    assert cache.size_bytes == 3 * INDEX_512_BYTES
    assert cache.get(first, PATH, (0,)) is None
    assert cache.get(second, PATH, (0,)) is not None


def test_cache_evicting_a_store_that_holds_nothing_has_no_effect():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    cache.evict_store(Store())
    assert len(cache) == 0


def test_cache_accepts_a_store_again_after_evicting_it():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    store = Store()
    cache.put(store, PATH, KEY, make_index())
    cache.evict_store(store)
    cache.put(store, PATH, KEY, make_index())
    assert cache.get(store, PATH, KEY) is not None
    del store
    gc.collect()
    assert len(cache) == 0


def test_cache_drops_the_entries_of_a_store_that_is_collected():
    cache = ShardIndexCache(10 * INDEX_512_BYTES)
    kept = Store()
    cache.put(kept, PATH, KEY, make_index())
    store = Store()
    cache.put(store, PATH, KEY, make_index())
    cache.put(store, PATH, (SHARD + 1,), make_index())
    del store
    gc.collect()
    assert len(cache) == 1
    assert cache.size_bytes == INDEX_512_BYTES
    assert cache.get(kept, PATH, KEY) is not None


def test_cache_never_returns_the_entry_of_a_collected_store_to_a_new_one():
    cache = ShardIndexCache(100 * INDEX_512_BYTES)
    for _ in range(50):
        store = Store()
        assert cache.get(store, PATH, KEY) is None
        cache.put(store, PATH, KEY, make_index())
        del store
    gc.collect()
    assert len(cache) == 0


def test_cache_stays_within_the_budget_under_32_threads():
    budget = 40 * INDEX_512_BYTES
    cache = ShardIndexCache(budget)
    stores = [Store() for _ in range(4)]
    index = make_index()
    errors = []
    deadline = time.monotonic() + 1.0

    def work(seed):
        rng = np.random.default_rng(seed)
        try:
            while time.monotonic() < deadline:
                for key in rng.integers(0, 10_000, 200):
                    store = stores[int(key) % len(stores)]
                    if rng.random() < 0.5:
                        cache.put(store, PATH, (int(key),), index)
                    else:
                        cache.get(store, PATH, (int(key),))
                    if key % 97 == 0:
                        cache.evict_store(store)
                    assert cache.size_bytes <= budget
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert cache.size_bytes <= budget
    assert cache.size_bytes == len(cache) * INDEX_512_BYTES
