"""Streaming writer for the ZEP2 sharded arrays of a bundle.

A shard is the encoded inner chunks in chunk order, then an index with one
(offset, length) pair of little-endian uint64 per chunk slot, then the CRC-32C
of the index as a little-endian uint32. A slot that holds no chunk reads
(2^64 - 1, 2^64 - 1). Every chunk is the little-endian bytes of its rows,
compressed with Zstd and no frame checksum, or with Blosc. These are the bytes
that zarr writes for an array with the sharding codec over the bytes codec and
the zstd or blosc codec, the crc32c index codec, and the index at the end.

The chunks of a shard arrive in order, so a shard file grows by one chunk at a
time and an array holds one partial chunk in memory. An array whose chunks span
several columns collects the rows of each column and appends one time slot of
chunks at a time.
"""

import struct
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import google_crc32c
import numpy as np
import numpy.typing as npt
from numcodecs.blosc import Blosc
from numcodecs.zstd import Zstd

from timeseries_zarr.constants import ENCODE_GROUP_BYTES

_MISSING = 2**64 - 1
_CHECKSUM_BYTES = 4


class ShardSink(Protocol):
    """Destination of the bytes of one shard."""

    def append(self, data: bytes) -> None:
        """Add data after the bytes already appended."""
        ...

    def close(self) -> None:
        """Finish the shard. No call follows."""
        ...


class FileShardSink:
    """Appends the bytes of one shard to a file.

    The file opens for each append and closes before the append returns, so a
    sink holds no file descriptor between calls. The first append creates the
    file and its parent directories, and replaces an existing file.
    """

    def __init__(self, path: Path) -> None:
        """Name the file. Nothing touches the disk until the first append.

        Args:
            path: The path of the shard file.
        """
        self._path = path
        self._started = False

    def append(self, data: bytes) -> None:
        """Add data to the end of the file."""
        if not self._started:
            self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("ab" if self._started else "wb") as file:
            file.write(data)
        self._started = True

    def close(self) -> None:
        """Finish the shard. The sink holds no open file."""


class BufferShardSink:
    """Collects the bytes of one shard and hands them over on close."""

    def __init__(self, save: Callable[[bytes], None]) -> None:
        """Set the function that receives the whole shard.

        Args:
            save: Called once, from close, with the bytes of the shard.
        """
        self._save = save
        self._parts: list[bytes] = []

    def append(self, data: bytes) -> None:
        """Keep data after the bytes already kept."""
        self._parts.append(data)

    def close(self) -> None:
        """Call save with the joined bytes and drop them."""
        data = b"".join(self._parts)
        self._parts = []
        self._save(data)


class AppendBudget:
    """Bounds the bytes that a group of batched sinks holds unwritten.

    When an append takes the bytes held past the limit, the sink that holds
    the most passes its bytes on, until the total is within the limit. The
    sinks of one budget are used from one thread at a time.
    """

    def __init__(self, limit: int) -> None:
        """Set the limit.

        Args:
            limit: The most bytes held after an append returns.

        Raises:
            ValueError: If limit is negative.
        """
        if limit < 0:
            raise ValueError(f"limit must be 0 or more, got {limit}")
        self._limit = limit
        self._held = 0
        self._sinks: set[BatchedShardSink] = set()

    @property
    def held(self) -> int:
        """The bytes appended to the sinks and not yet passed on."""
        return self._held

    def hold(self, sink: "BatchedShardSink", size: int) -> None:
        """Count size more bytes in sink, then flush sinks to the limit."""
        self._sinks.add(sink)
        self._held += size
        while self._held > self._limit:
            max(self._sinks, key=lambda other: other.held).flush()

    def release(self, sink: "BatchedShardSink", size: int) -> None:
        """Stop counting the size bytes that sink has passed on."""
        self._held -= size
        self._sinks.discard(sink)


class BatchedShardSink:
    """Holds appended bytes and passes them to a sink in fewer appends.

    The bytes pass on in order when the budget runs out and on close, so the
    sink receives the bytes appended.
    """

    def __init__(self, sink: ShardSink, budget: AppendBudget) -> None:
        """Wrap sink.

        Args:
            sink: Where the bytes go.
            budget: The limit shared with the other sinks of a writer.
        """
        self._sink = sink
        self._budget = budget
        self._parts: list[bytes] = []
        self._held = 0

    @property
    def held(self) -> int:
        """The bytes appended and not yet passed on."""
        return self._held

    def append(self, data: bytes) -> None:
        """Hold data after the bytes already appended."""
        self._parts.append(data)
        self._held += len(data)
        self._budget.hold(self, len(data))

    def flush(self) -> None:
        """Pass the bytes held to the sink in one append."""
        if not self._parts:
            return
        data = b"".join(self._parts)
        self._parts = []
        self._held = 0
        self._budget.release(self, len(data))
        self._sink.append(data)

    def close(self) -> None:
        """Pass the bytes held to the sink, then close it."""
        self.flush()
        self._sink.close()


@dataclass(frozen=True)
class ChunkCodec:
    """The compression of every inner chunk of an array.

    A zstd chunk has no frame checksum. A blosc chunk uses bitshuffle, the
    automatic block size, and a typesize equal to the item size.

    Attributes:
        name: The compression codec that follows the bytes codec.
        level: The compression level of the codec.
        cname: The compressor inside blosc, None for zstd.
    """

    name: Literal["zstd", "blosc"]
    level: int
    cname: Literal["zstd", "lz4"] | None = None

    def __post_init__(self) -> None:
        """Raise unless cname is set exactly for blosc.

        Raises:
            ValueError: A blosc codec has no cname, or a zstd codec has one.
        """
        if (self.name == "blosc") != (self.cname is not None):
            raise ValueError(
                f"cname must be zstd or lz4 for blosc and None for zstd, got "
                f"{self.cname!r} for {self.name}"
            )

    def encoder(self, itemsize: int) -> Zstd | Blosc:
        """Return the numcodecs codec that encodes a chunk of this codec.

        Args:
            itemsize: The bytes of one element of the array.
        """
        if self.name == "zstd":
            return Zstd(level=self.level, checksum=False)
        return Blosc(
            self.cname,
            self.level,
            Blosc.BITSHUFFLE,
            blocksize=0,
            typesize=itemsize,
        )


@dataclass(frozen=True)
class ShardLayout:
    """The shape and encoding of one sharded array, as the shard writer needs it.

    Attributes:
        dtype: The element type. Chunks are stored little-endian.
        chunk_rows: The rows of one inner chunk.
        chunks_per_shard: The inner chunks of a full shard.
        trailing_shape: The shape of one row. Empty for a rank-1 array.
        length: The rows of the array. The last chunk pads to chunk_rows with
            fill_value, and the chunks of the last shard past the array end
            are missing.
        codec: The compression of every chunk.
        fill_value: The value that pads a short last chunk.
        open_sink: Returns the sink of the shard with the given index along
            axis 0.
    """

    dtype: np.dtype[np.generic]
    chunk_rows: int
    chunks_per_shard: int
    trailing_shape: tuple[int, ...]
    length: int
    codec: ChunkCodec
    fill_value: float
    open_sink: Callable[[int], ShardSink]

    @property
    def chunk_count(self) -> int:
        """The chunks that hold rows, the last one possibly short."""
        return -(-self.length // self.chunk_rows)


class ChunkEncoder:
    """Encodes one inner chunk as the bytes codec then its compression."""

    def __init__(self, layout: ShardLayout) -> None:
        """Build the encoder of an array.

        Args:
            layout: The layout of the array.
        """
        self._chunk_shape = (layout.chunk_rows, *layout.trailing_shape)
        self._dtype = layout.dtype.newbyteorder("<")
        self._fill_value = layout.fill_value
        self._codec = layout.codec.encoder(self._dtype.itemsize)

    def encode(self, rows: npt.NDArray[np.generic]) -> bytes:
        """Return the stored bytes of one chunk.

        Args:
            rows: The rows of the chunk, at most chunk_rows of them. A shorter
                block pads with the fill value to a whole chunk.

        Raises:
            ValueError: If rows has more than chunk_rows rows or a different
                trailing shape.
        """
        if rows.shape[1:] != self._chunk_shape[1:]:
            raise ValueError(
                f"a chunk row has shape {self._chunk_shape[1:]}, "
                f"got {rows.shape[1:]}"
            )
        if rows.shape[0] > self._chunk_shape[0]:
            raise ValueError(
                f"a chunk holds at most {self._chunk_shape[0]} rows, "
                f"got {rows.shape[0]}"
            )
        if rows.shape[0] < self._chunk_shape[0]:
            padded = np.full(self._chunk_shape, self._fill_value, self._dtype)
            padded[: rows.shape[0]] = rows
            rows = padded
        return bytes(
            self._codec.encode(np.ascontiguousarray(rows, dtype=self._dtype))
        )


class ShardWriter:
    """Writes one shard, one encoded chunk at a time."""

    def __init__(self, sink: ShardSink, slots: int) -> None:
        """Start a shard.

        Args:
            sink: Where the bytes go.
            slots: The chunk slots of the shard.
        """
        self._sink = sink
        self._slots = slots
        self._lengths: list[int] = []

    def append(self, chunk: bytes) -> None:
        """Add the next chunk in chunk order.

        Raises:
            ValueError: If every slot already holds a chunk.
        """
        if len(self._lengths) == self._slots:
            raise ValueError(f"a shard holds at most {self._slots} chunks")
        self._sink.append(chunk)
        self._lengths.append(len(chunk))

    def close(self) -> None:
        """Write the index and its checksum, then close the sink.

        A slot after the last appended chunk is marked missing.
        """
        index = np.full((self._slots, 2), _MISSING, dtype="<u8")
        offset = 0
        for slot, length in enumerate(self._lengths):
            index[slot] = (offset, length)
            offset += length
        index_bytes = index.tobytes()
        checksum = google_crc32c.value(index_bytes)
        self._sink.append(index_bytes + struct.pack("<I", checksum))
        self._sink.close()


class ArrayWriter:
    """Writes the shards of one array from blocks of rows of any length."""

    def __init__(
        self,
        layout: ShardLayout,
        executor: Executor | None = None,
        budget: AppendBudget | None = None,
    ) -> None:
        """Start an array.

        Args:
            layout: The layout of the array.
            executor: Encodes the chunks of one push in groups of at least
                ENCODE_GROUP_BYTES. The caller of push may run on a worker of
                the executor while another worker is idle. Chunks encode in
                the calling thread when None.
            budget: Holds encoded chunks and passes them to each shard sink
                in fewer appends. Each chunk passes on as it is appended when
                None.
        """
        self._layout = layout
        self._encoder = ChunkEncoder(layout)
        self._executor = executor
        self._budget = budget
        self._partial = np.empty(
            (layout.chunk_rows, *layout.trailing_shape), dtype=layout.dtype
        )
        self._partial_rows = 0
        self._rows = 0
        self._chunks = 0
        self._shard: ShardWriter | None = None
        chunk_bytes = max(1, self._partial.nbytes)
        self._group_chunks = max(1, -(-ENCODE_GROUP_BYTES // chunk_bytes))

    def push(self, rows: npt.NDArray[np.generic]) -> None:
        """Add the next rows of the array.

        Every complete chunk is encoded and appended to its shard before the
        call returns. At most one partial chunk stays in memory.

        Args:
            rows: Rows with the dtype and trailing shape of the layout.

        Raises:
            ValueError: If rows has another dtype or trailing shape, or the
                array would pass its length.
        """
        layout = self._layout
        if rows.dtype != layout.dtype:
            raise ValueError(
                f"rows must have dtype {layout.dtype}, got {rows.dtype}"
            )
        if rows.shape[1:] != layout.trailing_shape:
            raise ValueError(
                f"a row has shape {layout.trailing_shape}, got {rows.shape[1:]}"
            )
        if self._rows + rows.shape[0] > layout.length:
            raise ValueError(
                f"the array has {layout.length} rows, got "
                f"{self._rows + rows.shape[0]}"
            )
        self._rows += rows.shape[0]
        chunk_rows = layout.chunk_rows
        complete: list[npt.NDArray[np.generic]] = []
        start = 0
        if self._partial_rows:
            take = min(chunk_rows - self._partial_rows, rows.shape[0])
            self._partial[self._partial_rows : self._partial_rows + take] = (
                rows[:take]
            )
            self._partial_rows += take
            start = take
            if self._partial_rows < chunk_rows:
                return
            complete.append(self._partial.copy())
            self._partial_rows = 0
        while rows.shape[0] - start >= chunk_rows:
            complete.append(rows[start : start + chunk_rows])
            start += chunk_rows
        tail = rows.shape[0] - start
        self._partial[:tail] = rows[start:]
        self._partial_rows = tail
        self._append(self._encode(complete))

    def finish(self) -> None:
        """Pad and write the last chunk, then close the last shard.

        Raises:
            ValueError: If the rows pushed are fewer than the layout length.
        """
        if self._rows != self._layout.length:
            raise ValueError(
                f"the array has {self._layout.length} rows, got {self._rows}"
            )
        if self._partial_rows:
            last = self._encoder.encode(self._partial[: self._partial_rows])
            self._partial_rows = 0
            self._append([last])
        if self._shard is not None:
            self._shard.close()
            self._shard = None

    def _encode(self, chunks: Sequence[npt.NDArray[np.generic]]) -> list[bytes]:
        """Encode whole chunks in order, in groups on the executor when set."""
        if self._executor is None or len(chunks) <= self._group_chunks:
            return [self._encoder.encode(chunk) for chunk in chunks]
        size = self._group_chunks
        groups = [chunks[i : i + size] for i in range(0, len(chunks), size)]
        encoded: list[bytes] = []
        for group in self._executor.map(self._encode_group, groups):
            encoded.extend(group)
        return encoded

    def _encode_group(
        self, chunks: Sequence[npt.NDArray[np.generic]]
    ) -> list[bytes]:
        """Encode one group of whole chunks."""
        return [self._encoder.encode(chunk) for chunk in chunks]

    def _append(self, encoded: Sequence[bytes]) -> None:
        """Add encoded chunks to their shards, opening and closing shards."""
        layout = self._layout
        for chunk in encoded:
            if self._shard is None:
                sink = layout.open_sink(self._chunks // layout.chunks_per_shard)
                if self._budget is not None:
                    sink = BatchedShardSink(sink, self._budget)
                self._shard = ShardWriter(sink, layout.chunks_per_shard)
            self._shard.append(chunk)
            self._chunks += 1
            if self._chunks % layout.chunks_per_shard == 0:
                self._shard.close()
                self._shard = None


class RowWriter(Protocol):
    """Takes the rows of one column of an array and closes it when done."""

    def push(self, rows: npt.NDArray[np.generic]) -> None:
        """Add the next rows of the column."""
        ...

    def finish(self) -> None:
        """Finish the column. No push follows."""
        ...


@dataclass(frozen=True)
class TimeShardLayout:
    """The shape and encoding of an array whose chunks span several channels.

    The array has shape (length, columns, *trailing_shape). A chunk holds
    chunk_rows rows and chunk_columns columns. A shard holds slots_per_shard
    time slots, and a slot is the row of chunks across every column. The
    columns pad with fill_value up to a whole number of chunks. Inside a shard
    the chunks lie in slot order, then in order of their first column.

    Attributes:
        dtype: The element type. Chunks are stored little-endian.
        chunk_rows: The rows of one inner chunk.
        chunk_columns: The columns of one inner chunk.
        columns: The columns of the array.
        slots_per_shard: The time slots of a full shard.
        trailing_shape: The axes after the column axis. Empty for none.
        length: The rows of the array. The last chunk row pads to chunk_rows
            with fill_value, and the slots of the last shard past the array
            end are missing.
        codec: The compression of every chunk.
        fill_value: The value that pads a short chunk.
        open_sink: Returns the sink of the shard with the given index along
            axis 0.
    """

    dtype: np.dtype[np.generic]
    chunk_rows: int
    chunk_columns: int
    columns: int
    slots_per_shard: int
    trailing_shape: tuple[int, ...]
    length: int
    codec: ChunkCodec
    fill_value: float
    open_sink: Callable[[int], ShardSink]

    @property
    def chunks_per_slot(self) -> int:
        """The chunks of one slot, which span every column."""
        return -(-self.columns // self.chunk_columns)

    @property
    def slot_count(self) -> int:
        """The slots that hold rows, the last one possibly short."""
        return -(-self.length // self.chunk_rows)


@dataclass
class _ColumnState:
    """The rows of one column that do not yet fill a slot."""

    partial: npt.NDArray[np.generic] | None = None
    filled: int = 0
    slot: int = 0
    rows: int = 0


@dataclass
class _SlotState:
    """The chunks of one slot that wait for the rest of it."""

    cells: dict[int, npt.NDArray[np.generic]] = field(default_factory=dict)
    counts: dict[int, int] = field(default_factory=dict)
    encoded: dict[int, bytes] = field(default_factory=dict)


type _Job = tuple[int, int, list[npt.NDArray[np.generic]]]


class TimeSlotWriter:
    """Writes the shards of an array from the rows of its columns.

    Each column delivers its rows in order, and the columns may advance at
    different speeds from several threads. A chunk is encoded as soon as every
    column it spans holds a whole slot of rows. A slot is appended to its
    shard when it and every slot before it is encoded, so the shard bytes do
    not depend on the order or the split of the pushes.
    """

    def __init__(self, layout: TimeShardLayout) -> None:
        """Start an array.

        Args:
            layout: The layout of the array.
        """
        self._layout = layout
        chunk_layout = ShardLayout(
            dtype=layout.dtype,
            chunk_rows=layout.chunk_rows,
            chunks_per_shard=layout.slots_per_shard * layout.chunks_per_slot,
            trailing_shape=(layout.chunk_columns, *layout.trailing_shape),
            length=layout.length,
            codec=layout.codec,
            fill_value=layout.fill_value,
            open_sink=layout.open_sink,
        )
        self._encoder = ChunkEncoder(chunk_layout)
        self._chunks_per_shard = chunk_layout.chunks_per_shard
        self._lock = threading.Lock()
        self._columns = [_ColumnState() for _ in range(layout.columns)]
        self._slots: dict[int, _SlotState] = {}
        self._next_slot = 0
        self._shard: ShardWriter | None = None

    @property
    def pending_slots(self) -> int:
        """The slots that hold a whole column of rows and are not appended."""
        with self._lock:
            return len(self._slots)

    def push(self, column: int, rows: npt.NDArray[np.generic]) -> None:
        """Add the next rows of one column.

        Every chunk that this completes is encoded and, once the slots before
        it are encoded, appended to its shard before the call returns. Rows
        of the slot after that stay in memory until the slot fills.

        Args:
            column: The column of rows, from 0 up to the layout columns.
            rows: Rows with the dtype and trailing shape of the layout.

        Raises:
            ValueError: If column is out of range, rows has another dtype or
                trailing shape, or the column would pass the layout length.
        """
        layout = self._layout
        if not 0 <= column < layout.columns:
            raise ValueError(
                f"column must be from 0 to {layout.columns - 1}, got {column}"
            )
        if rows.dtype != layout.dtype:
            raise ValueError(
                f"rows must have dtype {layout.dtype}, got {rows.dtype}"
            )
        if rows.shape[1:] != layout.trailing_shape:
            raise ValueError(
                f"a row has shape {layout.trailing_shape}, got {rows.shape[1:]}"
            )
        with self._lock:
            state = self._columns[column]
            if state.rows + rows.shape[0] > layout.length:
                raise ValueError(
                    f"column {column} has {layout.length} rows, got "
                    f"{state.rows + rows.shape[0]}"
                )
            jobs = self._take(column, rows)
        self._store_all(jobs)

    def finish(self) -> None:
        """Pad and write the last slot, then close the last shard.

        Raises:
            ValueError: If a column holds fewer rows than the layout length.
        """
        layout = self._layout
        with self._lock:
            for column, state in enumerate(self._columns):
                if state.rows != layout.length:
                    raise ValueError(
                        f"column {column} has {layout.length} rows, got "
                        f"{state.rows}"
                    )
            jobs: list[_Job] = []
            for column, state in enumerate(self._columns):
                if state.filled:
                    assert state.partial is not None
                    cell = state.partial[: state.filled]
                    state.partial, state.filled = None, 0
                    jobs += self._complete(column, state.slot, cell)
        self._store_all(jobs)
        with self._lock:
            if self._shard is not None:
                self._shard.close()
                self._shard = None

    def _take(self, column: int, rows: npt.NDArray[np.generic]) -> list[_Job]:
        """Keep rows in the column and return the chunks that they complete.

        The caller holds the lock.
        """
        layout = self._layout
        state = self._columns[column]
        state.rows += rows.shape[0]
        jobs: list[_Job] = []
        position = 0
        while position < rows.shape[0]:
            if state.partial is None:
                state.partial = np.empty(
                    (layout.chunk_rows, *layout.trailing_shape),
                    dtype=layout.dtype,
                )
            take = min(
                layout.chunk_rows - state.filled, rows.shape[0] - position
            )
            state.partial[state.filled : state.filled + take] = rows[
                position : position + take
            ]
            state.filled += take
            position += take
            if state.filled == layout.chunk_rows:
                cell, state.partial, state.filled = state.partial, None, 0
                jobs += self._complete(column, state.slot, cell)
                state.slot += 1
        return jobs

    def _complete(
        self, column: int, slot: int, cell: npt.NDArray[np.generic]
    ) -> list[_Job]:
        """Add the rows of one column to a slot and return the chunks it fills.

        The caller holds the lock.
        """
        layout = self._layout
        group = layout.chunk_columns
        entry = self._slots.setdefault(slot, _SlotState())
        entry.cells[column] = cell
        chunk = column // group
        entry.counts[chunk] = entry.counts.get(chunk, 0) + 1
        first = chunk * group
        stop = min(first + group, layout.columns)
        if entry.counts[chunk] < stop - first:
            return []
        return [(slot, chunk, [entry.cells.pop(c) for c in range(first, stop)])]

    def _store_all(self, jobs: list[_Job]) -> None:
        """Encode chunks outside the lock, then append the slots they finish."""
        for slot, chunk, cells in jobs:
            data = self._encode(cells)
            with self._lock:
                self._slots[slot].encoded[chunk] = data
                self._drain()

    def _encode(self, cells: list[npt.NDArray[np.generic]]) -> bytes:
        """Stack the rows of adjacent columns into one padded chunk."""
        layout = self._layout
        block = np.full(
            (layout.chunk_rows, layout.chunk_columns, *layout.trailing_shape),
            layout.fill_value,
            dtype=layout.dtype,
        )
        for offset, cell in enumerate(cells):
            block[: cell.shape[0], offset] = cell
        return self._encoder.encode(block)

    def _drain(self) -> None:
        """Append the lowest slot while it is encoded.

        The caller holds the lock.
        """
        layout = self._layout
        while True:
            entry = self._slots.get(self._next_slot)
            if entry is None or len(entry.encoded) < layout.chunks_per_slot:
                return
            if self._shard is None:
                sink = layout.open_sink(
                    self._next_slot // layout.slots_per_shard
                )
                self._shard = ShardWriter(sink, self._chunks_per_shard)
            for chunk in range(layout.chunks_per_slot):
                self._shard.append(entry.encoded[chunk])
            del self._slots[self._next_slot]
            self._next_slot += 1
            if self._next_slot % layout.slots_per_shard == 0:
                self._shard.close()
                self._shard = None


class ColumnWriter:
    """Pushes the rows of one column of a TimeSlotWriter."""

    def __init__(self, writer: TimeSlotWriter, column: int) -> None:
        """Bind column of writer.

        Args:
            writer: The writer that the columns of an array share.
            column: The column that this writer pushes.
        """
        self._writer = writer
        self._column = column

    def push(self, rows: npt.NDArray[np.generic]) -> None:
        """Add the next rows of the column."""
        self._writer.push(self._column, rows)

    def finish(self) -> None:
        """Do nothing. TimeSlotWriter.finish closes the array."""
