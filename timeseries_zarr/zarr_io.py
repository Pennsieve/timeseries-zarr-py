"""Zarr v3 calls for the writer and the reader."""

import contextlib
import json
import operator
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Final, NamedTuple, cast
from urllib.parse import urlsplit
from urllib.request import url2pathname

import numpy as np
import numpy.typing as npt
import zarr
from zarr import Array, Group
from zarr.abc.store import RangeByteRequest, Store, SuffixByteRequest
from zarr.buffer import default_buffer_prototype
from zarr.codecs import BloscCodec, BytesCodec, Crc32cCodec, ShardingCodec
from zarr.codecs.zstd import ZstdCodec
from zarr.core.array import AsyncArray
from zarr.core.chunk_key_encodings import DefaultChunkKeyEncoding
from zarr.core.common import JSON
from zarr.core.dtype import parse_data_type
from zarr.core.group import AsyncGroup, GroupMetadata
from zarr.core.metadata import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.errors import GroupNotFoundError
from zarr.storage import FsspecStore, LocalStore, StorePath, WrapperStore
from zarr.storage._common import make_store_path

from timeseries_zarr.constants import (
    READ_WORKERS,
    SHARD_INDEX_CACHE_BYTES,
    SHARD_INDEX_PREFETCH_BYTES,
    SPLIT_DECODE_CHUNKS,
    SPLIT_DECODE_GROUPS,
    ZARR_METADATA_FILE,
)
from timeseries_zarr.extras import missing_extra_message
from timeseries_zarr.read_plan import (
    ByteRange,
    ShardPlan,
    batch_ranges,
    nearest_shards,
    plan_shard,
)
from timeseries_zarr.read_pool import run_tasks, run_together
from timeseries_zarr.shard_read import (
    ShardCoordinates,
    ShardIndex,
    ShardIndexCache,
    decode_blosc_frame,
    decode_chunk,
    parse_index,
)
from timeseries_zarr.shards import (
    BufferShardSink,
    ChunkCodec,
    FileShardSink,
    ShardLayout,
    ShardSink,
    TimeShardLayout,
)
from timeseries_zarr.store_read import Fetched, ObjectRequest, get_objects

# Handle types the other modules use to name what they pass and get.
type ZarrGroup = Group
type ZarrArray = Array[Any]
type ArrayLike = ZarrArray | ArrayHandle
type RowsRequest = (
    tuple[ArrayLike | ChannelArray, int, int]
    | tuple[ArrayLike, int, int, int, int]
)
type BundleLocation = str | Path | Store | StorePath
type NodeMetadata = GroupMetadata | ArrayV3Metadata

_LOCAL_HOSTS = ("", "localhost")
_LOCAL_PROTOCOLS = frozenset({"file", "local"})
_FSSPEC = "fsspec"
_ZARR_FORMAT: Final = 3
_REMOTE_EXTRA = "remote"
_INDEX_ENTRY_BYTES = 16
_INDEX_CHECKSUM_BYTES = 4
_LAYOUT_ATTRIBUTE = "_tsz_read_layout"
_UNSET = object()
_BUILD_LOCK = threading.Lock()
_SHARD_INDEXES = ShardIndexCache(SHARD_INDEX_CACHE_BYTES)


class ArrayHandle:
    """A v3 array of an open bundle that builds its zarr object on first use.

    The handle takes its shape and dtype from the metadata document, so a
    bundle with many arrays opens without parsing each document through zarr.
    A reader calls zarr_array to get the zarr array.

    Attributes:
        path: The path of the array in its store.
        shape: The length of each axis.
        dtype: The element type.
    """

    __slots__ = ("_array", "_document", "_store_path", "dtype", "path", "shape")

    def __init__(
        self, store_path: StorePath, path: str, document: Mapping[str, Any]
    ) -> None:
        """Wrap the metadata document of the array at path below store_path.

        Args:
            store_path: The StorePath of the root group of the bundle.
            path: The path of the array below the root group.
            document: The zarr.json document of the array.

        Raises:
            ValueError: If the document is not a Zarr v3 array. A document
                that holds an unparsed shape or data type raises the error
                of zarr.
        """
        if document.get("zarr_format") != _ZARR_FORMAT or (
            document.get("node_type") != "array"
        ):
            raise ValueError(
                f"{path} must be a Zarr v3 array document, got zarr_format "
                f"{document.get('zarr_format')!r} and node_type "
                f"{document.get('node_type')!r}"
            )
        self.path = path
        self._store_path = store_path
        self._document = document
        self._array: ZarrArray | None = None
        shape = document.get("shape")
        if (
            isinstance(shape, list)
            and all(type(extent) is int and extent >= 0 for extent in shape)
            and isinstance(document.get("data_type"), str)
        ):
            self.shape: tuple[int, ...] = tuple(shape)
            self.dtype: np.dtype[Any] = parse_data_type(
                document["data_type"], zarr_format=_ZARR_FORMAT
            ).to_native_dtype()
        else:
            # zarr reads any other document and names what is wrong.
            array = self.zarr
            self.shape = array.shape
            self.dtype = np.dtype(array.dtype)

    @property
    def ndim(self) -> int:
        """The number of axes."""
        return len(self.shape)

    @property
    def zarr(self) -> ZarrArray:
        """The zarr array, built on the first call and kept."""
        array = self._array
        if array is None:
            with _BUILD_LOCK:
                array = self._array
                if array is None:
                    metadata = ArrayV3Metadata.from_dict(dict(self._document))
                    array = Array(
                        AsyncArray(
                            metadata=metadata,
                            store_path=self._store_path / self.path,
                        )
                    )
                    self._array = array
        return array

    def __getitem__(self, key: slice) -> npt.NDArray[Any]:
        """Return the rows of the zarr array that key selects."""
        return np.asarray(self.zarr[key])

    def __repr__(self) -> str:
        """Return the path, shape, and dtype."""
        return (
            f"ArrayHandle({self.path!r}, shape={self.shape}, "
            f"dtype={self.dtype})"
        )


def zarr_array(array: ArrayLike) -> ZarrArray:
    """Return the zarr array of array, which may be an ArrayHandle."""
    return array.zarr if isinstance(array, ArrayHandle) else array


@dataclass(frozen=True, slots=True)
class ReadLayout:
    """How read_rows decodes the shards of an array itself.

    An array with a channel axis has chunks or shards that split axis 1. Its
    index lists the chunks of a shard in slot-major order: the chunk at row
    slot s and chunk column k has entry s * column_slots + k. Any other array
    has one chunk column and column_slots 1.

    Attributes:
        path: The path of the array in its store.
        dtype: The element type.
        codec: The compression of every inner chunk.
        chunk_rows: The rows of one inner chunk.
        chunks_per_shard: The row slots of one shard.
        trailing_shape: The shape of one row, or with a channel axis, of one
            row of one channel.
        length: The rows of the array.
        fill_value: The value of a row that no chunk holds.
        shard_path: The store path of the shard object at given shard
            coordinates. The coordinates are the shard number along axis 0,
            then with a channel axis the shard number along axis 1.
        channel_axis: Whether axis 1 is a channel axis that chunks or shards
            split.
        columns: The length of the channel axis, or 1 without one.
        chunk_columns: The channels of one inner chunk, or 1 without a
            channel axis.
        column_slots: The chunk columns of one shard.
    """

    path: str
    dtype: np.dtype[Any]
    codec: ChunkCodec
    chunk_rows: int
    chunks_per_shard: int
    trailing_shape: tuple[int, ...]
    length: int
    fill_value: Any
    shard_path: Callable[[ShardCoordinates], StorePath]
    channel_axis: bool = False
    columns: int = 1
    chunk_columns: int = 1
    column_slots: int = 1


def open_group(path: Path, attrs: dict[str, object] | None = None) -> Group:
    """Create or open the Zarr v3 group rooted at a local filesystem path.

    Creates the directory and group metadata when path is empty or absent, and
    opens the existing group in place otherwise.

    Args:
        path: The local directory of the group.
        attrs: The attributes of the group, stored verbatim when the group is
            created. Ignored when the group already exists, so reopening a
            bundle never rewrites its root attributes.
    """
    return zarr.open_group(
        store=LocalStore(path),
        mode="a",
        zarr_format=3,
        attributes=cast("dict[str, JSON] | None", attrs),
    )


def create_group_with_attrs(
    parent: Group, name: str, attrs: dict[str, object]
) -> Group:
    """Create a named child group under parent carrying the given attributes.

    The child sits directly beneath parent and shares its store.

    Args:
        parent: The group to create the child in.
        name: The name of the child group.
        attrs: The attributes of the child, stored verbatim and unprefixed in
            its zarr.json.
    """
    return parent.create_group(name, attributes=attrs)


def create_array(
    group: Group,
    name: str,
    shape: tuple[int, ...],
    dtype: npt.DTypeLike,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...],
    attrs: dict[str, object],
    codec: ChunkCodec,
    *,
    dimension_names: Sequence[str | None] | None = None,
) -> Array[Any]:
    """Create a v3 sharded array under group with attributes.

    The ZEP2 sharding codec splits each outer shard into inner chunks. Every
    shard written to the array reaches disk, including a shard whose values
    all equal the fill value, so a reader never meets a missing shard key.
    The bytes codec declares little-endian order. Zarr omits the setting for a
    one-byte dtype.

    A float array declares NaN as its fill value and any other dtype 0. The
    fill is what Zarr serves for a chunk nobody wrote, and the format defines
    NaN as no data. Zarr's own default for a float array is 0.0, which would
    read an unwritten chunk as a flat zero signal.

    Args:
        group: The group to create the array in.
        name: The name of the array.
        shape: The shape of the array.
        dtype: The element type of the array.
        chunk_shape: The shape of an inner chunk. It must divide shard_shape
            along each axis.
        shard_shape: The shape of an outer shard.
        attrs: The attributes of the array, stored verbatim in its zarr.json.
        codec: The compression of the inner chunks.
        dimension_names: One name for each axis, with None for an axis that
            has no name. Omitted when None.

    Raises:
        ValueError: If dimension_names does not have one entry per axis.
    """
    is_float = np.issubdtype(np.dtype(dtype), np.floating)
    return group.create_array(
        name=name,
        shape=shape,
        dtype=dtype,
        chunks=chunk_shape,
        shards=shard_shape,
        compressors=_compressor_metadata(codec, np.dtype(dtype).itemsize),
        serializer=BytesCodec(endian="little"),
        attributes=cast("dict[str, JSON]", attrs),
        fill_value=float("nan") if is_float else 0,
        dimension_names=dimension_names,
        config={"write_empty_chunks": True},
    )


def _compressor_metadata(
    codec: ChunkCodec, itemsize: int
) -> ZstdCodec | BloscCodec:
    """Return the zarr codec that declares the chunk codec in array metadata."""
    if codec.cname is None:
        return ZstdCodec(level=codec.level)
    return BloscCodec(
        typesize=itemsize,
        cname=codec.cname,
        clevel=codec.level,
        shuffle="bitshuffle",
        blocksize=0,
    )


def group_metadata(attrs: dict[str, object]) -> GroupMetadata:
    """Return the metadata of a v3 group carrying the given attributes.

    The metadata stores to the same zarr.json as create_group_with_attrs.

    Args:
        attrs: The attributes of the group, stored verbatim.
    """
    return GroupMetadata(
        attributes=cast("dict[str, JSON]", attrs), zarr_format=3
    )


def array_metadata(
    shape: tuple[int, ...],
    dtype: npt.DTypeLike,
    chunk_shape: tuple[int, ...],
    shard_shape: tuple[int, ...],
    codec: ChunkCodec,
    attrs: dict[str, object],
    *,
    dimension_names: Sequence[str | None] | None = None,
) -> ArrayV3Metadata:
    """Return the metadata of a sharded v3 array with compressed chunks.

    The metadata stores to the same zarr.json as create_array. The fill value
    follows the rule of create_array: NaN for a float dtype and 0 for any other.

    Args:
        shape: The shape of the array.
        dtype: The element type of the array.
        chunk_shape: The shape of an inner chunk. It must divide shard_shape
            along each axis.
        shard_shape: The shape of an outer shard.
        codec: The compression of the inner chunks.
        attrs: The attributes of the array, stored verbatim.
        dimension_names: One name for each axis, with None for an axis that
            has no name. Omitted when None.

    Raises:
        ValueError: If dimension_names does not have one entry per axis, or if
            chunk_shape does not divide shard_shape.
    """
    numpy_dtype = np.dtype(dtype)
    return ArrayV3Metadata(
        shape=shape,
        data_type=parse_data_type(numpy_dtype, zarr_format=3),
        chunk_grid={
            "name": "regular",
            "configuration": {"chunk_shape": shard_shape},
        },
        chunk_key_encoding=DefaultChunkKeyEncoding(separator="/"),
        fill_value=(
            float("nan") if np.issubdtype(numpy_dtype, np.floating) else 0
        ),
        codecs=[
            ShardingCodec(
                chunk_shape=chunk_shape,
                codecs=[
                    BytesCodec(endian="little"),
                    _compressor_metadata(codec, numpy_dtype.itemsize),
                ],
            )
        ],
        attributes=cast("dict[str, JSON]", attrs),
        dimension_names=dimension_names,
    )


def create_nodes(
    root: Group, nodes: Mapping[str, NodeMetadata]
) -> dict[str, ZarrGroup | ZarrArray]:
    """Create every node of nodes below root in one concurrent call.

    A node that names a missing parent group gets an empty one. A parent that
    exists is left as it is. An array handle writes every chunk, including one
    whose values all equal the fill value, as create_array does.

    Args:
        root: The group that the keys of nodes are relative to.
        nodes: The metadata of each node by path below root, such as 0/1/minmax.

    Returns:
        The handle of each node by the same path.

    Raises:
        zarr.errors.ContainsGroupError: If a group of nodes already exists.
        zarr.errors.ContainsArrayError: If an array of nodes already exists.
    """
    prefix = root.path

    def full_path(path: str) -> str:
        return f"{prefix}/{path}" if prefix else path

    created = dict(
        zarr.create_hierarchy(
            store=root.store,
            nodes={full_path(path): nodes[path] for path in nodes},
        )
    )
    handles: dict[str, ZarrGroup | ZarrArray] = {}
    for path, metadata in nodes.items():
        node = created[full_path(path)]
        if isinstance(metadata, ArrayV3Metadata):
            node = Array(
                AsyncArray(
                    metadata,
                    node.store_path,
                    config={"write_empty_chunks": True},
                )
            )
        handles[path] = node
    return handles


def shard_layout(array: Array[Any], column: int | None = None) -> ShardLayout:
    """Return the layout that the shard writer needs to write array.

    The shard writer encodes one codec chain: the sharding codec over the bytes
    codec (little-endian) then either the zstd codec with no frame checksum or
    the blosc codec with cname zstd or lz4, bitshuffle, block size 0, and a
    typesize equal to the item size. The index uses the bytes and crc32c codecs
    and sits at the end of the shard. Without a column, axes after the first
    are not chunked. With a column, axis 1 is the channel axis, whose chunk and
    shard length is 1, and the axes after it are not chunked.
    The sink of a shard writes the file under the root of a LocalStore, and
    calls set on any other store.

    Args:
        array: A v3 array in a writable store.
        column: The index along axis 1 of the column to write, or None for
            an array without a channel axis. The layout describes that
            column, and shard i of it has the chunk key (i, column, 0, ...).

    Raises:
        ValueError: If the array is not a v3 array in a writable store, if its
            codec chain is not the chain above, if an axis that the layout
            keeps whole is split into several chunks or shards, or if column
            is not an index along axis 1.
    """
    chain = _check_chain(array, writer=True, column=column)
    trailing = (
        (0,) * (len(array.shape) - 1)
        if column is None
        else (column, *(0,) * (len(array.shape) - 2))
    )
    return ShardLayout(
        dtype=chain.dtype,
        chunk_rows=chain.chunk_rows,
        chunks_per_shard=chain.chunks_per_shard,
        trailing_shape=array.shape[1:] if column is None else array.shape[2:],
        length=array.shape[0],
        codec=chain.codec,
        fill_value=np.asarray(chain.metadata.fill_value).item(),
        open_sink=_sink_opener(array, chain.metadata, trailing),
    )


def time_shard_layout(array: Array[Any]) -> TimeShardLayout:
    """Return the layout that the slot writer needs to write array.

    The array has shape (length, columns, ...), chunks of (rows, group, ...),
    and shards of (slots * rows, width, ...). The width is the columns rounded
    up to a whole number of chunks. The codec chain is the one that
    shard_layout names. The chunks and shards hold whole axes after axis 1.
    Shard i has the chunk key (i, 0, ...).

    Args:
        array: A v3 array in a writable store.

    Raises:
        ValueError: If the array is not a v3 array in a writable store, if its
            codec chain is not the chain of shard_layout, if an axis after
            axis 1 is split, or if the shard width is not the columns rounded
            up to a whole number of chunks.
    """
    chain = _check_chain(array, writer=True, split_channels=True)
    columns = array.shape[1]
    group = array.chunks[1]
    width = -(-columns // group) * group
    shards = array.shards
    if shards is None or shards[1] != width:
        raise ValueError(
            f"{array.path} must have a shard width of {width} for "
            f"{columns} columns of {group}, got shape {array.shape}, chunks "
            f"{array.chunks}, shards {shards}"
        )
    return TimeShardLayout(
        dtype=chain.dtype,
        chunk_rows=chain.chunk_rows,
        chunk_columns=group,
        columns=columns,
        slots_per_shard=chain.chunks_per_shard,
        trailing_shape=array.shape[2:],
        length=array.shape[0],
        codec=chain.codec,
        fill_value=np.asarray(chain.metadata.fill_value).item(),
        open_sink=_sink_opener(
            array, chain.metadata, (0,) * (len(array.shape) - 1)
        ),
    )


def _sink_opener(
    array: Array[Any], metadata: ArrayV3Metadata, trailing: tuple[int, ...]
) -> Callable[[int], ShardSink]:
    """Return the function that opens the sink of shard i of array.

    The chunk key of the shard is (i, *trailing). The sink writes the file
    under the root of a LocalStore, and calls set on any other store.

    Raises:
        ValueError: If the store of array is read-only.
    """
    store = array.store_path.store
    if store.read_only:
        raise ValueError(f"the store of {array.path} is read-only")
    root = Path(store.root) if isinstance(store, LocalStore) else None

    def open_sink(index: int) -> ShardSink:
        key = metadata.encode_chunk_key((index, *trailing))
        if root is not None:
            return FileShardSink(root / array.store_path.path / key)
        target = array.store_path / key

        def save(data: bytes) -> None:
            sync(target.set(default_buffer_prototype().buffer.from_bytes(data)))

        return BufferShardSink(save)

    return open_sink


class _Chain(NamedTuple):
    """The facts of an array whose codec chain is the one shards.py writes."""

    metadata: ArrayV3Metadata
    dtype: np.dtype[Any]
    codec: ChunkCodec
    chunk_rows: int
    chunks_per_shard: int


def _check_chain(
    array: Array[Any],
    *,
    writer: bool,
    column: int | None = None,
    split_channels: bool = False,
) -> _Chain:
    """Return the facts of array when it holds the chain shards.py writes.

    The chain is v3 metadata and the codecs that _chunk_codec checks. Every
    chunk and shard holds whole rows, or with a column, one channel of whole
    rows, or with split_channels, any run of channels of whole rows.

    Args:
        array: The array to check.
        writer: Whether the shard writer will encode the array. A reader
            accepts any blosc shuffle and block size, and a writer needs
            bitshuffle and block size 0.
        column: The column the shard writer will write, or None to check for
            whole rows.
        split_channels: Whether chunks and shards may split axis 1 into any
            runs of channels. Ignored with a column.

    Raises:
        ValueError: If the array is not that chain.
    """
    metadata = array.metadata
    if not isinstance(metadata, ArrayV3Metadata):
        raise ValueError(
            f"{array.path} must be a Zarr v3 array, got format "
            f"{metadata.zarr_format}"
        )
    dtype = np.dtype(array.dtype)
    codec = _chunk_codec(array.path, metadata, dtype, writer=writer)
    chunks = array.chunks
    shards = array.shards
    shape = array.shape
    if column is None and split_channels:
        if (
            shards is None
            or not shape[1:]
            or not chunks[2:] == shards[2:] == shape[2:]
        ):
            raise ValueError(
                f"{array.path} must hold whole rows after axis 1 in every "
                f"chunk and shard, got shape {shape}, chunks {chunks}, "
                f"shards {shards}"
            )
    elif column is None:
        if shards is None or not (chunks[1:] == shards[1:] == shape[1:]):
            raise ValueError(
                f"{array.path} must hold whole rows in every chunk and shard, "
                f"got shape {shape}, chunks {chunks}, shards {shards}"
            )
    else:
        if not shape[1:] or not 0 <= column < shape[1]:
            raise ValueError(
                f"{array.path} has shape {shape}; column {column} is not "
                "an index along axis 1"
            )
        if (
            shards is None
            or chunks[1] != 1
            or shards[1] != 1
            or not chunks[2:] == shards[2:] == shape[2:]
        ):
            raise ValueError(
                f"{array.path} must hold one channel of whole rows in every "
                f"chunk and shard, got shape {shape}, chunks {chunks}, "
                f"shards {shards}"
            )
    return _Chain(metadata, dtype, codec, chunks[0], shards[0] // chunks[0])


def _chunk_codec(
    path: str, metadata: ArrayV3Metadata, dtype: np.dtype[Any], *, writer: bool
) -> ChunkCodec:
    """Return the chunk codec of the chain that shard_layout encodes.

    Raises:
        ValueError: If the codec chain is anything else.
    """

    def found() -> str:
        return f"{path} has codecs {metadata.codecs}"

    match metadata.codecs:
        case (ShardingCodec() as sharding,):
            pass
        case _:
            raise ValueError(f"{found()}; expected one sharding_indexed codec")
    # A one-byte dtype has no byte order, and zarr stores None for it.
    endians = ("little", None) if dtype.itemsize == 1 else ("little",)

    def inner() -> str:
        return (
            "bytes (little-endian) then zstd without a checksum, or bytes "
            "(little-endian) then blosc with cname zstd or lz4 and a "
            f"typesize of {dtype.itemsize}"
            + (", bitshuffle, and block size 0" if writer else "")
        )

    match sharding.codecs:
        case (
            BytesCodec(endian=endian),
            ZstdCodec(level=level, checksum=False),
        ) if endian in endians:
            codec = ChunkCodec("zstd", int(level))
        case (
            BytesCodec(endian=endian),
            BloscCodec(
                typesize=typesize,
                cname="zstd" | "lz4" as cname,
                clevel=level,
                shuffle=shuffle,
                blocksize=blocksize,
            ),
        ) if (
            endian in endians
            and typesize == dtype.itemsize
            and (not writer or (shuffle == "bitshuffle" and blocksize == 0))
        ):
            codec = ChunkCodec("blosc", int(level), cname)
        case _:
            raise ValueError(f"{found()}; the inner codecs must be {inner()}")
    match sharding.index_codecs:
        case (BytesCodec(endian="little"), Crc32cCodec()):
            pass
        case _:
            raise ValueError(
                f"{found()}; the index codecs must be bytes (little-endian) "
                "then crc32c"
            )
    if sharding.index_location != "end":
        raise ValueError(
            f"{found()}; the index location must be end, got "
            f"{sharding.index_location}"
        )
    return codec


def read_layout(array: ArrayLike) -> ReadLayout | None:
    """Return the layout that read_rows needs to decode array, or None.

    An array has a layout when it holds the chain that shard_layout writes and
    its dtype is little-endian. Its chunks and shards hold whole rows or, from
    axis 2 on, whole trailing axes. A blosc chunk may use any shuffle and block
    size. The store may be read-only. The call computes the layout once for an
    array object and returns the same value afterward.

    Args:
        array: The array to read.

    Returns:
        The layout, or None when the array is anything else. The array then
        reads through zarr.
    """
    array = zarr_array(array)
    cached = array.__dict__.get(_LAYOUT_ATTRIBUTE, _UNSET)
    if cached is _UNSET:
        cached = array.__dict__[_LAYOUT_ATTRIBUTE] = _compute_read_layout(array)
    return cast("ReadLayout | None", cached)


def _compute_read_layout(array: Array[Any]) -> ReadLayout | None:
    """Return the layout of array without a cache, or None."""
    chunks, shards = array.chunks, array.shards
    whole_rows = shards is not None and (
        chunks[1:] == shards[1:] == array.shape[1:]
    )
    channel_axis = not whole_rows
    try:
        chain = _check_chain(array, writer=False, split_channels=channel_axis)
    except ValueError:
        return None
    if chain.dtype != chain.dtype.newbyteorder("<"):
        return None
    metadata = chain.metadata
    dimensions = len(array.shape)

    def shard_path(shard: ShardCoordinates) -> StorePath:
        position = (*shard, *(0,) * (dimensions - len(shard)))
        return array.store_path / metadata.encode_chunk_key(position)

    return ReadLayout(
        path=array.path,
        dtype=chain.dtype,
        codec=chain.codec,
        chunk_rows=chain.chunk_rows,
        chunks_per_shard=chain.chunks_per_shard,
        trailing_shape=array.shape[2:] if channel_axis else array.shape[1:],
        length=array.shape[0],
        fill_value=np.asarray(metadata.fill_value).item(),
        shard_path=shard_path,
        channel_axis=channel_axis,
        columns=array.shape[1] if channel_axis else 1,
        chunk_columns=chunks[1] if channel_axis else 1,
        column_slots=shards[1] // chunks[1] if channel_axis and shards else 1,
    )


def write_region(
    array: Array[Any], start: int, block: npt.NDArray[Any]
) -> None:
    """Write a contiguous block of rows into array at axis-0 offset start.

    The block's trailing dimensions must match the array's. The region must lie
    within the array's bounds.

    Args:
        array: The array to write to.
        start: The axis-0 offset of the first row.
        block: The rows to write.
    """
    array[start : start + block.shape[0]] = block


def consolidate(root: Group) -> None:
    """Write the v3 inline consolidated_metadata block into the root group.

    Gathers the metadata of every descendant group and array into the root's
    own zarr.json, not a v2 .zmetadata sidecar.

    Args:
        root: The root group of the bundle.
    """
    zarr.consolidate_metadata(root.store)


def open_root(
    location: BundleLocation, storage_options: dict[str, Any] | None = None
) -> Group:
    """Open the root group of a bundle for reading.

    location is a local path, a file URL, an fsspec URL, a zarr Store, or a
    StorePath. A string with the file scheme is a file URL and resolves to
    the local path it names. Any other string is a URL when it holds :// or
    an fsspec :: chain, and a local path otherwise. A relative path resolves
    against the working directory at the open. storage_options goes to
    fsspec with a remote URL. The open reads only the root zarr.json.

    Args:
        location: A local path, a file URL, an fsspec URL, a zarr Store, or a
            StorePath.
        storage_options: Options for fsspec, valid only with a remote URL.

    Raises:
        ValueError: If the root zarr.json carries no consolidated metadata,
            if a file URL names a host other than localhost or holds a query
            or fragment, or if the root is an array.
        FileNotFoundError: If location has no root zarr.json.
        TypeError: If storage_options comes with a memory URL or a location
            that is not a remote URL.
        ImportError: If a remote URL needs fsspec and fsspec is not installed.
            The name attribute is fsspec.
    """
    return open_root_with_object(location, storage_options, None)[0]


class OpenedRoot(NamedTuple):
    """The result of open_detached_root.

    Attributes:
        root: The root group. Its consolidated metadata leaves out the
            detached nodes.
        detached: The metadata documents of the detached nodes, by path
            below the root.
        extra: The bytes of the object beside the root zarr.json, or None
            when the object is absent or was not requested.
        complete: Returns a root group that holds every node, which parses
            the detached nodes.
    """

    root: Group
    detached: dict[str, Mapping[str, Any]]
    extra: bytes | None
    complete: Callable[[], Group]


def open_root_with_object(
    location: BundleLocation,
    storage_options: dict[str, Any] | None,
    name: str | None,
) -> tuple[Group, bytes | None]:
    """Open the root group of a bundle and fetch one object beside it.

    The root zarr.json and the object come in one store call. The root group
    comes from the metadata in that file, and no other object is read. The
    errors are those of open_root.

    Args:
        location: A local path, a file URL, an fsspec URL, a zarr Store, or a
            StorePath.
        storage_options: Options for fsspec, valid only with a remote URL.
        name: The name of an object beside the root zarr.json, or None to
            fetch no object.

    Returns:
        The root group and the bytes of the object, or None when the object is
        absent or name is None.

    Raises:
        ValueError: As open_root does.
        FileNotFoundError: As open_root does.
        TypeError: As open_root does.
        ImportError: As open_root does.
        json.JSONDecodeError: If the root zarr.json is not JSON.
    """
    opened = open_detached_root(location, storage_options, name, None)
    return opened.root, opened.extra


def open_detached_root(
    location: BundleLocation,
    storage_options: dict[str, Any] | None,
    name: str | None,
    detach: Callable[[str, Mapping[str, Any]], bool] | None,
) -> OpenedRoot:
    """Open the root group of a bundle without parsing some of its nodes.

    The call is open_root_with_object, except that the nodes below a top-level
    group that detach selects stay out of the root group. zarr parses every
    node of the consolidated metadata of a group, and a bundle with many
    arrays spends most of its open on that parse.

    Args:
        location: A local path, a file URL, an fsspec URL, a zarr Store, or a
            StorePath.
        storage_options: Options for fsspec, valid only with a remote URL.
        name: The name of an object beside the root zarr.json, or None to
            fetch no object.
        detach: Called with the name and the metadata document of each
            top-level group. A true result detaches the group and every
            node below it. None detaches nothing.

    Raises:
        ValueError: As open_root does.
        FileNotFoundError: As open_root does.
        TypeError: As open_root does.
        ImportError: As open_root does.
        json.JSONDecodeError: If the root zarr.json is not JSON.
    """
    try:
        store_path = sync(
            make_store_path(
                _local_location(_read_only_store_path(location)),
                mode="r",
                storage_options=storage_options,
            )
        )
    except ModuleNotFoundError as error:
        # The module reported missing can be a submodule of fsspec.
        if (error.name or "").partition(".")[0] != _FSSPEC:
            raise
        raise ImportError(
            missing_extra_message(_FSSPEC, _REMOTE_EXTRA), name=_FSSPEC
        ) from error
    keys = [ZARR_METADATA_FILE] + ([] if name is None else [name])
    found = [
        _unwrapped(value)
        for value in get_objects([(store_path / key, None) for key in keys])
    ]
    metadata = found[0]
    if metadata is None:
        raise GroupNotFoundError(
            f"No group found in store {store_path.store!r} at path "
            f"{store_path.path!r}"
        )
    document = _json_object(metadata)
    whole = document
    detached: dict[str, Mapping[str, Any]] = {}
    consolidated = document.get("consolidated_metadata")
    if (
        detach is not None
        and isinstance(consolidated, dict)
        and consolidated.get("kind") == "inline"
        and isinstance(consolidated.get("metadata"), dict)
    ):
        kept, detached = split_documents(consolidated["metadata"], detach)
        document = {
            **document,
            "consolidated_metadata": {**consolidated, "metadata": kept},
        }
    root = Group(AsyncGroup.from_dict(store_path, document))
    if root.metadata.consolidated_metadata is None:
        # zarr's own string for a store or a StorePath can be its repr.
        shown = (
            location
            if isinstance(location, str | Path)
            else store_location(root)
        )
        raise ValueError(
            f"{shown} has no consolidated metadata; a complete bundle "
            "carries it in its root zarr.json"
        )
    extra = found[1] if name is not None else None

    def complete() -> Group:
        return Group(AsyncGroup.from_dict(store_path, dict(whole)))

    return OpenedRoot(
        root,
        detached,
        None if extra is None else extra.tobytes(),
        complete if detached else (lambda: root),
    )


def split_documents(
    documents: Mapping[str, Mapping[str, Any]],
    detach: Callable[[str, Mapping[str, Any]], bool],
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    """Split consolidated metadata documents by top-level group.

    Args:
        documents: The documents of the nodes below a group, by path.
        detach: Called with the name and the document of each node that has
            no slash in its path.

    Returns:
        The documents to keep and the documents of the nodes that sit at or
        below a top-level node that detach selected.
    """
    taken = {
        path
        for path, document in documents.items()
        if "/" not in path
        and isinstance(document, Mapping)
        and detach(path, document)
    }
    kept: dict[str, Mapping[str, Any]] = {}
    detached: dict[str, Mapping[str, Any]] = {}
    for path, document in documents.items():
        top = path.partition("/")[0]
        (detached if top in taken else kept)[path] = document
    return kept, detached


def consolidated_documents(root: Group) -> dict[str, Mapping[str, Any]]:
    """Return the metadata documents of the nodes below root, by path.

    Under consolidated metadata the call reads nothing from the store. A root
    without consolidated metadata has no documents.
    """
    consolidated = root.metadata.consolidated_metadata
    if consolidated is None:
        return {}
    documents = consolidated.to_dict()["metadata"]
    return cast("dict[str, Mapping[str, Any]]", documents)


def _unwrapped(value: Fetched) -> npt.NDArray[np.uint8] | None:
    """Return the bytes of a fetched object, or raise its exception."""
    if isinstance(value, Exception):
        raise value
    return value


def _json_object(data: npt.NDArray[np.uint8]) -> dict[str, Any]:
    """Return the JSON object that data holds.

    Raises:
        json.JSONDecodeError: If data is not JSON.
        ValueError: If the JSON is not an object.
    """
    parsed = json.loads(data.tobytes())
    if not isinstance(parsed, dict):
        raise ValueError(
            f"zarr.json must hold a JSON object, got {type(parsed).__name__}"
        )
    return parsed


def open_store_path(location: BundleLocation) -> StorePath:
    """Return the StorePath of a bundle for reading.

    Takes the same locations as open_root and reads nothing from the store.

    Args:
        location: A local path, a file URL, an fsspec URL, a zarr Store, or a
            StorePath.

    Raises:
        ValueError: If a file URL names a host other than localhost or holds
            a query or fragment.
    """
    return sync(
        make_store_path(
            _local_location(_read_only_store_path(location)), mode="r"
        )
    )


def _read_only_store_path(location: BundleLocation) -> BundleLocation:
    """Return a StorePath over a read-only copy of its store.

    Returns location unchanged when it is not a StorePath, when its store is
    read-only, or when its store makes no read-only copy.
    """
    # zarr opens a StorePath as given and ignores mode="r".
    if not isinstance(location, StorePath) or location.store.read_only:
        return location
    try:
        store = location.store.with_read_only(True)
    except NotImplementedError:
        return location
    return StorePath(store, location.path)


def _local_location(location: BundleLocation) -> BundleLocation:
    """Return the absolute local path location names, or location unchanged.

    A Path and a file URL name a local path. Any other string is a URL when
    it holds :// or an fsspec :: chain, and a local path otherwise. A URL, a
    Store, and a StorePath return unchanged. A relative path resolves
    against the working directory of the call.

    Raises:
        ValueError: If a file URL names a host other than localhost or holds
            a query or fragment.
    """
    if isinstance(location, Path):
        return location.absolute()
    if not isinstance(location, str):
        return location
    parts = urlsplit(location)
    if parts.scheme == "file":
        if parts.netloc.lower() not in _LOCAL_HOSTS:
            raise ValueError(
                "file URL must name localhost or no host, got "
                f"{parts.netloc!r} in {location}"
            )
        if "#" in location or "?" in location:
            raise ValueError(
                "file URL must not hold a query or fragment; percent-encode "
                f"# as %23 and ? as %3F, got {location}"
            )
        return Path(url2pathname(parts.path)).absolute()
    if "://" in location or "::" in location:
        return location
    # zarr would read a colon in the first segment as a URL scheme, and a #
    # or ? in the path as a URL fragment or query.
    return Path(location).absolute()


def descendants(
    group: Group,
) -> tuple[dict[str, Group], dict[str, Array[Any]]]:
    """Return the groups and the arrays below group.

    Each dict maps the path relative to group, such as 0/1/minmax, to its
    node. Under consolidated metadata the walk makes no store reads.

    Returns:
        A dict of groups and a dict of arrays.
    """
    groups: dict[str, Group] = {}
    arrays: dict[str, Array[Any]] = {}
    for path, node in group.members(max_depth=None):
        if isinstance(node, Group):
            groups[path] = node
        else:
            arrays[path] = node
    return groups, arrays


@dataclass(frozen=True, slots=True, eq=False)
class _FetchedShard:
    """The bytes of one shard run, ready to decode.

    Attributes:
        plan: The ranges and the missing chunks of the run.
        pieces: The offset in the shard object and the bytes of each range of
            plan, in order.
    """

    plan: ShardPlan
    pieces: list[tuple[int, npt.NDArray[np.uint8]]]


@dataclass(frozen=True, slots=True)
class _ShardRun:
    """The chunks of one shard that a read touches.

    Attributes:
        shard: The shard coordinates.
        slots: The first row slot in the shard and one past the last.
        columns: The first chunk column in the shard and one past the last.
    """

    shard: ShardCoordinates
    slots: tuple[int, int]
    columns: tuple[int, int]


@dataclass(frozen=True, slots=True)
class _DirectPlan:
    """The shards and chunks that a read touches.

    Attributes:
        start: The first row, clipped to the array.
        stop: The row after the last one, clipped to the array.
        first_column: The first channel, clipped to the array. 0 without a
            channel axis.
        stop_column: One past the last channel, clipped to the array. 1
            without a channel axis.
        runs: The chunks of each shard.
        first_row: The first row of the first run.
        end_row: The row after the last row of the last run.
    """

    start: int
    stop: int
    first_column: int
    stop_column: int
    runs: tuple[_ShardRun, ...]
    first_row: int
    end_row: int


@dataclass(frozen=True, slots=True, eq=False)
class ChannelArray:
    """The rows of one channel of an array, read through read_rows.

    The array has a channel axis as axis 1. Indexing reads the rows of the
    channel and drops that axis, so a (rows, channels) array gives a vector
    and a (rows, channels, 2) array gives (rows, 2).

    Attributes:
        source: The array that holds the channel, which may be an
            ArrayHandle.
        column: The index of the channel along axis 1. None for a rank-1
            array, which holds one channel and has no channel axis.
    """

    source: ArrayLike
    column: int | None = None

    def __post_init__(self) -> None:
        """Check that column names a channel of array.

        Raises:
            ValueError: If a rank-1 array has a column, or if another array has
                no column or a column outside its channel axis.
        """
        shape = self.source.shape
        if len(shape) == 1:
            if self.column is not None:
                raise ValueError(
                    f"{self.source.path} has shape {shape} and no channel "
                    f"axis, got column {self.column}"
                )
        elif self.column is None or not 0 <= self.column < shape[1]:
            raise ValueError(
                f"{self.source.path} has shape {shape}; column {self.column} "
                "is not an index along axis 1"
            )

    @property
    def array(self) -> ZarrArray:
        """The zarr array that holds the channel."""
        return zarr_array(self.source)

    @property
    def shape(self) -> tuple[int, ...]:
        """The rows, then the axes after the channel axis."""
        shape = self.source.shape
        return shape if self.column is None else (shape[0], *shape[2:])

    @property
    def dtype(self) -> np.dtype[Any]:
        """The element type."""
        return np.dtype(self.source.dtype)

    @property
    def ndim(self) -> int:
        """The number of axes of shape."""
        return len(self.shape)

    @property
    def path(self) -> str:
        """The path of the array in its store."""
        return self.source.path

    def __getitem__(self, key: int | slice) -> npt.NDArray[Any]:
        """Return one row or a slice of rows of the channel.

        Args:
            key: A row number, which may be negative, or a slice with a
                positive step.

        Raises:
            IndexError: If a row number is outside the array.
            ValueError: If a slice has a negative step.
            TypeError: If key is neither an integer nor a slice.
        """
        length = self.shape[0]
        if isinstance(key, slice):
            first, stop, step = key.indices(length)
            if step < 0:
                raise ValueError(
                    f"a slice of {self.path} must have a positive step, got "
                    f"{step}"
                )
            rows = read_rows(self, first, max(first, stop))
            return rows[::step]
        row = operator.index(key)
        if row < 0:
            row += length
        if not 0 <= row < length:
            raise IndexError(
                f"row {key} is outside {self.path}, which has {length} rows"
            )
        one: npt.NDArray[Any] = read_rows(self, row, row + 1)[0]
        return one


@dataclass(frozen=True, slots=True, eq=False)
class RowsFetch:
    """The shard bytes of one read_rows request, fetched ahead of the decode.

    Attributes:
        array: The array to read.
        start: The first row of the request.
        stop: The row after the last one of the request.
        layout: The layout of array.
        plan: The shards and chunks the request touches, or None when the
            request holds no rows.
        shards: The fetched bytes of each run of plan, in order.
        columns: The first channel and one past the last, or None for every
            channel.
    """

    array: Array[Any]
    start: int
    stop: int
    layout: ReadLayout
    plan: _DirectPlan | None
    shards: list[_FetchedShard | None]
    columns: tuple[int, int] | None = None


def read_rows(
    array: ArrayLike | ChannelArray,
    start: int,
    stop: int,
    fetch: RowsFetch | None = None,
) -> npt.NDArray[Any]:
    """Return rows start through stop - 1 of array.

    A stop past the last row returns the rows that exist, which may be none.
    An array that has a layout from read_layout reads through read_into
    machinery: the call fetches the bytes and decodes the chunks on the shared
    pool when the read spans several byte ranges. With a fetch, the call
    decodes in the calling thread. Any other array reads through zarr. A
    ChannelArray with a column returns the rows of
    that channel. A zarr array with a channel axis returns every channel.

    Args:
        array: The array to read.
        start: The first row.
        stop: The row after the last one to read.
        fetch: The bytes that fetch_rows returned for this array, start, and
            stop. None fetches them here.

    Raises:
        ValueError: If start is negative or stop is less than start, if fetch
            belongs to another request, or if a shard of the array is
            corrupt. The message names the array and the shard.
    """
    target, columns = _target(array)
    rows = _read(target, start, stop, columns, fetch)
    if isinstance(array, ChannelArray) and array.column is not None:
        return rows[:, 0]
    return rows


def read_columns(
    array: ArrayLike,
    start: int,
    stop: int,
    first_column: int,
    stop_column: int,
    fetch: RowsFetch | None = None,
) -> npt.NDArray[Any]:
    """Return the rows of the channels first_column through stop_column - 1.

    The array has a channel axis as axis 1. The result keeps that axis, so
    it has shape (rows, channels, ...). A stop past the last row or channel
    returns what exists, which may be nothing.

    Args:
        array: The array to read.
        start: The first row.
        stop: The row after the last one to read.
        first_column: The first channel.
        stop_column: The channel after the last one to read.
        fetch: The bytes that fetch_rows returned for this request. None
            fetches them here.

    Raises:
        ValueError: If a start is negative or a stop is less than its start,
            if fetch belongs to another request, or if a shard of the array is
            corrupt. The message names the array and the shard.
    """
    _check_column_range(first_column, stop_column)
    return _read(
        zarr_array(array), start, stop, (first_column, stop_column), fetch
    )


def fetch_rows(
    requests: Sequence[RowsRequest],
) -> list[RowsFetch | None]:
    """Fetch the shard bytes of several reads in one store call.

    A request is a ChannelArray or an array with the start and stop of
    read_rows, or an array with the start, stop, first channel, and stop
    channel of read_columns. The call first fetches every shard index that is
    not cached, all at once. It then fetches the data ranges of every request
    all at once.

    Args:
        requests: The array, start, and stop of each read, with a channel
            range for a read of channels.

    Returns:
        One entry per request. An array with no layout from read_layout gets
        None, and the read then goes through zarr. Pass every other entry to
        read_rows or read_columns with the same arguments.

    Raises:
        ValueError: If a start is negative, if a stop is less than its start,
            if a channel range is negative or reversed, or if a shard is
            corrupt. The message names the array and the shard.
    """
    planned: list[
        tuple[int, ZarrArray, int, int, tuple[int, int] | None, ReadLayout]
    ] = []
    for position, request in enumerate(requests):
        array, start, stop, columns = _unpack(request)
        _check_row_range(start, stop)
        layout = read_layout(array)
        if layout is not None:
            planned.append((position, array, start, stop, columns, layout))
    plans = [
        _plan_direct(layout, start, stop, columns)
        for _, _, start, stop, columns, layout in planned
    ]
    reads = [
        (item[5], plan.runs)
        for item, plan in zip(planned, plans, strict=True)
        if plan is not None
    ]
    fetched = iter(_fetch_runs(reads) if reads else [])
    results: list[RowsFetch | None] = [None] * len(requests)
    for item, plan in zip(planned, plans, strict=True):
        position, array, start, stop, columns, layout = item
        shards = next(fetched) if plan is not None else []
        results[position] = RowsFetch(
            array, start, stop, layout, plan, shards, columns
        )
    return results


def _unpack(
    request: RowsRequest,
) -> tuple[ZarrArray, int, int, tuple[int, int] | None]:
    """Return the array, rows, and channels that a request names."""
    match request:
        case (array, start, stop, first, last):
            _check_column_range(first, last)
            return zarr_array(array), start, stop, (first, last)
        case (target, start, stop):
            array, columns = _target(target)
            return array, start, stop, columns
        case _:
            raise ValueError(
                "a request must be (array, start, stop) or (array, start, "
                f"stop, first_column, stop_column), got {len(request)} items"
            )


def _target(
    array: ArrayLike | ChannelArray,
) -> tuple[ZarrArray, tuple[int, int] | None]:
    """Return the zarr array to read and the channels that hold the rows."""
    if not isinstance(array, ChannelArray):
        return zarr_array(array), None
    if array.column is None:
        return array.array, None
    return array.array, (array.column, array.column + 1)


def _read(
    array: ZarrArray,
    start: int,
    stop: int,
    columns: tuple[int, int] | None,
    fetch: RowsFetch | None,
) -> npt.NDArray[Any]:
    """Return rows [start, stop) of the channels in columns, or of all."""
    _check_row_range(start, stop)
    if fetch is None:
        layout = read_layout(array)
        if layout is None:
            if columns is None:
                return np.asarray(array[start:stop])
            return np.asarray(array[start:stop, columns[0] : columns[1]])
        plan = _plan_direct(layout, start, stop, columns)
        result, destination = _allocate(layout, plan, start, stop, columns)
        if plan is not None and destination is not None:
            _read_direct([(layout, plan, destination)], READ_WORKERS)
        if columns is not None and not layout.channel_axis:
            return result[:, columns[0] : columns[1]]
        return result
    if (
        fetch.array is not array
        or (fetch.start, fetch.stop) != (start, stop)
        or fetch.columns != columns
    ):
        held = _describe(
            fetch.layout.path, fetch.start, fetch.stop, fetch.columns
        )
        wanted = _describe(array.path, start, stop, columns)
        raise ValueError(f"fetch holds {held}, expected {wanted}")
    return _decode_direct(fetch)


def _describe(
    path: str, start: int, stop: int, columns: tuple[int, int] | None
) -> str:
    """Return the text that names the rows and channels of a request."""
    text = f"rows [{start}, {stop}) of array {path}"
    if columns is not None:
        text += f", channels [{columns[0]}, {columns[1]})"
    return text


def _check_row_range(start: int, stop: int) -> None:
    """Raise ValueError unless 0 <= start <= stop."""
    if start < 0 or stop < start:
        raise ValueError(
            f"row range must have 0 <= start <= stop, got [{start}, {stop})"
        )


def _check_column_range(first: int, stop: int) -> None:
    """Raise ValueError unless 0 <= first <= stop."""
    if first < 0 or stop < first:
        raise ValueError(
            "channel range must have 0 <= first_column <= stop_column, got "
            f"[{first}, {stop})"
        )


def _window(
    layout: ReadLayout, columns: tuple[int, int] | None
) -> tuple[int, int]:
    """Return the channels of a read, clipped to the array.

    A layout without a channel axis has one chunk column, and its window is
    (0, 1).
    """
    if not layout.channel_axis:
        return 0, 1
    if columns is None:
        return 0, layout.columns
    return min(columns[0], layout.columns), min(columns[1], layout.columns)


def _plan_direct(
    layout: ReadLayout,
    start: int,
    stop: int,
    columns: tuple[int, int] | None,
) -> _DirectPlan | None:
    """Return the chunks that a read touches, or None if it touches none."""
    stop = min(stop, layout.length)
    first_column, stop_column = _window(layout, columns)
    if start >= stop or first_column >= stop_column:
        return None
    chunk_rows = layout.chunk_rows
    shard_rows = chunk_rows * layout.chunks_per_shard
    slots = layout.column_slots
    low = first_column // layout.chunk_columns
    high = -(-stop_column // layout.chunk_columns)
    column_runs = [
        (shard, max(low, shard * slots) - shard * slots)
        for shard in range(low // slots, (high - 1) // slots + 1)
    ]
    runs: list[_ShardRun] = []
    for shard in range(start // shard_rows, (stop - 1) // shard_rows + 1):
        base = shard * shard_rows
        first_slot = (max(start, base) - base) // chunk_rows
        stop_slot = -(-(min(stop, base + shard_rows) - base) // chunk_rows)
        if not layout.channel_axis:
            runs.append(_ShardRun((shard,), (first_slot, stop_slot), (0, 1)))
            continue
        for column_shard, first_chunk in column_runs:
            stop_chunk = min(high, (column_shard + 1) * slots)
            runs.append(
                _ShardRun(
                    (shard, column_shard),
                    (first_slot, stop_slot),
                    (first_chunk, stop_chunk - column_shard * slots),
                )
            )
    return _DirectPlan(
        start,
        stop,
        first_column,
        stop_column,
        tuple(runs),
        runs[0].shard[0] * shard_rows + runs[0].slots[0] * chunk_rows,
        runs[-1].shard[0] * shard_rows + runs[-1].slots[1] * chunk_rows,
    )


@dataclass(frozen=True, slots=True, eq=False)
class _Destination:
    """The arrays that one read fills.

    Attributes:
        outs: The rows of each channel of the read, in channel order, as arrays
            of shape (rows, *trailing). A layout without a channel axis has
            one array that holds every row, whole.
        block: The array of shape (rows, channels, *trailing) whose columns
            are outs, or None when outs are separate arrays.
        select: The index along the last axis of a row to keep, or None to
            keep the whole row. A kept index drops that axis from outs.
        rows_block: The array of shape (channels, rows) whose row k is
            outs[k], or None when outs are not rows of one array.
    """

    outs: tuple[npt.NDArray[Any], ...]
    block: npt.NDArray[Any] | None = None
    select: int | None = None
    rows_block: npt.NDArray[Any] | None = None


def _allocate(
    layout: ReadLayout,
    plan: _DirectPlan | None,
    start: int,
    stop: int,
    columns: tuple[int, int] | None,
) -> tuple[npt.NDArray[Any], _Destination | None]:
    """Return an empty result for a read and the destination that fills it."""
    first, last = _window(layout, columns)
    rows = max(0, min(stop, layout.length) - start)
    if not layout.channel_axis:
        result = np.empty((rows, *layout.trailing_shape), layout.dtype)
        return result, _Destination((result,)) if rows else None
    width = max(0, last - first)
    result = np.empty((rows, width, *layout.trailing_shape), layout.dtype)
    if plan is None:
        return result, None
    outs = tuple(result[:, k] for k in range(width))
    return result, _Destination(outs, result)


def _decode_direct(fetch: RowsFetch) -> npt.NDArray[Any]:
    """Return the rows of a fetched request, decoded here."""
    layout, plan, columns = fetch.layout, fetch.plan, fetch.columns
    result, destination = _allocate(
        layout, plan, fetch.start, fetch.stop, columns
    )
    if plan is not None and destination is not None:
        placement = _Placement(layout, plan, destination)
        for run, found in zip(plan.runs, fetch.shards, strict=True):
            placement.place(run, found)
    if columns is not None and not layout.channel_axis:
        return result[:, columns[0] : columns[1]]
    return result


_SCRATCH = threading.local()
_SCRATCH_SHAPES = 4


def _scratch(shape: tuple[int, ...], dtype: np.dtype[Any]) -> npt.NDArray[Any]:
    """Return an array of one chunk that the calling thread reuses."""
    cache: dict[tuple[tuple[int, ...], np.dtype[Any]], npt.NDArray[Any]]
    cache = _SCRATCH.__dict__.setdefault("cache", {})
    key = (shape, dtype)
    found = cache.get(key)
    if found is None:
        if len(cache) >= _SCRATCH_SHAPES:
            cache.clear()
        found = cache[key] = np.empty(shape, dtype)
    return found


class _Placement:
    """Writes the chunks of fetched shards into the arrays of one read.

    One placement serves several threads. Each chunk writes its own rows and
    channels, and a thread decodes through a scratch array of its own.
    """

    def __init__(
        self, layout: ReadLayout, plan: _DirectPlan, destination: _Destination
    ) -> None:
        """Place chunks into destination, which holds the rows of plan."""
        self._layout = layout
        self._plan = plan
        self._destination = destination
        self._chunk_bytes = (
            layout.chunk_rows * layout.chunk_columns * layout.dtype.itemsize
        )
        self._frames = (
            layout.codec.name == "blosc"
            and layout.channel_axis
            and layout.trailing_shape == ()
            and destination.select is None
        )
        self._chunk_size = (
            layout.chunk_rows
            * layout.chunk_columns
            * int(np.prod(layout.trailing_shape, dtype=np.int64))
        )

    def place(self, run: _ShardRun, found: _FetchedShard | None) -> None:
        """Decode the chunks of a run into the output.

        A chunk that the shard lacks, and every chunk of an absent shard
        object, takes the fill value.
        """
        if found is None:
            self.fill(run, run.slots, run.columns)
            return
        for slot, column in found.plan.missing:
            self.fill(run, (slot, slot + 1), (column, column + 1))
        for byte_range, (offset, data) in zip(
            found.plan.ranges, found.pieces, strict=True
        ):
            self.place_range(run, byte_range, data, offset)

    def place_range(
        self,
        run: _ShardRun,
        byte_range: ByteRange,
        data: npt.NDArray[np.uint8],
        data_offset: int,
        part: slice = slice(None),
    ) -> None:
        """Decode the chunks of one range, which data holds from data_offset.

        Args:
            run: The chunks of the read that the shard holds.
            byte_range: The range and its chunks.
            data: The bytes that hold the range.
            data_offset: The offset of data[0] in the shard object.
            part: The chunks of the range to decode. The default takes all.
        """
        chunks = zip(
            byte_range.offsets[part].tolist(),
            byte_range.lengths[part].tolist(),
            byte_range.slots[part].tolist(),
            byte_range.columns[part].tolist(),
            strict=True,
        )
        if self._frames:
            self._place_frames(run, chunks, data, data_offset)
            return
        for offset, length, slot, column in chunks:
            self._decode(run, slot, column, data, data_offset, offset, length)

    def _place_frames(
        self,
        run: _ShardRun,
        chunks: Iterable[tuple[int, int, int, int]],
        data: npt.NDArray[np.uint8],
        data_offset: int,
    ) -> None:
        """Decode Blosc chunks of an array with a channel axis.

        A whole chunk of one channel decodes into its out. A whole chunk of
        several channels decodes through scratch memory into the rows block.
        Any other chunk, and any chunk that decode_blosc_frame refuses, takes
        the general path.
        """
        layout, plan, destination = self._layout, self._plan, self._destination
        chunk_rows, chunk_columns = layout.chunk_rows, layout.chunk_columns
        row_base = run.shard[0] * layout.chunks_per_shard * chunk_rows
        column_base = run.shard[1] * layout.column_slots
        start, stop = plan.start, plan.stop
        first_column, stop_column = plan.first_column, plan.stop_column
        outs, block = destination.outs, destination.rows_block
        dtype, chunk_bytes = layout.dtype, self._chunk_bytes
        view = memoryview(data).cast("B")
        total = len(view)
        scratch = raw = None
        for offset, length, slot, column in chunks:
            first_row = row_base + slot * chunk_rows
            first = (column_base + column) * chunk_columns
            begin = offset - data_offset
            if (
                first_row >= start
                and first_row + chunk_rows <= stop
                and first >= first_column
                and first + chunk_columns <= stop_column
                and begin >= 0
                and begin + length <= total
            ):
                low = first_row - start
                frame = view[begin : begin + length]
                if chunk_columns == 1:
                    target = outs[first - first_column][low : low + chunk_rows]
                    flags = target.flags
                    if (
                        target.dtype == dtype
                        and flags.c_contiguous
                        and flags.writeable
                        and decode_blosc_frame(
                            frame, target.view(np.uint8), chunk_bytes
                        )
                    ):
                        continue
                elif block is not None:
                    if scratch is None:
                        scratch = _scratch((chunk_rows, chunk_columns), dtype)
                        raw = scratch.reshape(-1).view(np.uint8)
                    if raw is not None and decode_blosc_frame(
                        frame, raw, chunk_bytes
                    ):
                        number = first - first_column
                        block[
                            number : number + chunk_columns,
                            low : low + chunk_rows,
                        ] = scratch.T
                        continue
            self._decode(run, slot, column, data, data_offset, offset, length)

    def fill_range(self, run: _ShardRun, byte_range: ByteRange) -> None:
        """Set the output of the chunks of a range to the fill value."""
        for slot, column in zip(
            byte_range.slots.tolist(), byte_range.columns.tolist(), strict=True
        ):
            self.fill(run, (slot, slot + 1), (column, column + 1))

    def _rows(self, run: _ShardRun, slot: int) -> tuple[int, int]:
        """Return the rows of the chunks at a row slot of a run."""
        layout = self._layout
        base = run.shard[0] * layout.chunks_per_shard * layout.chunk_rows
        return (
            base + slot * layout.chunk_rows,
            base + (slot + 1) * layout.chunk_rows,
        )

    def _columns(self, run: _ShardRun, column: int) -> tuple[int, int]:
        """Return the channels of the chunks at a chunk column of a run."""
        layout = self._layout
        if not layout.channel_axis:
            return 0, 1
        first = (
            run.shard[1] * layout.column_slots + column
        ) * layout.chunk_columns
        return first, first + layout.chunk_columns

    def fill(
        self,
        run: _ShardRun,
        slots: tuple[int, int],
        columns: tuple[int, int],
    ) -> None:
        """Set the output of a block of chunks to the fill value."""
        plan, destination = self._plan, self._destination
        low = max(self._rows(run, slots[0])[0], plan.start)
        high = min(self._rows(run, slots[1] - 1)[1], plan.stop)
        if not self._layout.channel_axis:
            if low < high:
                destination.outs[0][low - plan.start : high - plan.start] = (
                    self._layout.fill_value
                )
            return
        first = max(self._columns(run, columns[0])[0], plan.first_column)
        stop = min(self._columns(run, columns[1] - 1)[1], plan.stop_column)
        if low >= high:
            return
        for column in range(first, stop):
            destination.outs[column - plan.first_column][
                low - plan.start : high - plan.start
            ] = self._layout.fill_value

    def _decode(
        self,
        run: _ShardRun,
        slot: int,
        column: int,
        data: npt.NDArray[np.uint8],
        data_offset: int,
        offset: int,
        length: int,
    ) -> None:
        """Decode one chunk into the output.

        A chunk that fills whole contiguous rows of one output array decodes
        into it. Any other chunk decodes into a scratch array of one chunk,
        and the part inside the window is copied from there.
        """
        layout, plan, destination = self._layout, self._plan, self._destination
        chunk = (slot, column) if layout.channel_axis else slot
        first_row, end_row = self._rows(run, slot)
        low, high = max(first_row, plan.start), min(end_row, plan.stop)
        first_column, end_column = self._columns(run, column)
        rows = slice(low - plan.start, high - plan.start)
        whole = low == first_row and high == end_row
        target = None
        if whole and destination.select is None:
            target = self._direct(first_column, end_column, rows)
        if target is not None:
            decode_chunk(
                data,
                data_offset,
                offset,
                length,
                target,
                layout.codec.name,
                chunk,
                layout.path,
                run.shard,
            )
            return
        shape = (
            (layout.chunk_rows, layout.chunk_columns, *layout.trailing_shape)
            if layout.channel_axis
            else (layout.chunk_rows, *layout.trailing_shape)
        )
        scratch = _scratch(shape, layout.dtype)
        decode_chunk(
            data,
            data_offset,
            offset,
            length,
            scratch,
            layout.codec.name,
            chunk,
            layout.path,
            run.shard,
        )
        part = slice(low - first_row, high - first_row)
        if not layout.channel_axis:
            source = scratch[part]
            if destination.select is not None:
                source = source[..., destination.select]
            destination.outs[0][rows] = source
            return
        start_column = max(first_column, plan.first_column)
        stop_column = min(end_column, plan.stop_column)
        if destination.rows_block is not None and destination.select is None:
            destination.rows_block[
                start_column - plan.first_column : stop_column
                - plan.first_column,
                rows,
            ] = scratch[
                part, start_column - first_column : stop_column - first_column
            ].T
            return
        for channel in range(start_column, stop_column):
            source = scratch[part, channel - first_column]
            if destination.select is not None:
                source = source[..., destination.select]
            destination.outs[channel - plan.first_column][rows] = source

    def _direct(
        self, first_column: int, end_column: int, rows: slice
    ) -> npt.NDArray[Any] | None:
        """Return the output that one whole chunk decodes into, or None."""
        layout, plan, destination = self._layout, self._plan, self._destination
        if not layout.channel_axis:
            target = destination.outs[0][rows]
        elif first_column < plan.first_column or end_column > plan.stop_column:
            return None
        elif layout.chunk_columns == 1:
            target = destination.outs[first_column - plan.first_column][rows]
        elif destination.block is not None:
            target = destination.block[
                rows,
                first_column - plan.first_column : end_column
                - plan.first_column,
            ]
        else:
            return None
        if (
            target.dtype != layout.dtype
            or target.size != self._chunk_size
            or not target.flags.c_contiguous
            or not target.flags.writeable
        ):
            return None
        return target


@dataclass(frozen=True, slots=True, eq=False)
class BlockRead:
    """A read of rows and channels into arrays that the caller owns.

    Attributes:
        array: An array with a channel axis as axis 1.
        start: The first row.
        stop: The row after the last one. A stop past the last row reads the
            rows that exist.
        first_column: The first channel.
        stop_column: One past the last channel. A stop past the last channel
            reads the channels that exist.
        outs: One writable array for each channel that exists in the range, in
            channel order. Each holds the rows that exist in the range, so it
            has shape (rows, *trailing). When select is set, the trailing
            axes exclude the last axis of a row.
        select: The index along the last axis of a row to read, or None to
            read the whole row.
        rows_block: An array of shape (channels, rows) whose row k is
            outs[k], or None when outs are not rows of one array. A chunk of
            several channels then fills its rows of the block with one
            copy.
    """

    array: ArrayLike
    start: int
    stop: int
    first_column: int
    stop_column: int
    outs: Sequence[npt.NDArray[Any]]
    select: int | None = None
    rows_block: npt.NDArray[Any] | None = None


type _DirectRead = tuple[ReadLayout, _DirectPlan, _Destination]


def read_into(
    reads: Sequence[BlockRead], max_workers: int = READ_WORKERS
) -> None:
    """Read each request into the arrays of its outs.

    One call to the store takes every cold shard index. The data ranges of all
    requests then split into tasks of at most READ_BATCH_BYTES. Each task
    fetches its ranges and decodes their chunks straight into the outs, on a
    pool that every read shares. One task runs on the calling thread. A chunk
    that fills whole contiguous rows of an out decodes into it. Any other
    chunk decodes into scratch memory and the rows that the read needs are
    copied from there, in one copy for all channels of the chunk when a
    request has a rows_block. A chunk or shard object that is absent takes the
    fill value of its array. An array with no layout from read_layout reads
    through zarr.

    Args:
        reads: The requests to read.
        max_workers: The most tasks in flight. 1 runs every task on the
            calling thread. READ_WORKERS caps it.

    Raises:
        ValueError: If max_workers is below 1, if a row or channel range is
            negative or reversed, if a request has other outs than it needs,
            or if a shard is corrupt. The message names the array and the
            shard.
    """
    if max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers}")
    direct: list[_DirectRead] = []
    finishers: list[Callable[[], None]] = []
    for read in reads:
        _check_row_range(read.start, read.stop)
        _check_column_range(read.first_column, read.stop_column)
        columns = (read.first_column, read.stop_column)
        layout = read_layout(read.array)
        if layout is None:
            _read_through_zarr(read)
            continue
        plan = _plan_direct(layout, read.start, read.stop, columns)
        if layout.channel_axis:
            destination = _destination(read, layout, plan)
        else:
            destination, copies = _whole_row_destination(read, layout, plan)
            finishers.extend(copies)
        if plan is not None and destination.outs:
            direct.append((layout, plan, destination))
    _read_direct(direct, max_workers)
    for finish in finishers:
        finish()


def _destination(
    read: BlockRead, layout: ReadLayout, plan: _DirectPlan | None
) -> _Destination:
    """Return the destination of a request, after checking its outs."""
    columns = (read.first_column, read.stop_column)
    first, stop = _window(layout, columns)
    wanted = 0 if plan is None else plan.stop - plan.start
    outs = tuple(read.outs)
    _check_outs(read, max(0, stop - first), wanted)
    return _Destination(outs, None, read.select, read.rows_block)


def _check_outs(read: BlockRead, width: int, rows: int) -> None:
    """Raise ValueError unless there are width outs of rows rows each."""
    if len(read.outs) != width or any(
        out.shape[0] != rows for out in read.outs
    ):
        where = _describe(
            read.array.path,
            read.start,
            read.stop,
            (read.first_column, read.stop_column),
        )
        raise ValueError(f"read of {where} needs {width} outs of {rows} rows")


def _whole_row_destination(
    read: BlockRead, layout: ReadLayout, plan: _DirectPlan | None
) -> tuple[_Destination, list[Callable[[], None]]]:
    """Return the destination of a request on an array of whole-row chunks.

    Every chunk of such an array holds all channels. An array of one channel
    decodes into the out. Otherwise the rows decode into a temporary array,
    and the returned functions copy the channels from it once the read ends.
    """
    shape = read.array.shape
    first = min(read.first_column, shape[1])
    stop = min(read.stop_column, shape[1])
    width = max(0, stop - first)
    wanted = 0 if plan is None else plan.stop - plan.start
    outs = tuple(read.outs)
    _check_outs(read, width, wanted)
    if plan is None or width == 0:
        return _Destination(()), []
    out = outs[0]
    if (
        shape[1] == 1
        and read.select is None
        and out.dtype == layout.dtype
        and out.flags.c_contiguous
    ):
        return _Destination((out.reshape(wanted, 1, *out.shape[1:]),)), []
    temporary = np.empty((wanted, *layout.trailing_shape), layout.dtype)

    def finish() -> None:
        for number, out in enumerate(outs):
            part = temporary[:, first + number]
            out[...] = part if read.select is None else part[..., read.select]

    return _Destination((temporary,)), [finish]


def _read_through_zarr(read: BlockRead) -> None:
    """Fill the outs of a request from zarr."""
    array = zarr_array(read.array)
    block = np.asarray(
        array[read.start : read.stop, read.first_column : read.stop_column]
    )
    _check_outs(read, block.shape[1], block.shape[0])
    for number, out in enumerate(read.outs):
        part = block[:, number]
        out[...] = part if read.select is None else part[..., read.select]


@dataclass(frozen=True, slots=True, eq=False)
class _Piece:
    """One ranged read of a shard object and the chunks that it holds.

    Attributes:
        read: The position of the read in the call.
        run: The chunks of the read that the shard holds.
        path: The store path of the shard object.
        byte_range: The range and its chunks.
        data: The bytes of the whole shard object when an earlier call took
            it, or None to fetch the range.
    """

    read: int
    run: _ShardRun
    path: StorePath
    byte_range: ByteRange
    data: npt.NDArray[np.uint8] | None


def _read_direct(reads: Sequence[_DirectRead], max_workers: int) -> None:
    """Fetch and decode the reads into their destinations."""
    if not reads:
        return
    placements = [
        _Placement(layout, plan, destination)
        for layout, plan, destination in reads
    ]
    jobs = [
        (number, layout, run, layout.shard_path(run.shard))
        for number, (layout, plan, _) in enumerate(reads)
        for run in plan.runs
    ]
    loaded = _load_shards(
        [(layout, run, path) for _, layout, run, path in jobs]
    )
    pieces: list[_Piece] = []
    for number, layout, run, path in jobs:
        shard = loaded[_shard_key(layout, run, path)]
        if shard is None:
            placements[number].fill(run, run.slots, run.columns)
            continue
        plan = plan_shard(
            shard.index, layout.column_slots, run.slots, run.columns
        )
        for slot, column in plan.missing:
            placements[number].fill(run, (slot, slot + 1), (column, column + 1))
        pieces.extend(
            _Piece(number, run, path, item, shard.data) for item in plan.ranges
        )
    groups = batch_ranges(
        [item.byte_range.stop - item.byte_range.start for item in pieces],
        min(max_workers, READ_WORKERS),
    )
    # A read of one task has no other task to run beside it, so the chunks of
    # its ranges decode together instead.
    split = min(max_workers, SPLIT_DECODE_GROUPS) if len(groups) == 1 else 1
    tasks = [
        partial(
            _decode_batch,
            [pieces[position] for position in group],
            placements,
            split,
        )
        for group in groups
    ]
    run_tasks(tasks, max_workers)


def _decode_batch(
    batch: Sequence[_Piece], placements: Sequence[_Placement], groups: int = 1
) -> None:
    """Fetch the ranges of a batch with one store call and decode them.

    Args:
        batch: The ranges to fetch and decode.
        placements: The placement of each read of the call.
        groups: The most pieces to split the chunks of one range into, which
            decode at once. 1 decodes every range on this thread.
    """
    wanted = [item for item in batch if item.data is None]
    fetched = iter(
        get_objects(
            [
                (
                    item.path,
                    RangeByteRequest(
                        item.byte_range.start, item.byte_range.stop
                    ),
                )
                for item in wanted
            ]
        )
    )
    for item in batch:
        placement = placements[item.read]
        if item.data is not None:
            _place(placement, item, item.data, 0, groups)
            continue
        value = next(fetched)
        if isinstance(value, Exception):
            raise value
        if value is None:
            placement.fill_range(item.run, item.byte_range)
            continue
        _place(placement, item, value, item.byte_range.start, groups)


def _place(
    placement: _Placement,
    item: _Piece,
    data: npt.NDArray[np.uint8],
    data_offset: int,
    groups: int,
) -> None:
    """Decode the chunks of a piece, split over the pool when there are many."""
    count = item.byte_range.offsets.size
    if groups <= 1 or count < SPLIT_DECODE_CHUNKS:
        placement.place_range(item.run, item.byte_range, data, data_offset)
        return
    size = -(-count // groups)
    run_together(
        [
            partial(
                placement.place_range,
                item.run,
                item.byte_range,
                data,
                data_offset,
                slice(first, first + size),
            )
            for first in range(0, count, size)
        ]
    )


@dataclass(frozen=True, slots=True, eq=False)
class _LoadedShard:
    """The index of a shard, and its whole object when one request took it.

    Attributes:
        index: The index of the shard.
        data: The bytes of the whole shard object, or None.
    """

    index: ShardIndex
    data: npt.NDArray[np.uint8] | None


type _ShardKey = tuple[int, str, ShardCoordinates]


def _fetch_runs(
    reads: Sequence[tuple[ReadLayout, Sequence[_ShardRun]]],
) -> list[list[_FetchedShard | None]]:
    """Fetch the bytes of the runs of several reads.

    The fetch has two rounds, and each round makes one store call for each
    store. The first takes every index that the cache does not hold, once for
    each shard. A run of every chunk of a shard with no cached index takes the
    whole object, which holds the index. The second plans the ranges of every
    run and takes them all.

    Returns:
        For each read, the fetched bytes of each run. None marks a shard
        object that is absent.
    """
    jobs = [
        (layout, run, layout.shard_path(run.shard))
        for layout, runs in reads
        for run in runs
    ]
    loaded = _load_shards(jobs)
    fetched = _fetch_pieces(jobs, loaded)
    results: list[list[_FetchedShard | None]] = []
    position = 0
    for _, runs in reads:
        results.append(fetched[position : position + len(runs)])
        position += len(runs)
    return results


def _shard_key(
    layout: ReadLayout, run: _ShardRun, path: StorePath
) -> _ShardKey:
    """Return the key that names the shard of a run."""
    return id(path.store), layout.path, run.shard


def _index_bytes(layout: ReadLayout) -> int:
    """Return the bytes of the index of one shard, with its checksum."""
    entries = layout.chunks_per_shard * layout.column_slots
    return _INDEX_ENTRY_BYTES * entries + _INDEX_CHECKSUM_BYTES


def _load_shards(
    jobs: Sequence[tuple[ReadLayout, _ShardRun, StorePath]],
) -> dict[_ShardKey, _LoadedShard | None]:
    """Return the index of every shard that the jobs touch.

    A shard object that is absent maps to None. Each cold shard takes one
    request, and the requests make one call for each store. The same round
    also fetches the indexes of the nearest uncached shards of each array that
    has a cold shard, up to SHARD_INDEX_PREFETCH_BYTES of indexes for each
    array. A shard that fails to fetch or parse in this way is left for the
    read that needs it.
    """
    loaded: dict[_ShardKey, _LoadedShard | None] = {}
    cold: dict[_ShardKey, tuple[ReadLayout, _ShardRun, StorePath]] = {}
    whole: set[_ShardKey] = set()
    for layout, run, path in jobs:
        key = _shard_key(layout, run, path)
        index = _SHARD_INDEXES.get(path.store, layout.path, run.shard)
        if index is not None:
            loaded[key] = _LoadedShard(index, None)
            continue
        cold.setdefault(key, (layout, run, path))
        if run.slots == (0, layout.chunks_per_shard) and run.columns == (
            0,
            layout.column_slots,
        ):
            whole.add(key)
    neighbors = _neighbor_jobs(cold.values())
    requests: list[ObjectRequest] = [
        (
            path,
            None if key in whole else SuffixByteRequest(_index_bytes(layout)),
        )
        for key, (layout, _, path) in cold.items()
    ]
    requests.extend(
        (path, SuffixByteRequest(_index_bytes(layout)))
        for layout, _, path in neighbors
    )
    fetched = get_objects(requests)
    for position, (key, (layout, run, path)) in enumerate(cold.items()):
        loaded[key] = _parse_shard(
            layout, run.shard, path, fetched[position], key in whole
        )
    for (layout, shard, path), value in zip(
        neighbors, fetched[len(cold) :], strict=True
    ):
        if isinstance(value, np.ndarray):
            with contextlib.suppress(ValueError):
                _parse_shard(layout, shard, path, value, whole=False)
    return loaded


def _shard_grid(layout: ReadLayout) -> tuple[int, int]:
    """Return the shards along axis 0 and along axis 1 of an array."""
    shard_rows = layout.chunk_rows * layout.chunks_per_shard
    row_shards = -(-layout.length // shard_rows)
    if not layout.channel_axis:
        return row_shards, 1
    chunk_columns = -(-layout.columns // layout.chunk_columns)
    return row_shards, -(-chunk_columns // layout.column_slots)


def _neighbor_jobs(
    cold: Iterable[tuple[ReadLayout, _ShardRun, StorePath]],
) -> list[tuple[ReadLayout, ShardCoordinates, StorePath]]:
    """Return the uncached shards whose indexes ride along with a cold round.

    The shards of an array are numbered row-major. Each array that has a cold
    shard adds the nearest uncached shards, up to SHARD_INDEX_PREFETCH_BYTES
    of indexes.
    """
    wanted: dict[tuple[int, str], set[int]] = {}
    arrays: dict[tuple[int, str], tuple[ReadLayout, StorePath]] = {}
    for layout, run, path in cold:
        key = (id(path.store), layout.path)
        arrays.setdefault(key, (layout, path))
        _, column_shards = _shard_grid(layout)
        column = run.shard[1] if layout.channel_axis else 0
        wanted.setdefault(key, set()).add(run.shard[0] * column_shards + column)
    return [
        (layout, shard, layout.shard_path(shard))
        for key, (layout, path) in arrays.items()
        for shard in _neighbor_shards(layout, path, wanted[key])
    ]


def _neighbor_shards(
    layout: ReadLayout, path: StorePath, wanted: set[int]
) -> list[ShardCoordinates]:
    """Return the nearest uncached shards of one array, nearest first."""
    row_shards, column_shards = _shard_grid(layout)

    def coordinates(number: int) -> ShardCoordinates:
        row, column = divmod(number, column_shards)
        return (row, column) if layout.channel_axis else (row,)

    def cached(number: int) -> bool:
        index = _SHARD_INDEXES.get(path.store, layout.path, coordinates(number))
        return index is not None

    numbers = nearest_shards(
        wanted,
        row_shards * column_shards,
        SHARD_INDEX_PREFETCH_BYTES // _index_bytes(layout),
        cached,
    )
    return [coordinates(number) for number in numbers]


def _fetch_pieces(
    jobs: Sequence[tuple[ReadLayout, _ShardRun, StorePath]],
    loaded: Mapping[_ShardKey, _LoadedShard | None],
) -> list[_FetchedShard | None]:
    """Fetch the ranges that read the chunks of every run.

    Returns:
        The plan and the bytes of the ranges of each run. None when the shard
        object is absent or vanished.
    """
    plans: list[ShardPlan | None] = []
    requests: list[ObjectRequest] = []
    for layout, run, path in jobs:
        shard = loaded[_shard_key(layout, run, path)]
        plan = (
            None
            if shard is None
            else plan_shard(
                shard.index, layout.column_slots, run.slots, run.columns
            )
        )
        plans.append(plan)
        if plan is not None and shard is not None and shard.data is None:
            requests.extend(
                (path, RangeByteRequest(item.start, item.stop))
                for item in plan.ranges
            )
    fetched = iter(get_objects(requests))
    results: list[_FetchedShard | None] = []
    for (layout, run, path), plan in zip(jobs, plans, strict=True):
        shard = loaded[_shard_key(layout, run, path)]
        if plan is None or shard is None:
            results.append(None)
        elif shard.data is not None:
            results.append(
                _FetchedShard(plan, [(0, shard.data)] * len(plan.ranges))
            )
        else:
            results.append(_pieces(plan, [next(fetched) for _ in plan.ranges]))
    return results


def _pieces(plan: ShardPlan, values: Sequence[Fetched]) -> _FetchedShard | None:
    """Pair the ranges of a plan with their bytes, or None if one is absent."""
    pieces: list[tuple[int, npt.NDArray[np.uint8]]] = []
    for item, value in zip(plan.ranges, values, strict=True):
        if isinstance(value, Exception):
            raise value
        if value is None:
            return None
        pieces.append((item.start, value))
    return _FetchedShard(plan, pieces)


def _parse_shard(
    layout: ReadLayout,
    shard: ShardCoordinates,
    path: StorePath,
    value: Fetched,
    whole: bool,
) -> _LoadedShard | None:
    """Parse and cache the index of a shard from its fetched bytes.

    Args:
        layout: The layout of the array.
        shard: The coordinates of the shard.
        path: The store path of the shard object.
        value: The fetched bytes, the whole shard object if whole is true and
            the index otherwise.
        whole: Whether value holds the whole shard object.

    Returns:
        None when the shard object is absent.

    Raises:
        ValueError: If the index is corrupt.
    """
    if isinstance(value, Exception):
        raise value
    if value is None:
        return None
    table_bytes = _index_bytes(layout)
    table = value[-table_bytes:] if whole else value
    index = parse_index(
        table, layout.chunks_per_shard * layout.column_slots, layout.path, shard
    )
    _SHARD_INDEXES.put(path.store, layout.path, shard, index)
    return _LoadedShard(index, value if whole else None)


def read_int(array: Array[Any], index: int) -> int:
    """Return the element at index of a rank-1 integer array.

    Args:
        array: The array to read.
        index: The element to read.

    Raises:
        ValueError: If index is negative.
        IndexError: If index is past the last element.
    """
    if index < 0:
        raise ValueError(f"index must be at least 0, got {index}")
    return int(np.asarray(array[index]))


def read_store_bytes(group: Group, name: str) -> bytes | None:
    """Return the bytes stored at name beside the zarr.json of group.

    Args:
        group: The group whose zarr.json sits beside the object.
        name: The name of the object.

    Returns:
        The bytes, or None when the object is absent.
    """
    # FsspecStore has no get_sync, and every store has the async get.
    key = group.store_path / name
    buffer = sync(key.get(prototype=default_buffer_prototype()))
    return None if buffer is None else buffer.to_bytes()


def read_store_text(group: Group, name: str) -> str | None:
    """Return the text stored at name beside the zarr.json of group.

    Args:
        group: The group whose zarr.json sits beside the object.
        name: The name of the object.

    Returns:
        The decoded text, or None when the object is absent.

    Raises:
        UnicodeDecodeError: If the bytes of the object are not UTF-8.
    """
    data = read_store_bytes(group, name)
    return None if data is None else data.decode("utf-8")


def store_location(group: Group) -> str:
    """Return the URL of the store and path that hold group.

    A group in a local store, or in an FsspecStore over the local
    filesystem, gives a percent-encoded absolute file URL. A group in
    another FsspecStore gives the URL of its path in the filesystem of the
    store, with the protocol of that filesystem. A group in an FsspecStore
    over a caching filesystem gives an fsspec :: chain of the caching
    protocols. The chain ends in the URL of the group in the target
    filesystem. No part of that chain is percent-encoded. A group in an
    FsspecStore over an archive or a prefixed directory filesystem gives the
    URL of the group in the outer filesystem. That URL does not always
    reopen the group. A group in a wrapper store over a local store or an
    FsspecStore gives the URL of the store that the wrapper holds. A group
    in any other store, such as a zarr MemoryStore, gives zarr's own string
    for its store path. That string need not reopen the group, and a
    MemoryStore string never does.
    """
    store = group.store
    while isinstance(store, WrapperStore):
        store = store._store
    path = group.store_path.path
    if isinstance(store, LocalStore):
        # zarr's own string leaves # and ? unescaped in a file URL.
        return Path(store.root, path).absolute().as_uri()
    if isinstance(store, FsspecStore):
        return _fsspec_location(store, path)
    return str(group.store_path)


def _fsspec_location(store: FsspecStore, path: str) -> str:
    """Return the URL of path in store, as store_location describes it."""
    # zarr's own string for an FsspecStore is the repr of the store. The
    # join matches the one zarr makes for each key.
    prefix = store.path.rstrip("/")
    joined = (f"{prefix}/{path}" if prefix else path).rstrip("/")
    # zarr wraps a synchronous filesystem, and the wrapper holds it as
    # sync_fs.
    filesystem = getattr(store.fs, "sync_fs", store.fs)
    chain: list[str] = []
    # A caching filesystem keeps both its target filesystem and the protocol
    # of that target. A directory filesystem keeps no target_protocol.
    while hasattr(filesystem, "target_protocol") and hasattr(filesystem, "fs"):
        # fsspec before 2025.9.0 gives the protocol of the target for the
        # protocol of a caching filesystem instance.
        chain.append(_protocols(type(filesystem).protocol)[0])
        filesystem = getattr(filesystem.fs, "sync_fs", filesystem.fs)
    if chain:
        # fsspec does not percent-decode a URL inside a chain.
        return "::".join([*chain, str(filesystem.unstrip_protocol(joined))])
    if set(_protocols(filesystem.protocol)) & _LOCAL_PROTOCOLS:
        # fsspec leaves # and ? unescaped in a file URL.
        return Path(joined).absolute().as_uri()
    return str(filesystem.unstrip_protocol(joined))


def _protocols(protocol: str | Sequence[str]) -> tuple[str, ...]:
    """Return the protocol of an fsspec filesystem as a tuple.

    The main protocol comes first.
    """
    return (protocol,) if isinstance(protocol, str) else tuple(protocol)


def close_store(group: Group) -> None:
    """Close the store that holds group. A second call has no effect.

    The reader drops the shard indexes it holds for the store.
    """
    _SHARD_INDEXES.evict_store(group.store)
    group.store.close()
