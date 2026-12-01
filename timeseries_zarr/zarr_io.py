"""Zarr v3 calls for the writer and the reader."""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, cast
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
from zarr.core.group import GroupMetadata
from zarr.core.metadata import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore, StorePath, WrapperStore
from zarr.storage._common import make_store_path

from timeseries_zarr.constants import SHARD_INDEX_CACHE_BYTES
from timeseries_zarr.extras import missing_extra_message
from timeseries_zarr.shard_read import (
    ShardIndex,
    ShardIndexCache,
    chunk_span,
    decode_chunks,
    parse_index,
)
from timeseries_zarr.shards import (
    BufferShardSink,
    ChunkCodec,
    FileShardSink,
    ShardLayout,
    ShardSink,
)

# Handle types the other modules use to name what they pass and get.
type ZarrGroup = Group
type ZarrArray = Array[Any]
type BundleLocation = str | Path | Store | StorePath
type NodeMetadata = GroupMetadata | ArrayV3Metadata

_LOCAL_HOSTS = ("", "localhost")
_LOCAL_PROTOCOLS = frozenset({"file", "local"})
_FSSPEC = "fsspec"
_REMOTE_EXTRA = "remote"
_INDEX_ENTRY_BYTES = 16
_INDEX_CHECKSUM_BYTES = 4
_SHARD_INDEXES = ShardIndexCache(SHARD_INDEX_CACHE_BYTES)


@dataclass(frozen=True, slots=True)
class ReadLayout:
    """How read_rows decodes the shards of an array itself.

    Attributes:
        path: The path of the array in its store.
        dtype: The element type.
        codec: The compression of every inner chunk.
        chunk_rows: The rows of one inner chunk.
        chunks_per_shard: The chunk slots of one shard.
        trailing_shape: The shape of one row.
        length: The rows of the array.
        fill_value: The value of a row that no chunk holds.
        shard_path: The store path of the shard object with a given number
            along axis 0.
    """

    path: str
    dtype: np.dtype[Any]
    codec: ChunkCodec
    chunk_rows: int
    chunks_per_shard: int
    trailing_shape: tuple[int, ...]
    length: int
    fill_value: Any
    shard_path: Callable[[int], StorePath]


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
    metadata = chain.metadata
    store = array.store_path.store
    if store.read_only:
        raise ValueError(f"the store of {array.path} is read-only")
    fill_value = np.asarray(metadata.fill_value).item()
    trailing = (
        (0,) * (len(array.shape) - 1)
        if column is None
        else (column, *(0,) * (len(array.shape) - 2))
    )
    root = Path(store.root) if isinstance(store, LocalStore) else None

    def open_sink(index: int) -> ShardSink:
        key = metadata.encode_chunk_key((index, *trailing))
        if root is not None:
            return FileShardSink(root / array.store_path.path / key)
        target = array.store_path / key

        def save(data: bytes) -> None:
            sync(target.set(default_buffer_prototype().buffer.from_bytes(data)))

        return BufferShardSink(save)

    return ShardLayout(
        dtype=chain.dtype,
        chunk_rows=chain.chunk_rows,
        chunks_per_shard=chain.chunks_per_shard,
        trailing_shape=array.shape[1:] if column is None else array.shape[2:],
        length=array.shape[0],
        codec=chain.codec,
        fill_value=fill_value,
        open_sink=open_sink,
    )


class _Chain(NamedTuple):
    """The facts of an array whose codec chain is the one shards.py writes."""

    metadata: ArrayV3Metadata
    dtype: np.dtype[Any]
    codec: ChunkCodec
    chunk_rows: int
    chunks_per_shard: int


def _check_chain(
    array: Array[Any], *, writer: bool, column: int | None = None
) -> _Chain:
    """Return the facts of array when it holds the chain shards.py writes.

    The chain is v3 metadata and the codecs that _chunk_codec checks. Every
    chunk and shard holds whole rows, or with a column, one channel of whole
    rows.

    Args:
        array: The array to check.
        writer: Whether the shard writer will encode the array. A reader
            accepts any blosc shuffle and block size, and a writer needs
            bitshuffle and block size 0.
        column: The column the shard writer will write, or None to check for
            whole rows.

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
    if column is None:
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
    found = f"{path} has codecs {metadata.codecs}"
    match metadata.codecs:
        case (ShardingCodec() as sharding,):
            pass
        case _:
            raise ValueError(f"{found}; expected one sharding_indexed codec")
    # A one-byte dtype has no byte order, and zarr stores None for it.
    endians = ("little", None) if dtype.itemsize == 1 else ("little",)
    inner = (
        "bytes (little-endian) then zstd without a checksum, or bytes "
        "(little-endian) then blosc with cname zstd or lz4 and a typesize "
        f"of {dtype.itemsize}"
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
            raise ValueError(f"{found}; the inner codecs must be {inner}")
    match sharding.index_codecs:
        case (BytesCodec(endian="little"), Crc32cCodec()):
            pass
        case _:
            raise ValueError(
                f"{found}; the index codecs must be bytes (little-endian) "
                "then crc32c"
            )
    if sharding.index_location != "end":
        raise ValueError(
            f"{found}; the index location must be end, got "
            f"{sharding.index_location}"
        )
    return codec


def read_layout(array: Array[Any]) -> ReadLayout | None:
    """Return the layout that read_rows needs to decode array, or None.

    An array has a layout when it holds the chain that shard_layout writes and
    its dtype is little-endian. A blosc chunk may use any shuffle and block
    size. The store may be read-only.

    Args:
        array: The array to read.

    Returns:
        The layout, or None when the array is anything else. The array then
        reads through zarr.
    """
    try:
        chain = _check_chain(array, writer=False)
    except ValueError:
        return None
    if chain.dtype != chain.dtype.newbyteorder("<"):
        return None
    metadata = chain.metadata
    trailing = (0,) * (len(array.shape) - 1)

    def shard_path(index: int) -> StorePath:
        return array.store_path / metadata.encode_chunk_key((index, *trailing))

    return ReadLayout(
        path=array.path,
        dtype=chain.dtype,
        codec=chain.codec,
        chunk_rows=chain.chunk_rows,
        chunks_per_shard=chain.chunks_per_shard,
        trailing_shape=array.shape[1:],
        length=array.shape[0],
        fill_value=np.asarray(metadata.fill_value).item(),
        shard_path=shard_path,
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
    try:
        root = zarr.open_group(
            _local_location(_read_only_store_path(location)),
            mode="r",
            zarr_format=3,
            storage_options=storage_options,
        )
    except ModuleNotFoundError as error:
        # The module reported missing can be a submodule of fsspec.
        if (error.name or "").partition(".")[0] != _FSSPEC:
            raise
        raise ImportError(
            missing_extra_message(_FSSPEC, _REMOTE_EXTRA), name=_FSSPEC
        ) from error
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
    return root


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


type _FetchedShard = tuple[ShardIndex, int, npt.NDArray[np.uint8]]


@dataclass(frozen=True, slots=True)
class _DirectPlan:
    """The shards and slots that a row range touches.

    Attributes:
        start: The first row, clipped to the array.
        stop: The row after the last one, clipped to the array.
        runs: The shard number, first slot, and stop slot of each shard.
        first_row: The first row of the first run.
        end_row: The row after the last row of the last run.
    """

    start: int
    stop: int
    runs: tuple[tuple[int, int, int], ...]
    first_row: int
    end_row: int


@dataclass(frozen=True, slots=True, eq=False)
class RowsFetch:
    """The shard bytes of one read_rows request, fetched ahead of the decode.

    Attributes:
        array: The array to read.
        start: The first row of the request.
        stop: The row after the last one of the request.
        layout: The layout of array.
        plan: The shards and slots the request touches, or None when the
            request holds no rows.
        shards: The fetched bytes of each run of plan, in order.
    """

    array: Array[Any]
    start: int
    stop: int
    layout: ReadLayout
    plan: _DirectPlan | None
    shards: list[_FetchedShard | None]


def read_rows(
    array: Array[Any],
    start: int,
    stop: int,
    fetch: RowsFetch | None = None,
) -> npt.NDArray[Any]:
    """Return rows start through stop - 1 of array.

    A stop past the last row returns the rows that exist, which may be none.
    An array that has a layout from read_layout decodes its chunks in the
    calling thread, and the result is a view of the decoded chunks. Any other
    array reads through zarr.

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
    _check_row_range(start, stop)
    if fetch is None:
        layout = read_layout(array)
        if layout is None:
            return np.asarray(array[start:stop])
        plan = _plan_direct(layout, start, stop)
        shards = sync(_fetch_shards(layout, plan.runs)) if plan else []
        fetch = RowsFetch(array, start, stop, layout, plan, shards)
    elif fetch.array is not array or (fetch.start, fetch.stop) != (start, stop):
        raise ValueError(
            f"fetch holds rows [{fetch.start}, {fetch.stop}) of array "
            f"{fetch.layout.path}, expected rows [{start}, {stop}) of array "
            f"{array.path}"
        )
    return _decode_direct(fetch)


def fetch_rows(
    requests: Sequence[tuple[Array[Any], int, int]],
) -> list[RowsFetch | None]:
    """Fetch the shard bytes of several read_rows requests in one store call.

    Each request is an array with the start and stop of read_rows. The fetches
    of every request run together in one call to the store.

    Args:
        requests: The array, start, and stop of each read.

    Returns:
        One entry per request. An array with no layout from read_layout gets
        None, and read_rows then reads it through zarr. Pass every other
        entry to read_rows with the same array, start, and stop.

    Raises:
        ValueError: If a start is negative or a stop is less than its start,
            or if a shard is corrupt. The message names the array and the
            shard.
    """
    planned: list[
        tuple[int, Array[Any], int, int, ReadLayout, _DirectPlan | None]
    ] = []
    for position, (array, start, stop) in enumerate(requests):
        _check_row_range(start, stop)
        layout = read_layout(array)
        if layout is not None:
            plan = _plan_direct(layout, start, stop)
            planned.append((position, array, start, stop, layout, plan))
    runs = [(item[4], item[5].runs) for item in planned if item[5] is not None]
    fetched = iter(sync(_fetch_all(runs)) if runs else [])
    results: list[RowsFetch | None] = [None] * len(requests)
    for position, array, start, stop, layout, plan in planned:
        shards = next(fetched) if plan is not None else []
        results[position] = RowsFetch(array, start, stop, layout, plan, shards)
    return results


def _check_row_range(start: int, stop: int) -> None:
    """Raise ValueError unless 0 <= start <= stop."""
    if start < 0 or stop < start:
        raise ValueError(
            f"row range must have 0 <= start <= stop, got [{start}, {stop})"
        )


def _plan_direct(
    layout: ReadLayout, start: int, stop: int
) -> _DirectPlan | None:
    """Return the shards that rows [start, stop) touch, or None if none."""
    stop = min(stop, layout.length)
    if start >= stop:
        return None
    chunk_rows = layout.chunk_rows
    shard_rows = chunk_rows * layout.chunks_per_shard
    runs: list[tuple[int, int, int]] = []
    for shard in range(start // shard_rows, (stop - 1) // shard_rows + 1):
        base = shard * shard_rows
        first_slot = (max(start, base) - base) // chunk_rows
        stop_slot = -(-(min(stop, base + shard_rows) - base) // chunk_rows)
        runs.append((shard, first_slot, stop_slot))
    return _DirectPlan(
        start,
        stop,
        tuple(runs),
        runs[0][0] * shard_rows + runs[0][1] * chunk_rows,
        runs[-1][0] * shard_rows + runs[-1][2] * chunk_rows,
    )


def _decode_direct(fetch: RowsFetch) -> npt.NDArray[Any]:
    """Return the rows of a fetched request, decoded here."""
    layout, plan = fetch.layout, fetch.plan
    if plan is None:
        return np.empty((0, *layout.trailing_shape), dtype=layout.dtype)
    chunk_rows = layout.chunk_rows
    shard_rows = chunk_rows * layout.chunks_per_shard
    out = np.empty(
        (plan.end_row - plan.first_row, *layout.trailing_shape), layout.dtype
    )
    for (shard, first_slot, stop_slot), found in zip(
        plan.runs, fetch.shards, strict=True
    ):
        begin = shard * shard_rows + first_slot * chunk_rows - plan.first_row
        target = out[begin : begin + (stop_slot - first_slot) * chunk_rows]
        if found is None:
            target[...] = layout.fill_value
            continue
        index, data_offset, data = found
        decode_chunks(
            data,
            data_offset,
            index,
            first_slot,
            stop_slot,
            target,
            layout.fill_value,
            chunk_rows,
            layout.path,
            shard,
            codec=layout.codec.name,
        )
    return out[plan.start - plan.first_row : plan.stop - plan.first_row]


async def _fetch_shards(
    layout: ReadLayout, runs: Sequence[tuple[int, int, int]]
) -> list[_FetchedShard | None]:
    """Fetch the bytes of every run at once, one coroutine for each shard."""
    return await asyncio.gather(*(_fetch_shard(layout, *run) for run in runs))


async def _fetch_all(
    reads: Sequence[tuple[ReadLayout, Sequence[tuple[int, int, int]]]],
) -> list[list[_FetchedShard | None]]:
    """Fetch the runs of several arrays at once."""
    return list(
        await asyncio.gather(
            *(_fetch_shards(layout, runs) for layout, runs in reads)
        )
    )


async def _fetch_shard(
    layout: ReadLayout, shard: int, first_slot: int, stop_slot: int
) -> _FetchedShard | None:
    """Fetch the bytes that decode the chunks of a run from a shard object.

    A run of every slot of a shard with no cached index takes the whole object
    in one request. Any other run takes the index first, unless the cache holds
    it, then one range that holds its chunks.

    Returns:
        The index, the offset of the data in the shard object, and the data.
        None when the shard object is absent.
    """
    path = layout.shard_path(shard)
    prototype = default_buffer_prototype()
    slots = layout.chunks_per_shard
    table_bytes = _INDEX_ENTRY_BYTES * slots + _INDEX_CHECKSUM_BYTES
    index = _SHARD_INDEXES.get(path.store, layout.path, (shard,))
    if index is None:
        if first_slot == 0 and stop_slot == slots:
            whole = await path.get(prototype)
            if whole is None:
                return None
            data = whole.as_numpy_array()
            index = parse_index(data[-table_bytes:], slots, layout.path, shard)
            _SHARD_INDEXES.put(path.store, layout.path, (shard,), index)
            return index, 0, data
        table = await path.get(prototype, SuffixByteRequest(table_bytes))
        if table is None:
            return None
        index = parse_index(table.as_numpy_array(), slots, layout.path, shard)
        _SHARD_INDEXES.put(path.store, layout.path, (shard,), index)
    span = chunk_span(index, first_slot, stop_slot)
    if span is None:
        return index, 0, np.empty(0, dtype=np.uint8)
    chunks = await path.get(prototype, RangeByteRequest(*span))
    if chunks is None:
        return None
    return index, span[0], chunks.as_numpy_array()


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
    # FsspecStore has no get_sync, and every store has the async get.
    key = group.store_path / name
    buffer = sync(key.get(prototype=default_buffer_prototype()))
    if buffer is None:
        return None
    return buffer.to_bytes().decode("utf-8")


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
