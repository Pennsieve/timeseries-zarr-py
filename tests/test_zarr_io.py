import gc
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import google_crc32c
import numpy as np
import pytest
import zarr
from zarr import Array, Group
from zarr.abc.store import RangeByteRequest, Store
from zarr.buffer import default_buffer_prototype
from zarr.buffer.cpu import Buffer
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    GzipCodec,
    ShardingCodec,
    ZstdCodec,
)
from zarr.core.metadata import ArrayV3Metadata
from zarr.core.sync import sync
from zarr.errors import ContainsGroupError, GroupNotFoundError
from zarr.storage import (
    FsspecStore,
    LocalStore,
    LoggingStore,
    MemoryStore,
    StorePath,
    WrapperStore,
)

from tests.conftest import ArrayContinuousSource
from tests.test_bundle import _SPEC_OPTS
from timeseries_zarr import open_bundle, zarr_io
from timeseries_zarr.attrs import root_attrs
from timeseries_zarr.bundle import write_bundle
from timeseries_zarr.extras import missing_extra_message
from timeseries_zarr.shards import (
    ArrayWriter,
    BufferShardSink,
    ChunkCodec,
    FileShardSink,
)
from timeseries_zarr.types import WriteOpts
from timeseries_zarr.zarr_io import (
    _SHARD_INDEXES,
    ArrayHandle,
    BlockRead,
    ChannelArray,
    _local_location,
    array_metadata,
    close_store,
    consolidate,
    create_array,
    create_group_with_attrs,
    create_nodes,
    descendants,
    fetch_rows,
    group_metadata,
    open_detached_root,
    open_group,
    open_root,
    open_root_with_object,
    open_store_path,
    read_columns,
    read_int,
    read_into,
    read_layout,
    read_rows,
    read_store_text,
    shard_layout,
    split_documents,
    store_location,
    time_shard_layout,
    write_region,
    zarr_array,
)


@pytest.fixture(autouse=True)
def no_index_prefetch(monkeypatch):
    """Keep the request counts of the tests below to the shards they name."""
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", 0)


def test_open_group_creates_when_absent(tmp_path):
    path = tmp_path / "bundle"
    assert not path.exists()
    group = open_group(path)
    assert isinstance(group, Group)
    assert path.exists()


def test_open_group_is_v3(tmp_path):
    group = open_group(tmp_path / "bundle")
    assert group.metadata.zarr_format == 3


def test_open_group_opens_existing_in_place(tmp_path):
    path = tmp_path / "bundle"
    open_group(path).attrs["marker"] = "kept"
    reopened = open_group(path)
    assert reopened.attrs["marker"] == "kept"


def test_create_group_with_attrs_creates_child(tmp_path):
    path = tmp_path / "bundle"
    root = open_group(path)
    child = create_group_with_attrs(root, "0", {})
    assert isinstance(child, Group)
    assert "0" in open_group(path)


def test_create_group_with_attrs_sets_attrs_verbatim(tmp_path):
    path = tmp_path / "bundle"
    attrs = {
        "id": "N:ch:abc",
        "rate_hz": 32000.0,
        "start_us": 1000,
        "kind": "continuous",
    }
    create_group_with_attrs(open_group(path), "0", attrs)
    assert dict(open_group(path)["0"].attrs) == attrs


def test_create_group_with_attrs_empty_attrs(tmp_path):
    path = tmp_path / "bundle"
    create_group_with_attrs(open_group(path), "0", {})
    assert dict(open_group(path)["0"].attrs) == {}


def test_create_array_shape_and_dtype(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "lvl",
        (1000,),
        np.float32,
        (256,),
        (512,),
        {},
        ChunkCodec("zstd", 5),
    )
    arr = open_group(path)["lvl"]
    assert arr.shape == (1000,)
    assert arr.dtype == np.float32


def test_create_array_chunk_and_shard_grid(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "lvl",
        (1000,),
        np.float32,
        (256,),
        (512,),
        {},
        ChunkCodec("zstd", 5),
    )
    arr = open_group(path)["lvl"]
    assert arr.chunks == (256,)
    assert arr.shards == (512,)


def test_create_array_rank2_keeps_envelope_axis(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "lvl",
        (500, 2),
        np.float32,
        (256, 2),
        (512, 2),
        {},
        ChunkCodec("zstd", 5),
    )
    arr = open_group(path)["lvl"]
    assert arr.shape == (500, 2)
    assert arr.chunks == (256, 2)
    assert arr.shards == (512, 2)


def test_create_array_uses_zstd_at_level(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "lvl",
        (1000,),
        np.float32,
        (256,),
        (512,),
        {},
        ChunkCodec("zstd", 7),
    )
    arr = open_group(path)["lvl"]
    sharding = arr.metadata.codecs[0]
    assert isinstance(sharding, ShardingCodec)
    assert any(
        isinstance(c, ZstdCodec) and c.level == 7 for c in sharding.codecs
    )


@pytest.mark.parametrize("cname", ["zstd", "lz4"])
@pytest.mark.parametrize("dtype", [np.float32, np.uint32, np.int64, np.uint8])
def test_blosc_arrays_declare_a_bitshuffle_chain_with_the_item_size(
    tmp_path, cname, dtype
):
    path = tmp_path / "bundle"
    codec = ChunkCodec("blosc", 3, cname)
    create_array(open_group(path), "a", (10,), dtype, (5,), (10,), {}, codec)
    created = json.loads((path / "a" / "zarr.json").read_text())
    metadata = array_metadata((10,), dtype, (5,), (10,), codec, {})
    declared = json.loads(json.dumps(metadata.to_dict()))
    chain = created["codecs"][0]["configuration"]["codecs"]
    assert chain[1] == {
        "name": "blosc",
        "configuration": {
            "typesize": np.dtype(dtype).itemsize,
            "cname": cname,
            "clevel": 3,
            "shuffle": "bitshuffle",
            "blocksize": 0,
        },
    }
    assert declared["codecs"] == created["codecs"]


def _inner_bytes_codec(document):
    sharding = document["codecs"][0]
    assert sharding["name"] == "sharding_indexed"
    codec = sharding["configuration"]["codecs"][0]
    assert codec["name"] == "bytes"
    return codec


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.uint16, np.uint32])
def test_multi_byte_arrays_declare_little_endian_bytes(tmp_path, dtype):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "a",
        (10,),
        dtype,
        (5,),
        (10,),
        {},
        ChunkCodec("zstd", 3),
    )
    created = json.loads((path / "a" / "zarr.json").read_text())
    declared = array_metadata(
        (10,), dtype, (5,), (10,), ChunkCodec("zstd", 3), {}
    ).to_dict()
    for document in (created, declared):
        assert _inner_bytes_codec(document)["configuration"] == {
            "endian": "little"
        }


def test_one_byte_arrays_declare_no_big_endian_bytes(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "a",
        (10,),
        np.uint8,
        (5,),
        (10,),
        {},
        ChunkCodec("zstd", 3),
    )
    created = json.loads((path / "a" / "zarr.json").read_text())
    declared = array_metadata(
        (10,), np.uint8, (5,), (10,), ChunkCodec("zstd", 3), {}
    ).to_dict()
    for document in (created, declared):
        configuration = _inner_bytes_codec(document).get("configuration", {})
        assert configuration.get("endian", "little") == "little"
    assert _inner_bytes_codec(created) == _inner_bytes_codec(declared)


def test_create_array_sets_attrs_verbatim(tmp_path):
    path = tmp_path / "bundle"
    attrs = {"period_us": 31.25}
    create_array(
        open_group(path),
        "lvl",
        (1000,),
        np.float32,
        (256,),
        (512,),
        attrs,
        ChunkCodec("zstd", 5),
    )
    assert dict(open_group(path)["lvl"].attrs) == attrs


def _make_array(path, shape):
    chunk = (4, *shape[1:])
    shard = (8, *shape[1:])
    return create_array(
        open_group(path),
        "lvl",
        shape,
        np.float32,
        chunk,
        shard,
        {},
        ChunkCodec("zstd", 5),
    )


def test_write_region_rank1_at_offset(tmp_path):
    path = tmp_path / "bundle"
    arr = _make_array(path, (10,))
    block = np.array([1, 2, 3, 4], dtype=np.float32)
    write_region(arr, 2, block)
    assert np.array_equal(open_group(path)["lvl"][2:6], block)


def test_write_region_rank2_envelope(tmp_path):
    path = tmp_path / "bundle"
    arr = _make_array(path, (10, 2))
    block = np.array([[0, 1], [2, 3], [4, 5]], dtype=np.float32)
    write_region(arr, 1, block)
    assert np.array_equal(open_group(path)["lvl"][1:4], block)


def test_write_region_multiple_regions_tile_full_array(tmp_path):
    path = tmp_path / "bundle"
    arr = _make_array(path, (10,))
    full = np.arange(10, dtype=np.float32)
    write_region(arr, 0, full[:6])
    write_region(arr, 6, full[6:])
    assert np.array_equal(open_group(path)["lvl"][:], full)


def _shard_files(path, name):
    """Return the shard files under the array named name, newest key last."""
    return sorted(
        f.relative_to(path).as_posix()
        for f in (path / name).rglob("*")
        if f.is_file() and f.name != "zarr.json"
    )


def test_create_array_writes_all_fill_shards_rank1(tmp_path):
    path = tmp_path / "bundle"
    arr = create_array(
        open_group(path),
        "lvl",
        (12,),
        np.float32,
        (4,),
        (8,),
        {},
        ChunkCodec("zstd", 5),
    )
    write_region(arr, 0, np.zeros(8, dtype=np.float32))
    write_region(arr, 8, np.zeros(4, dtype=np.float32))
    assert _shard_files(path, "lvl") == ["lvl/c/0", "lvl/c/1"]


def test_create_array_writes_all_fill_shard_rank2(tmp_path):
    path = tmp_path / "bundle"
    arr = create_array(
        open_group(path),
        "lvl",
        (6, 2),
        np.float32,
        (4, 2),
        (8, 2),
        {},
        ChunkCodec("zstd", 5),
    )
    write_region(arr, 0, np.zeros((6, 2), dtype=np.float32))
    assert _shard_files(path, "lvl") == ["lvl/c/0/0"]


def _build_tree(path):
    root = open_group(path)
    child = create_group_with_attrs(root, "0", {"kind": "continuous"})
    create_array(
        child, "lvl", (8,), np.float32, (4,), (8,), {}, ChunkCodec("zstd", 5)
    )
    return root


def test_consolidate_writes_inline_block(tmp_path):
    path = tmp_path / "bundle"
    consolidate(_build_tree(path))
    root_json = json.loads((path / "zarr.json").read_text())
    members = root_json["consolidated_metadata"]["metadata"]
    assert set(members) == {"0", "0/lvl"}


def test_consolidate_no_v2_sidecar(tmp_path):
    path = tmp_path / "bundle"
    consolidate(_build_tree(path))
    assert not (path / ".zmetadata").exists()


def test_consolidate_returns_none(tmp_path):
    path = tmp_path / "bundle"
    assert consolidate(_build_tree(path)) is None


def _node(path, *parts):
    return json.loads((path.joinpath(*parts) / "zarr.json").read_text())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_create_array_float_arrays_declare_nan_fill(tmp_path, dtype):
    path = tmp_path / "bundle"
    arr = create_array(
        open_group(path),
        "a",
        (16,),
        dtype,
        (4,),
        (8,),
        {},
        ChunkCodec("zstd", 5),
    )
    assert _node(path, "a")["fill_value"] == "NaN"
    assert np.isnan(arr[:]).all()


@pytest.mark.parametrize("dtype", [np.int64, np.uint8, np.uint16, np.uint32])
def test_create_array_integer_arrays_declare_zero_fill(tmp_path, dtype):
    path = tmp_path / "bundle"
    arr = create_array(
        open_group(path),
        "a",
        (16,),
        dtype,
        (4,),
        (8,),
        {},
        ChunkCodec("zstd", 5),
    )
    assert _node(path, "a")["fill_value"] == 0
    assert not arr[:].any()


def test_create_array_stores_dimension_names(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "a",
        (16, 2),
        np.float32,
        (4, 2),
        (8, 2),
        {},
        ChunkCodec("zstd", 5),
        dimension_names=("time", None),
    )
    assert _node(path, "a")["dimension_names"] == ["time", None]


def test_create_array_without_dimension_names_stores_none(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "a",
        (16,),
        np.float32,
        (4,),
        (8,),
        {},
        ChunkCodec("zstd", 5),
    )
    assert "dimension_names" not in _node(path, "a")


def test_create_array_rejects_dimension_names_of_the_wrong_length(tmp_path):
    with pytest.raises(ValueError, match="dimension"):
        create_array(
            open_group(tmp_path / "bundle"),
            "a",
            (16, 2),
            np.float32,
            (4, 2),
            (8, 2),
            {},
            ChunkCodec("zstd", 5),
            dimension_names=("time",),
        )


def _inner_codecs(path, name):
    sharding = _node(path, name)["codecs"][0]
    return [codec["name"] for codec in sharding["configuration"]["codecs"]]


def test_create_array_compresses_with_zstd_by_default(tmp_path):
    path = tmp_path / "bundle"
    create_array(
        open_group(path),
        "a",
        (16,),
        np.float32,
        (4,),
        (8,),
        {},
        ChunkCodec("zstd", 5),
    )
    assert _inner_codecs(path, "a") == ["bytes", "zstd"]


def test_open_group_writes_attrs_when_it_creates_the_group(tmp_path):
    path = tmp_path / "bundle"
    group = open_group(path, {"tsz": {"version": "1.0"}})
    assert dict(group.attrs) == {"tsz": {"version": "1.0"}}
    assert _node(path)["attributes"] == {"tsz": {"version": "1.0"}}


def test_open_group_without_attrs_creates_a_group_with_none(tmp_path):
    path = tmp_path / "bundle"
    assert dict(open_group(path).attrs) == {}
    assert _node(path)["attributes"] == {}


def test_open_group_ignores_attrs_when_the_group_exists(tmp_path):
    path = tmp_path / "bundle"
    open_group(path, {"tsz": {"version": "1.0"}})
    reopened = open_group(path, {"other": 1})
    assert dict(reopened.attrs) == {"tsz": {"version": "1.0"}}
    assert _node(path)["attributes"] == {"tsz": {"version": "1.0"}}


def test_open_group_reopened_without_attrs_keeps_the_existing_ones(tmp_path):
    path = tmp_path / "bundle"
    open_group(path, root_attrs())
    assert dict(open_group(path).attrs) == root_attrs()


def test_root_attrs_survive_consolidation_beside_the_inline_metadata(tmp_path):
    path = tmp_path / "bundle"
    root = open_group(path, root_attrs())
    create_group_with_attrs(root, "0", {"tsz": {"kind": "continuous"}})
    consolidate(root)
    node = _node(path)
    assert node["attributes"] == root_attrs()
    assert node["consolidated_metadata"]["kind"] == "inline"
    assert node["consolidated_metadata"]["must_understand"] is False
    assert list(node["consolidated_metadata"]["metadata"]) == ["0"]


_ROOT_TSZ = {"version": "1.0"}
_RECORDING_TEXT = json.dumps({"subject": {"id": "sub-01"}})
_PREFIX = "sub/bundle"


def _write_reader_tree(path):
    root = open_group(path, {"tsz": _ROOT_TSZ})
    channel = create_group_with_attrs(
        root, "0", {"tsz": {"kind": "continuous"}}
    )
    raw = create_array(
        channel, "raw", (10,), np.float32, (4,), (8,), {}, ChunkCodec("zstd", 5)
    )
    write_region(raw, 0, np.arange(10, dtype=np.float32))
    level = create_group_with_attrs(channel, "1", {})
    minmax = create_array(
        level,
        "minmax",
        (3, 2),
        np.float32,
        (4, 2),
        (8, 2),
        {},
        ChunkCodec("zstd", 5),
    )
    write_region(minmax, 0, np.arange(6, dtype=np.float32).reshape(3, 2))
    event = create_group_with_attrs(root, "4", {"tsz": {"kind": "event"}})
    events = create_array(
        event, "events", (5,), np.int64, (8,), (8,), {}, ChunkCodec("zstd", 5)
    )
    write_region(events, 0, np.arange(5, dtype=np.int64) * 10)
    consolidate(root)
    (path / "recording.json").write_text(_RECORDING_TEXT)
    return path


@pytest.fixture(scope="module")
def reader_tree(tmp_path_factory):
    return _write_reader_tree(tmp_path_factory.mktemp("reader") / "bundle")


def _memory_store(path, prefix="", *, read_only=True):
    lead = f"{prefix}/" if prefix else ""
    files = {
        lead + file.relative_to(path).as_posix(): Buffer.from_bytes(
            file.read_bytes()
        )
        for file in path.rglob("*")
        if file.is_file()
    }
    return MemoryStore(files, read_only=read_only)


class _RecordingStore(WrapperStore):
    """Wrap a read-only store and record every key read or listed."""

    def __init__(self, store):
        super().__init__(store)
        self.reads = []

    async def get(self, key, prototype, byte_range=None):
        self.reads.append(key)
        return await super().get(key, prototype, byte_range)

    def get_sync(self, key, *, prototype=None, byte_range=None):
        self.reads.append(key)
        return super().get_sync(key, prototype=prototype, byte_range=byte_range)

    async def get_partial_values(self, prototype, key_ranges):
        key_ranges = list(key_ranges)
        self.reads.extend(key for key, _ in key_ranges)
        return await super().get_partial_values(prototype, key_ranges)

    async def exists(self, key):
        self.reads.append(key)
        return await super().exists(key)

    async def list(self):
        self.reads.append("list")
        async for key in super().list():
            yield key

    async def list_prefix(self, prefix):
        self.reads.append(f"list {prefix}")
        async for key in super().list_prefix(prefix):
            yield key

    async def list_dir(self, prefix):
        self.reads.append(f"list {prefix}")
        async for key in super().list_dir(prefix):
            yield key


class _AsyncOnlyStore(WrapperStore):
    """Raise TypeError on a synchronous read, as FsspecStore does."""

    def get_sync(self, key, *, prototype=None, byte_range=None):
        raise TypeError("no synchronous get")


class _NoReadOnlyCopyStore(WrapperStore):
    """Raise NotImplementedError on a read-only copy, as ZipStore does."""

    def with_read_only(self, read_only=False):
        raise NotImplementedError("no read-only copy")


@pytest.mark.parametrize(
    "make_location",
    [
        str,
        lambda path: path,
        LocalStore,
        lambda path: path.as_uri(),
        _memory_store,
        lambda path: StorePath(_memory_store(path, _PREFIX), _PREFIX),
    ],
    ids=["str", "Path", "LocalStore", "file URL", "MemoryStore", "StorePath"],
)
def test_open_root_opens_each_location_kind(reader_tree, make_location):
    root = open_root(make_location(reader_tree))
    assert isinstance(root, Group)
    assert root.attrs["tsz"] == _ROOT_TSZ
    assert root.metadata.consolidated_metadata is not None


@pytest.mark.parametrize(
    "make_location",
    [
        LocalStore,
        lambda path: StorePath(LocalStore(path.parent), path.name),
        lambda path: StorePath(
            _memory_store(path, _PREFIX, read_only=False), _PREFIX
        ),
    ],
    ids=["LocalStore", "LocalStore StorePath", "MemoryStore StorePath"],
)
def test_open_root_opens_a_writable_store_read_only(reader_tree, make_location):
    root = open_root(make_location(reader_tree))
    assert root.store.read_only
    with pytest.raises(ValueError, match="read-only"):
        root.attrs.update({"marker": "written"})


@pytest.mark.parametrize(
    "make_location",
    [
        str,
        lambda path: path,
        LocalStore,
        lambda path: path.as_uri(),
        _memory_store,
        lambda path: StorePath(_memory_store(path, _PREFIX), _PREFIX),
    ],
    ids=["str", "Path", "LocalStore", "file URL", "MemoryStore", "StorePath"],
)
def test_open_store_path_names_the_root_of_each_location_kind(
    reader_tree, make_location
):
    store_path = open_store_path(make_location(reader_tree))
    assert isinstance(store_path, StorePath)
    buffer = sync((store_path / "zarr.json").get(default_buffer_prototype()))
    assert json.loads(buffer.to_bytes())["attributes"]["tsz"] == _ROOT_TSZ


def test_open_store_path_opens_a_local_directory_read_only(reader_tree):
    assert open_store_path(reader_tree).store.read_only


def test_open_store_path_reads_a_bundle_without_consolidated_metadata(tmp_path):
    (tmp_path / "zarr.json").write_text(
        json.dumps({"zarr_format": 3, "node_type": "group", "attributes": {}})
    )
    store_path = open_store_path(tmp_path)
    assert sync((store_path / "zarr.json").exists())


def test_open_store_path_raises_file_not_found_for_a_missing_directory(
    tmp_path,
):
    with pytest.raises(FileNotFoundError):
        open_store_path(tmp_path / "absent")


def test_open_root_opens_a_store_path_whose_store_makes_no_read_only_copy(
    reader_tree,
):
    store = _NoReadOnlyCopyStore(
        _memory_store(reader_tree, _PREFIX, read_only=False)
    )
    root = open_root(StorePath(store, _PREFIX))
    assert root.attrs["tsz"] == _ROOT_TSZ
    assert root.store is store


def test_open_root_rejects_storage_options_with_a_local_path(reader_tree):
    with pytest.raises(TypeError, match="storage_options"):
        open_root(str(reader_tree), storage_options={"anon": True})


@pytest.mark.parametrize(
    "make_url",
    [
        lambda path: path.as_uri(),
        lambda path: f"file://localhost{path.as_posix()}",
        lambda path: path.as_uri().replace("file:", "FILE:", 1),
        lambda path: f"file://LOCALHOST{path.as_posix()}",
    ],
    ids=["escaped", "localhost", "uppercase scheme", "uppercase host"],
)
def test_open_root_opens_the_local_path_a_file_url_names(tmp_path, make_url):
    path = _write_reader_tree(tmp_path / "a b" / "bundle")
    assert "%20" in path.as_uri()
    assert open_root(make_url(path)).attrs["tsz"] == _ROOT_TSZ


_URL_DELIMITER_NAMES = ["rec#1.tszarr", "rec?x.tszarr"]


def _write_marked_root(path, marker):
    root = open_group(path, {"tsz": _ROOT_TSZ, "marker": marker})
    consolidate(root)
    return path


@pytest.mark.parametrize("name", _URL_DELIMITER_NAMES)
def test_open_root_opens_a_str_path_that_holds_a_url_delimiter(tmp_path, name):
    path = _write_reader_tree(tmp_path / name)
    root = open_root(str(path))
    assert root.attrs["tsz"] == _ROOT_TSZ
    assert set(descendants(root)[1]) == {"0/raw", "0/1/minmax", "4/events"}


@pytest.mark.parametrize("name", _URL_DELIMITER_NAMES)
def test_open_root_opens_the_whole_str_path_beside_its_shorter_prefix(
    tmp_path, name
):
    _write_marked_root(tmp_path / "rec", "rec")
    path = _write_marked_root(tmp_path / name, name)
    assert open_root(str(path)).attrs["marker"] == name


@pytest.mark.parametrize(
    "url", ["memory://bundles/rec.tszarr", "s3://bucket/rec#1.tszarr"]
)
def test_local_location_returns_a_url_of_another_scheme_unchanged(url):
    assert _local_location(url) == url


@pytest.mark.parametrize("name", [*_URL_DELIMITER_NAMES, "rec#", "rec?"])
def test_open_root_rejects_a_file_url_with_a_query_or_fragment(tmp_path, name):
    _write_marked_root(tmp_path / "rec", "rec")
    with pytest.raises(ValueError, match="query or fragment"):
        open_root("file://" + (tmp_path / name).as_posix())


def test_open_root_rejects_a_file_url_with_a_remote_host():
    with pytest.raises(ValueError, match="localhost or no host, got 'server'"):
        open_root("file://server/share/bundle")


def test_open_root_rejects_a_tree_without_consolidated_metadata(tmp_path):
    path = tmp_path / "bundle"
    create_group_with_attrs(open_group(path, {"tsz": _ROOT_TSZ}), "0", {})
    with pytest.raises(ValueError) as excinfo:
        open_root(str(path))
    assert str(excinfo.value) == (
        f"{path} has no consolidated metadata; a complete bundle carries it "
        "in its root zarr.json"
    )


def test_open_root_raises_file_not_found_for_an_absent_path(tmp_path):
    path = tmp_path / "absent"
    with pytest.raises(FileNotFoundError):
        open_root(path)
    assert not path.exists()


def test_open_root_raises_group_not_found_for_a_store_without_zarr_json():
    with pytest.raises(GroupNotFoundError):
        open_root(MemoryStore({}, read_only=True))


def test_open_root_rejects_a_location_whose_root_is_an_array(tmp_path):
    path = tmp_path / "array"
    zarr.create_array(LocalStore(path), shape=(4,), dtype="float32")
    with pytest.raises(ValueError):
        open_root(path)


def test_open_root_reports_a_corrupt_zarr_json_as_invalid_json(tmp_path):
    path = tmp_path / "bundle"
    path.mkdir()
    (path / "zarr.json").write_text("{not json")
    with pytest.raises(json.JSONDecodeError) as excinfo:
        open_root(path)
    assert "consolidated" not in str(excinfo.value)


def test_open_root_reads_only_the_root_zarr_json(reader_tree):
    store = _RecordingStore(_memory_store(reader_tree))
    open_root(store)
    assert store.reads == ["zarr.json"]


def test_open_root_reads_only_the_root_zarr_json_under_a_prefix(reader_tree):
    store = _RecordingStore(_memory_store(reader_tree, _PREFIX))
    open_root(StorePath(store, _PREFIX))
    assert store.reads == [f"{_PREFIX}/zarr.json"]


def _forbid_open_group(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("zarr.open_group was called")

    monkeypatch.setattr(zarr, "open_group", refuse)
    monkeypatch.setattr(zarr.api.synchronous, "open_group", refuse)
    monkeypatch.setattr(zarr.api.asynchronous, "open_group", refuse)
    monkeypatch.setattr(zarr.core.group.AsyncGroup, "open", refuse)


def test_open_root_does_not_call_open_group(reader_tree, monkeypatch):
    _forbid_open_group(monkeypatch)
    root = open_root(reader_tree)
    assert root.attrs["tsz"] == _ROOT_TSZ
    assert set(descendants(root)[1]) == {"0/raw", "0/1/minmax", "4/events"}


def test_open_root_with_object_returns_the_bytes_beside_the_root(reader_tree):
    (reader_tree / "note.json").write_bytes(b'{"a": 1}')
    root, data = open_root_with_object(reader_tree, None, "note.json")
    assert data == b'{"a": 1}'
    assert root.attrs["tsz"] == _ROOT_TSZ


def test_open_root_with_object_returns_none_for_an_absent_object(reader_tree):
    _, data = open_root_with_object(reader_tree, None, "absent.json")
    assert data is None


def test_open_root_with_object_fetches_no_object_for_no_name(reader_tree):
    store = _RecordingStore(_memory_store(reader_tree))
    _, data = open_root_with_object(store, None, None)
    assert data is None
    assert store.reads == ["zarr.json"]


def test_open_root_with_object_reads_both_objects_in_one_call(
    reader_tree, monkeypatch
):
    rounds = count_store_rounds(monkeypatch)
    open_root_with_object(reader_tree, None, "recording.json")
    assert rounds == [2]


def _is_group_0(name, document):
    return name == "0"


def test_open_detached_root_leaves_the_detached_nodes_out_of_the_root(
    reader_tree,
):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    groups, arrays = descendants(opened.root)
    assert set(groups) == {"4"}
    assert set(arrays) == {"4/events"}
    assert set(opened.detached) == {"0", "0/raw", "0/1", "0/1/minmax"}
    assert opened.detached["0/raw"]["node_type"] == "array"


def test_open_detached_root_detaches_nothing_without_a_predicate(reader_tree):
    opened = open_detached_root(reader_tree, None, None, None)
    assert opened.detached == {}
    assert set(descendants(opened.root)[1]) == {
        "0/raw",
        "0/1/minmax",
        "4/events",
    }
    assert opened.complete() is opened.root


def test_the_complete_root_holds_the_detached_nodes(reader_tree):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    complete = opened.complete()
    assert set(descendants(complete)[1]) == {
        "0/raw",
        "0/1/minmax",
        "4/events",
    }
    assert complete.store is opened.root.store


def test_open_detached_root_fetches_the_object_beside_the_root(reader_tree):
    opened = open_detached_root(
        reader_tree, None, "recording.json", _is_group_0
    )
    assert opened.extra == _RECORDING_TEXT.encode()


def test_open_detached_root_still_requires_consolidated_metadata(tmp_path):
    path = tmp_path / "bundle"
    open_group(path, {"tsz": _ROOT_TSZ})
    with pytest.raises(ValueError, match="no consolidated metadata"):
        open_detached_root(path, None, None, _is_group_0)


def test_split_documents_moves_a_top_level_group_and_what_lies_below_it():
    documents = {
        "0": {"node_type": "group"},
        "0/raw": {"node_type": "array"},
        "10": {"node_type": "group"},
        "1": {"node_type": "group"},
        "1/1": {"node_type": "group"},
    }
    kept, detached = split_documents(
        documents, lambda name, document: name in ("0", "1")
    )
    assert set(kept) == {"10"}
    assert set(detached) == {"0", "0/raw", "1", "1/1"}


def _raw_handle(reader_tree):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    return ArrayHandle(
        opened.root.store_path, "0/raw", opened.detached["0/raw"]
    )


def test_an_array_handle_reports_the_shape_and_dtype_without_zarr(
    reader_tree, monkeypatch
):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)

    def refuse(*args, **kwargs):
        raise AssertionError("zarr parsed an array document")

    monkeypatch.setattr(ArrayV3Metadata, "from_dict", refuse)
    handle = ArrayHandle(
        opened.root.store_path, "0/raw", opened.detached["0/raw"]
    )
    assert handle.shape == (10,)
    assert handle.ndim == 1
    assert handle.dtype == np.float32
    assert handle.path == "0/raw"


def test_an_array_handle_builds_the_zarr_array_once(reader_tree):
    handle = _raw_handle(reader_tree)
    array = handle.zarr
    assert handle.zarr is array
    assert zarr_array(handle) is array
    assert zarr_array(array) is array
    assert array.path == "0/raw"
    assert array.shape == handle.shape
    assert np.dtype(array.dtype) == handle.dtype
    assert list(handle[2:5]) == [2.0, 3.0, 4.0]


def test_an_array_handle_matches_the_array_that_zarr_opens(reader_tree):
    opened = open_detached_root(reader_tree, None, None, None)
    documents = open_detached_root(reader_tree, None, None, _is_group_0)
    for path, document in documents.detached.items():
        if document["node_type"] != "array":
            continue
        handle = ArrayHandle(documents.root.store_path, path, document)
        expected = opened.complete()[path]
        assert handle.shape == expected.shape
        assert handle.dtype == np.dtype(expected.dtype)
        assert handle.zarr.path == expected.path


def test_an_array_handle_raises_the_zarr_error_for_an_unusual_document(
    reader_tree,
):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    document = {**opened.detached["0/raw"], "data_type": {"name": "float32"}}
    with pytest.raises(ValueError, match="Invalid data_type"):
        ArrayHandle(opened.root.store_path, "0/raw", document)


@pytest.mark.parametrize(
    "changes",
    [{"zarr_format": 2}, {"node_type": "group"}, {"zarr_format": None}],
)
def test_an_array_handle_rejects_a_document_that_is_not_a_v3_array(
    reader_tree, changes
):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    document = {**opened.detached["0/raw"], **changes}
    with pytest.raises(ValueError, match="must be a Zarr v3 array document"):
        ArrayHandle(opened.root.store_path, "0/raw", document)


def test_a_channel_array_over_a_handle_reads_the_same_rows(reader_tree):
    opened = open_detached_root(reader_tree, None, None, _is_group_0)
    handle = ArrayHandle(
        opened.root.store_path, "0/1/minmax", opened.detached["0/1/minmax"]
    )
    channel = ChannelArray(handle, 1)
    assert channel.shape == (3,)
    assert channel.path == "0/1/minmax"
    assert channel.array is handle.zarr
    assert [float(value) for value in channel[:]] == [1.0, 3.0, 5.0]


def test_open_root_with_object_raises_group_not_found_without_zarr_json(
    tmp_path,
):
    (tmp_path / "recording.json").write_text("{}")
    with pytest.raises(GroupNotFoundError):
        open_root_with_object(
            MemoryStore({}, read_only=True), None, "recording.json"
        )


def test_open_root_with_object_raises_the_error_of_a_failed_read(
    reader_tree, monkeypatch
):
    def fail(requests):
        return [PermissionError("denied") for _ in requests]

    monkeypatch.setattr(zarr_io, "get_objects", fail)
    with pytest.raises(PermissionError, match="denied"):
        open_root_with_object(reader_tree, None, "recording.json")


@pytest.mark.parametrize("content", [b"[]", b'"text"', b"3"])
def test_open_root_rejects_a_zarr_json_that_is_not_an_object(tmp_path, content):
    path = tmp_path / "bundle"
    path.mkdir()
    (path / "zarr.json").write_bytes(content)
    with pytest.raises(ValueError, match="must hold a JSON object"):
        open_root(path)


def test_descendants_keys_every_node_by_its_path(reader_tree):
    groups, arrays = descendants(open_root(reader_tree))
    assert set(groups) == {"0", "0/1", "4"}
    assert set(arrays) == {"0/raw", "0/1/minmax", "4/events"}
    assert all(isinstance(group, Group) for group in groups.values())
    assert all(isinstance(array, Array) for array in arrays.values())


def test_descendants_keys_paths_relative_to_the_group(reader_tree):
    groups, arrays = descendants(open_root(reader_tree)["0"])
    assert set(groups) == {"1"}
    assert set(arrays) == {"raw", "1/minmax"}


def test_descendants_makes_no_store_reads(reader_tree):
    store = _RecordingStore(_memory_store(reader_tree))
    root = open_root(store)
    store.reads.clear()
    groups, _ = descendants(root)
    descendants(groups["0"])
    assert store.reads == []


def test_read_rows_returns_the_half_open_range(reader_tree):
    raw = open_root(reader_tree)["0/raw"]
    rows = read_rows(raw, 2, 5)
    assert isinstance(rows, np.ndarray)
    assert rows.dtype == np.float32
    assert rows.tolist() == [2.0, 3.0, 4.0]


def test_read_rows_keeps_the_trailing_axis(reader_tree):
    minmax = open_root(reader_tree)["0/1/minmax"]
    assert read_rows(minmax, 1, 3).tolist() == [[2.0, 3.0], [4.0, 5.0]]


def test_read_rows_past_the_end_returns_the_rows_that_exist(reader_tree):
    raw = open_root(reader_tree)["0/raw"]
    assert read_rows(raw, 8, 100).tolist() == [8.0, 9.0]


def test_read_rows_wholly_past_the_end_returns_no_rows(reader_tree):
    minmax = open_root(reader_tree)["0/1/minmax"]
    assert read_rows(minmax, 20, 30).shape == (0, 2)


def test_read_rows_returns_no_rows_for_an_empty_range(reader_tree):
    raw = open_root(reader_tree)["0/raw"]
    assert read_rows(raw, 4, 4).shape == (0,)


def test_read_rows_rejects_a_negative_start(reader_tree):
    raw = open_root(reader_tree)["0/raw"]
    with pytest.raises(ValueError, match=r"0 <= start <= stop, got \[-2, 3\)"):
        read_rows(raw, -2, 3)


def test_read_rows_rejects_a_stop_below_the_start(reader_tree):
    raw = open_root(reader_tree)["0/raw"]
    with pytest.raises(ValueError, match=r"got \[5, 4\)"):
        read_rows(raw, 5, 4)


def test_read_int_returns_a_python_int(reader_tree):
    value = read_int(open_root(reader_tree)["4/events"], 3)
    assert type(value) is int
    assert value == 30


def test_read_int_rejects_a_negative_index(reader_tree):
    events = open_root(reader_tree)["4/events"]
    with pytest.raises(ValueError, match="at least 0, got -1"):
        read_int(events, -1)


def test_read_int_raises_index_error_past_the_last_element(reader_tree):
    with pytest.raises(IndexError):
        read_int(open_root(reader_tree)["4/events"], 5)


def test_read_store_text_returns_the_object_beside_zarr_json(reader_tree):
    root = open_root(reader_tree)
    assert read_store_text(root, "recording.json") == _RECORDING_TEXT


def test_read_store_text_returns_none_for_an_absent_object(reader_tree):
    assert read_store_text(open_root(reader_tree), "absent.json") is None


def test_read_store_text_reads_beside_a_prefixed_root(reader_tree):
    store = _RecordingStore(_memory_store(reader_tree, _PREFIX))
    root = open_root(StorePath(store, _PREFIX))
    assert read_store_text(root, "recording.json") == _RECORDING_TEXT
    assert store.reads[-1] == f"{_PREFIX}/recording.json"


def test_read_store_text_reads_from_a_store_without_synchronous_reads(
    reader_tree,
):
    root = open_root(_AsyncOnlyStore(_memory_store(reader_tree)))
    assert read_store_text(root, "recording.json") == _RECORDING_TEXT


def test_read_store_text_decodes_utf8(tmp_path):
    text = json.dumps({"site": "caf\N{LATIN SMALL LETTER E WITH ACUTE}"})
    path = _write_reader_tree(tmp_path / "bundle")
    (path / "recording.json").write_bytes(text.encode("utf-8"))
    assert read_store_text(open_root(path), "recording.json") == text


def test_read_store_text_rejects_bytes_that_are_not_utf8(tmp_path):
    path = _write_reader_tree(tmp_path / "bundle")
    (path / "recording.json").write_bytes(b"\xff\xfe")
    with pytest.raises(UnicodeDecodeError):
        read_store_text(open_root(path), "recording.json")


def test_store_location_names_a_local_root_by_file_url(reader_tree):
    root = open_root(reader_tree)
    assert store_location(root) == f"file://{reader_tree.as_posix()}"
    assert store_location(root["0"]) == f"file://{reader_tree.as_posix()}/0"


def test_store_location_reopens_a_bundle_whose_name_holds_a_url_delimiter(
    tmp_path,
):
    _write_marked_root(tmp_path / "rec", "rec")
    path = _write_marked_root(tmp_path / "rec#1", "rec#1")
    location = store_location(open_root(path))
    assert open_root(location).attrs["marker"] == "rec#1"


def test_store_location_reopens_a_root_opened_from_a_relative_path(
    tmp_path, monkeypatch
):
    _write_marked_root(tmp_path / "rec", "rec")
    monkeypatch.chdir(tmp_path)
    location = store_location(open_root("rec"))
    monkeypatch.chdir(tmp_path.parent)
    assert open_root(location).attrs["marker"] == "rec"


def test_store_location_ends_with_the_store_path_prefix(reader_tree):
    root = open_root(StorePath(_memory_store(reader_tree, _PREFIX), _PREFIX))
    location = store_location(root)
    assert location.startswith("memory://")
    assert location.endswith(f"/{_PREFIX}")


def test_store_location_names_a_wrapped_local_store_as_the_local_store(
    reader_tree,
):
    store = LoggingStore(LocalStore(reader_tree, read_only=True))
    assert store_location(open_root(store)) == store_location(
        open_root(reader_tree)
    )


def test_close_store_closes_the_store_and_a_second_call_succeeds(
    reader_tree,
):
    root = open_root(reader_tree)
    close_store(root)
    close_store(root)
    assert not root.store._is_open


_REMOTE_EXTRA_MESSAGE = missing_extra_message("fsspec", "remote")


def _block_fsspec(monkeypatch):
    """Make every import of fsspec and of each fsspec submodule fail."""
    monkeypatch.setitem(sys.modules, "fsspec", None)
    # A cached submodule would otherwise import without its parent.
    for name in list(sys.modules):
        if name.startswith("fsspec."):
            monkeypatch.setitem(sys.modules, name, None)


def test_open_root_names_the_remote_extra_when_fsspec_is_missing(monkeypatch):
    _block_fsspec(monkeypatch)
    with pytest.raises(ImportError) as excinfo:
        open_root("s3://bucket/bundle")
    assert str(excinfo.value) == _REMOTE_EXTRA_MESSAGE
    assert excinfo.value.name == "fsspec"
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)


def _raise_module_not_found(name):
    async def make_store_path(*args, **kwargs):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    return make_store_path


@pytest.mark.parametrize("name", ["fsspec", "fsspec.implementations.http"])
def test_open_root_names_the_remote_extra_for_a_missing_fsspec_module(
    monkeypatch, name
):
    monkeypatch.setattr(
        zarr_io, "make_store_path", _raise_module_not_found(name)
    )
    with pytest.raises(ImportError) as excinfo:
        open_root("s3://bucket/bundle")
    assert str(excinfo.value) == _REMOTE_EXTRA_MESSAGE
    assert excinfo.value.name == "fsspec"
    assert excinfo.value.__cause__.name == name


@pytest.mark.parametrize("name", ["s3fs", "fsspec_xrootd", None])
def test_open_root_lets_another_missing_module_propagate(monkeypatch, name):
    monkeypatch.setattr(
        zarr_io, "make_store_path", _raise_module_not_found(name)
    )
    with pytest.raises(ModuleNotFoundError) as excinfo:
        open_root("s3://bucket/bundle")
    assert excinfo.value.name == name


@pytest.mark.parametrize("name", ["run:1.tszarr", "sub-01:ses-02"])
def test_open_root_opens_a_relative_path_with_a_colon_in_a_local_store(
    tmp_path, monkeypatch, name
):
    _block_fsspec(monkeypatch)
    monkeypatch.chdir(tmp_path)
    _write_marked_root(tmp_path / name, name)
    root = open_root(name)
    assert isinstance(root.store, LocalStore)
    assert root.attrs["marker"] == name


_FSSPEC_DIRECTORY = "/zarr-io"
_FSSPEC_URL = "memory://zarr-io/bundle"
_FSSPEC_LOCATION = "memory:///zarr-io/bundle"


@pytest.fixture
def fsspec_memory_tree(reader_tree):
    """Copy the reader tree to _FSSPEC_URL in the fsspec memory filesystem.

    Returns _FSSPEC_URL and removes the copy after the test.
    """
    fsspec = pytest.importorskip("fsspec")
    filesystem = fsspec.filesystem("memory")
    # The trailing slash copies the contents even when the target exists.
    filesystem.put(
        f"{reader_tree}/", f"{_FSSPEC_DIRECTORY}/bundle", recursive=True
    )
    yield _FSSPEC_URL
    filesystem.rm(_FSSPEC_DIRECTORY, recursive=True)


def test_open_root_opens_a_memory_url_through_an_fsspec_store(
    fsspec_memory_tree,
):
    root = open_root(fsspec_memory_tree)
    assert isinstance(root.store, FsspecStore)
    assert root.attrs["tsz"] == _ROOT_TSZ


def test_store_location_names_an_fsspec_group_by_its_filesystem_url(
    fsspec_memory_tree,
):
    root = open_root(fsspec_memory_tree)
    assert store_location(root) == _FSSPEC_LOCATION
    assert store_location(root["0"]) == f"{_FSSPEC_LOCATION}/0"
    assert open_root(store_location(root)).attrs["tsz"] == _ROOT_TSZ


@pytest.mark.parametrize(
    ("store_url", "prefix", "location"),
    [
        ("memory://zarr-io", "bundle", _FSSPEC_LOCATION),
        ("memory://", "zarr-io/bundle", _FSSPEC_URL),
    ],
    ids=["below a store path", "below the filesystem root"],
)
def test_store_location_joins_the_store_path_to_the_fsspec_path(
    fsspec_memory_tree, store_url, prefix, location
):
    store = FsspecStore.from_url(store_url, read_only=True)
    root = open_root(StorePath(store, prefix))
    assert store_location(root) == location
    assert open_root(location).attrs["tsz"] == _ROOT_TSZ


def test_store_location_names_a_wrapped_fsspec_store_by_its_url(
    fsspec_memory_tree,
):
    store = LoggingStore(FsspecStore.from_url(_FSSPEC_URL, read_only=True))
    assert store_location(open_root(store)) == _FSSPEC_LOCATION


def test_store_location_names_a_directory_filesystem_group_by_its_outer_url(
    fsspec_memory_tree,
):
    fsspec = pytest.importorskip("fsspec")
    dirfs = pytest.importorskip("fsspec.implementations.dirfs")
    wrapper = pytest.importorskip("fsspec.implementations.asyn_wrapper")
    directory = dirfs.DirFileSystem(
        path=_FSSPEC_DIRECTORY, fs=fsspec.filesystem("memory")
    )
    store = FsspecStore(
        wrapper.AsyncFileSystemWrapper(directory, asynchronous=True),
        path="bundle",
        read_only=True,
    )
    assert store_location(open_root(store)) == "dir://bundle"


@pytest.mark.parametrize("name", _URL_DELIMITER_NAMES)
@pytest.mark.parametrize(
    "make_location",
    [
        lambda path: FsspecStore.from_url(f"file://{path}", read_only=True),
        lambda path: FsspecStore.from_url(f"local://{path}", read_only=True),
        lambda path: StorePath(
            FsspecStore.from_url(path.parent.as_uri(), read_only=True),
            path.name,
        ),
    ],
    ids=["file URL", "local URL", "StorePath"],
)
def test_store_location_reopens_an_fsspec_local_store_holding_a_url_delimiter(
    tmp_path, make_location, name
):
    pytest.importorskip("fsspec")
    _write_marked_root(tmp_path / "rec", "rec")
    path = _write_marked_root(tmp_path / name, name)
    root = open_root(make_location(path))
    assert isinstance(root.store, FsspecStore)
    location = store_location(root)
    assert location == path.as_uri()
    assert open_root(location).attrs["marker"] == name


def test_read_store_text_reads_through_an_fsspec_store(fsspec_memory_tree):
    root = open_root(fsspec_memory_tree)
    assert read_store_text(root, "recording.json") == _RECORDING_TEXT
    assert read_store_text(root, "absent.json") is None


def test_close_store_closes_an_fsspec_store_and_a_second_call_succeeds(
    fsspec_memory_tree,
):
    root = open_root(fsspec_memory_tree)
    close_store(root)
    close_store(root)
    assert not root.store._is_open


def test_open_root_names_an_fsspec_store_without_consolidated_metadata_by_url():
    fsspec = pytest.importorskip("fsspec")
    filesystem = fsspec.filesystem("memory")
    node = {"zarr_format": 3, "node_type": "group", "attributes": {}}
    filesystem.pipe("/zarr-io-bare/bundle/zarr.json", json.dumps(node).encode())
    try:
        store = FsspecStore.from_url(
            "memory://zarr-io-bare/bundle", read_only=True
        )
        with pytest.raises(ValueError) as excinfo:
            open_root(store)
        assert str(excinfo.value) == (
            "memory:///zarr-io-bare/bundle has no consolidated metadata; a "
            "complete bundle carries it in its root zarr.json"
        )
    finally:
        filesystem.rm("/zarr-io-bare", recursive=True)


def sharded_array(tmp_path, shape=(1000,), dtype=np.float32, name="raw", **kw):
    chunks = kw.pop("chunks", (64, *shape[1:]))
    shards = kw.pop("shards", (256, *shape[1:]))
    group = open_group(tmp_path / "bundle")
    codec = kw.pop("codec", None) or ChunkCodec("zstd", kw.pop("level", 3))
    return create_array(group, name, shape, dtype, chunks, shards, {}, codec)


def rewrite_metadata(array, edit):
    """Return the array reopened after edit changes its zarr.json text."""
    root = array.store_path.store.root
    path = root / array.store_path.path / "zarr.json"
    path.write_text(edit(path.read_text()))
    return zarr.open_array(LocalStore(root), path=array.store_path.path)


def test_shard_layout_reads_the_geometry_of_a_rank_1_array(tmp_path):
    layout = shard_layout(sharded_array(tmp_path, level=7))
    assert layout.dtype == np.float32
    assert layout.chunk_rows == 64
    assert layout.chunks_per_shard == 4
    assert layout.trailing_shape == ()
    assert layout.length == 1000
    assert layout.codec == ChunkCodec("zstd", 7)
    assert np.isnan(layout.fill_value)


def test_shard_layout_reads_the_trailing_shape_of_a_rank_2_array(tmp_path):
    layout = shard_layout(sharded_array(tmp_path, shape=(500, 2)))
    assert layout.trailing_shape == (2,)
    assert layout.length == 500
    assert layout.chunk_rows == 64


def test_shard_layout_takes_zero_as_the_fill_of_an_integer_array(tmp_path):
    layout = shard_layout(sharded_array(tmp_path, dtype=np.uint32))
    assert layout.dtype == np.uint32
    assert layout.fill_value == 0


def test_shard_layout_accepts_a_one_byte_dtype(tmp_path):
    layout = shard_layout(sharded_array(tmp_path, dtype=np.uint8))
    assert layout.dtype == np.uint8


def test_shard_layout_sink_writes_a_shard_file_under_a_local_store(tmp_path):
    array = sharded_array(tmp_path, name="raw")
    layout = shard_layout(array)
    sink = layout.open_sink(2)
    assert isinstance(sink, FileShardSink)
    sink.append(b"x")
    sink.close()
    assert (tmp_path / "bundle" / "raw" / "c" / "2").read_bytes() == b"x"


def test_shard_layout_sink_names_the_chunk_key_of_a_nested_rank_2_array(
    tmp_path,
):
    group = open_group(tmp_path / "bundle")
    child = create_group_with_attrs(group, "0", {})
    array = create_array(
        child,
        "minmax",
        (500, 2),
        np.float32,
        (64, 2),
        (256, 2),
        {},
        ChunkCodec("zstd", 3),
    )
    sink = shard_layout(array).open_sink(1)
    sink.append(b"y")
    sink.close()
    path = tmp_path / "bundle" / "0" / "minmax" / "c" / "1" / "0"
    assert path.read_bytes() == b"y"


def test_shard_layout_sink_sets_the_key_in_a_store_that_is_not_local():
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="a/raw",
        shape=(600,),
        chunks=(64,),
        shards=(256,),
        dtype=np.float32,
        compressors=ZstdCodec(level=3),
        zarr_format=3,
    )
    sink = shard_layout(array).open_sink(1)
    assert isinstance(sink, BufferShardSink)
    sink.append(b"zz")
    sink.close()
    stored = sync(store.get("a/raw/c/1", default_buffer_prototype()))
    assert stored.to_bytes() == b"zz"


def test_shard_layout_sink_goes_through_a_wrapped_local_store(tmp_path):
    sharded_array(tmp_path)
    wrapped = LoggingStore(LocalStore(tmp_path / "bundle"))
    array = zarr.open_array(wrapped, path="raw")
    assert isinstance(shard_layout(array).open_sink(0), BufferShardSink)


@pytest.mark.parametrize(
    ("dtype", "shape"),
    [
        (np.float32, (700,)),
        (np.uint32, (700,)),
        (np.float32, (700, 2)),
    ],
)
def test_shard_layout_writes_shards_that_zarr_reads(tmp_path, dtype, shape):
    array = sharded_array(tmp_path, shape=shape, dtype=dtype)
    values = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    writer = ArrayWriter(shard_layout(array))
    writer.push(values)
    writer.finish()
    reopened = open_group(tmp_path / "bundle")["raw"]
    assert np.array_equal(reopened[:], values)


def test_shard_layout_writes_shards_that_zarr_reads_from_a_memory_store():
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="raw",
        shape=(700, 2),
        chunks=(64, 2),
        shards=(256, 2),
        dtype=np.float32,
        compressors=ZstdCodec(level=3),
        zarr_format=3,
    )
    values = np.arange(1400, dtype=np.float32).reshape(700, 2)
    writer = ArrayWriter(shard_layout(array))
    writer.push(values)
    writer.finish()
    assert np.array_equal(zarr.open_array(store, path="raw")[:], values)


def column_array(tmp_path, shape=(700, 3), dtype=np.float32, name="raw"):
    group = open_group(tmp_path / "bundle")
    chunks = (64, 1, *shape[2:])
    shards = (256, 1, *shape[2:])
    codec = ChunkCodec("zstd", 3)
    return create_array(group, name, shape, dtype, chunks, shards, {}, codec)


def test_shard_layout_reads_the_geometry_of_one_column(tmp_path):
    layout = shard_layout(column_array(tmp_path), column=1)
    assert layout.dtype == np.float32
    assert layout.chunk_rows == 64
    assert layout.chunks_per_shard == 4
    assert layout.trailing_shape == ()
    assert layout.length == 700


def test_shard_layout_of_a_column_keeps_the_axes_after_the_channel_axis(
    tmp_path,
):
    array = column_array(tmp_path, shape=(500, 3, 2), name="minmax")
    layout = shard_layout(array, column=0)
    assert layout.trailing_shape == (2,)


@pytest.mark.parametrize(
    ("shape", "key"),
    [((700, 3), "1/2"), ((700, 3, 2), "1/2/0")],
)
def test_shard_layout_sink_keys_the_shard_of_a_column(tmp_path, shape, key):
    array = column_array(tmp_path, shape=shape)
    sink = shard_layout(array, column=2).open_sink(1)
    sink.append(b"z")
    sink.close()
    assert (tmp_path / "bundle" / "raw" / "c" / key).read_bytes() == b"z"


def test_shard_layout_sink_keys_the_shard_of_a_column_in_a_memory_store():
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="raw",
        shape=(600, 3),
        chunks=(64, 1),
        shards=(256, 1),
        dtype=np.float32,
        compressors=zarr.codecs.ZstdCodec(level=3, checksum=False),
    )
    sink = shard_layout(array, column=1).open_sink(2)
    sink.append(b"m")
    sink.close()
    assert (
        sync(store.get("raw/c/2/1", default_buffer_prototype())).to_bytes()
        == b"m"
    )


@pytest.mark.parametrize("column", [-1, 3, 10])
def test_shard_layout_rejects_a_column_outside_the_channel_axis(
    tmp_path, column
):
    array = column_array(tmp_path)
    with pytest.raises(ValueError, match=f"column {column} is not an index"):
        shard_layout(array, column=column)


def test_shard_layout_rejects_a_column_of_a_rank_1_array(tmp_path):
    with pytest.raises(ValueError, match="column 0 is not an index"):
        shard_layout(sharded_array(tmp_path), column=0)


def test_shard_layout_rejects_a_column_when_chunks_span_channels(tmp_path):
    array = sharded_array(
        tmp_path, shape=(700, 4), chunks=(64, 2), shards=(256, 4)
    )
    with pytest.raises(ValueError, match="one channel of whole rows"):
        shard_layout(array, column=0)


def test_shard_layout_rejects_a_column_when_shards_span_channels(tmp_path):
    array = sharded_array(
        tmp_path, shape=(700, 4), chunks=(64, 1), shards=(256, 2)
    )
    with pytest.raises(ValueError, match="one channel of whole rows"):
        shard_layout(array, column=0)


def test_shard_layout_rejects_a_column_when_the_pair_axis_is_split(tmp_path):
    array = sharded_array(
        tmp_path, shape=(700, 3, 2), chunks=(64, 1, 1), shards=(256, 1, 2)
    )
    with pytest.raises(ValueError, match="one channel of whole rows"):
        shard_layout(array, column=0)


def test_shard_layout_without_a_column_rejects_chunks_of_one_channel(
    tmp_path,
):
    with pytest.raises(ValueError, match="whole rows in every chunk"):
        shard_layout(column_array(tmp_path))


def test_shard_layout_rejects_an_array_that_is_not_sharded():
    array = zarr.create_array(
        MemoryStore(), shape=(100,), chunks=(10,), dtype=np.float32
    )
    with pytest.raises(ValueError, match="expected one sharding_indexed"):
        shard_layout(array)


def test_shard_layout_rejects_a_v2_array():
    array = zarr.create_array(
        MemoryStore(),
        shape=(100,),
        chunks=(10,),
        dtype=np.float32,
        zarr_format=2,
    )
    with pytest.raises(ValueError, match="must be a Zarr v3 array"):
        shard_layout(array)


def test_shard_layout_rejects_a_shard_without_compression(tmp_path):
    group = open_group(tmp_path / "bundle")
    array = group.create_array(
        name="text",
        shape=(100,),
        dtype=np.uint8,
        chunks=(10,),
        shards=(20,),
        compressors=None,
    )
    with pytest.raises(ValueError, match="inner codecs must be bytes"):
        shard_layout(array)


def test_shard_layout_rejects_a_zstd_frame_checksum(tmp_path):
    array = sharded_array(tmp_path)
    reopened = rewrite_metadata(
        array,
        lambda text: text.replace('"checksum": false', '"checksum": true'),
    )
    with pytest.raises(ValueError, match="without a checksum"):
        shard_layout(reopened)


def test_shard_layout_rejects_a_big_endian_chunk(tmp_path):
    array = sharded_array(tmp_path)

    def edit(text):
        head, tail = text.split('"codecs": [', 1)
        return (
            head
            + '"codecs": ['
            + tail.replace('"endian": "little"', '"endian": "big"', 1)
        )

    with pytest.raises(ValueError, match="inner codecs must be bytes"):
        shard_layout(rewrite_metadata(array, edit))


def test_shard_layout_rejects_the_index_at_the_start(tmp_path):
    array = sharded_array(tmp_path)
    reopened = rewrite_metadata(
        array,
        lambda text: text.replace(
            '"index_location": "end"', '"index_location": "start"'
        ),
    )
    with pytest.raises(ValueError, match="index location must be end"):
        shard_layout(reopened)


def test_shard_layout_rejects_an_index_without_a_checksum(tmp_path):
    array = sharded_array(tmp_path)
    reopened = rewrite_metadata(
        array,
        lambda text: text.replace(
            '{\n            "name": "crc32c"\n          }', '{"name": "bytes"}'
        ),
    )
    with pytest.raises(ValueError, match="index codecs must be bytes"):
        shard_layout(reopened)


def test_shard_layout_rejects_a_chunked_trailing_axis(tmp_path):
    group = open_group(tmp_path / "bundle")
    array = create_array(
        group,
        "wide",
        (500, 4),
        np.float32,
        (64, 2),
        (256, 4),
        {},
        ChunkCodec("zstd", 3),
    )
    with pytest.raises(ValueError, match="whole rows"):
        shard_layout(array)


def test_shard_layout_rejects_a_read_only_store(tmp_path):
    sharded_array(tmp_path)
    array = zarr.open_array(
        LocalStore(tmp_path / "bundle", read_only=True), path="raw"
    )
    with pytest.raises(ValueError, match="read-only"):
        shard_layout(array)


def time_array(tmp_path, shape=(700, 10), chunks=(64, 4), shards=(256, 12)):
    group = open_group(tmp_path / "bundle")
    codec = ChunkCodec("zstd", 3)
    return create_array(
        group, "raw", shape, np.float32, chunks, shards, {}, codec
    )


def test_time_shard_layout_reads_the_geometry_of_a_time_array(tmp_path):
    layout = time_shard_layout(time_array(tmp_path))
    assert layout.dtype == np.float32
    assert layout.chunk_rows == 64
    assert layout.chunk_columns == 4
    assert layout.columns == 10
    assert layout.slots_per_shard == 4
    assert layout.trailing_shape == ()
    assert layout.length == 700
    assert layout.codec == ChunkCodec("zstd", 3)
    assert np.isnan(layout.fill_value)


def test_time_shard_layout_keeps_the_axes_after_the_channel_axis(tmp_path):
    array = time_array(
        tmp_path, shape=(500, 10, 2), chunks=(64, 4, 2), shards=(256, 12, 2)
    )
    assert time_shard_layout(array).trailing_shape == (2,)


def test_time_shard_layout_sink_keys_the_shard_by_its_row_index(tmp_path):
    sink = time_shard_layout(time_array(tmp_path)).open_sink(2)
    sink.append(b"x")
    sink.close()
    assert (tmp_path / "bundle" / "raw" / "c" / "2" / "0").read_bytes() == b"x"


def test_time_shard_layout_rejects_a_shard_narrower_than_the_padded_columns(
    tmp_path,
):
    array = time_array(tmp_path, shards=(256, 8))
    with pytest.raises(ValueError, match="shard width of 12"):
        time_shard_layout(array)


def test_time_shard_layout_rejects_a_split_trailing_axis(tmp_path):
    array = time_array(
        tmp_path, shape=(500, 10, 4), chunks=(64, 4, 2), shards=(256, 12, 4)
    )
    with pytest.raises(ValueError, match="whole rows after axis 1"):
        time_shard_layout(array)


def test_time_shard_layout_rejects_a_rank_1_array(tmp_path):
    with pytest.raises(ValueError):
        time_shard_layout(sharded_array(tmp_path))


_ARRAY_CASES = [
    pytest.param(
        (100_000,), np.float32, (8192,), (65_536,), {}, ("time",), id="raw"
    ),
    pytest.param(
        (5000, 2),
        np.float32,
        (1024, 2),
        (4096, 2),
        {},
        ("time", None),
        id="minmax",
    ),
    pytest.param((300,), np.uint32, (64,), (128,), {}, ("time",), id="count"),
    pytest.param(
        (9,), np.float32, (3,), (9,), {"k": [1, "a"]}, None, id="attrs"
    ),
    pytest.param(
        (0,), np.float32, (8192,), (65_536,), {}, ("time",), id="empty"
    ),
]


@pytest.mark.parametrize(
    ("shape", "dtype", "chunk", "shard", "attrs", "names"), _ARRAY_CASES
)
def test_array_metadata_writes_the_zarr_json_that_create_array_writes(
    tmp_path, shape, dtype, chunk, shard, attrs, names
):
    expected = create_array(
        open_group(tmp_path / "expected"),
        "member",
        shape,
        dtype,
        chunk,
        shard,
        attrs,
        ChunkCodec("zstd", 4),
        dimension_names=names,
    )
    root = open_group(tmp_path / "actual")
    metadata = array_metadata(
        shape,
        dtype,
        chunk,
        shard,
        ChunkCodec("zstd", 4),
        attrs,
        dimension_names=names,
    )
    create_nodes(root, {"member": metadata})
    assert (tmp_path / "actual" / "member" / "zarr.json").read_bytes() == (
        tmp_path / "expected" / "member" / "zarr.json"
    ).read_bytes()
    assert expected.metadata == metadata


def test_group_metadata_writes_the_zarr_json_that_create_group_with_attrs_writes(
    tmp_path,
):
    attrs = {"tsz": {"period_us": 125, "unit": "uV"}}
    create_group_with_attrs(open_group(tmp_path / "expected"), "1", attrs)
    create_nodes(open_group(tmp_path / "actual"), {"1": group_metadata(attrs)})
    assert (tmp_path / "actual" / "1" / "zarr.json").read_bytes() == (
        tmp_path / "expected" / "1" / "zarr.json"
    ).read_bytes()


def test_group_metadata_without_attributes_writes_the_same_zarr_json(tmp_path):
    create_group_with_attrs(open_group(tmp_path / "expected"), "1", {})
    create_nodes(open_group(tmp_path / "actual"), {"1": group_metadata({})})
    assert (tmp_path / "actual" / "1" / "zarr.json").read_bytes() == (
        tmp_path / "expected" / "1" / "zarr.json"
    ).read_bytes()


def test_array_metadata_rejects_dimension_names_of_the_wrong_length():
    with pytest.raises(ValueError, match="dimension_names"):
        array_metadata(
            (8, 2),
            np.float32,
            (4, 2),
            (8, 2),
            ChunkCodec("zstd", 3),
            {},
            dimension_names=("time",),
        )


def test_create_nodes_returns_a_handle_for_each_path(tmp_path):
    root = open_group(tmp_path / "bundle")
    handles = create_nodes(
        root,
        {
            "0": group_metadata({"a": 1}),
            "0/raw": array_metadata(
                (8,), np.float32, (4,), (8,), ChunkCodec("zstd", 3), {}
            ),
            "0/1": group_metadata({}),
            "0/1/count": array_metadata(
                (2,), np.uint32, (2,), (2,), ChunkCodec("zstd", 3), {}
            ),
        },
    )
    assert sorted(handles) == ["0", "0/1", "0/1/count", "0/raw"]
    assert isinstance(handles["0"], Group)
    assert isinstance(handles["0/raw"], Array)
    assert handles["0/1/count"].path == "0/1/count"
    assert dict(handles["0"].attrs) == {"a": 1}
    assert sorted(open_group(tmp_path / "bundle")["0"].keys()) == ["1", "raw"]


def test_create_nodes_creates_the_nodes_below_a_nested_group(tmp_path):
    root = open_group(tmp_path / "bundle")
    parent = create_group_with_attrs(root, "parent", {"keep": True})
    handles = create_nodes(
        parent,
        {
            "7/raw": array_metadata(
                (8,), np.float32, (4,), (8,), ChunkCodec("zstd", 3), {}
            )
        },
    )
    assert handles["7/raw"].path == "parent/7/raw"
    assert (tmp_path / "bundle" / "parent" / "7" / "zarr.json").is_file()
    assert dict(open_group(tmp_path / "bundle")["parent"].attrs) == {
        "keep": True
    }


def test_create_nodes_leaves_an_existing_parent_group_as_it_is(tmp_path):
    root = open_group(tmp_path / "bundle", {"root": 1})
    create_nodes(
        root, {"0": group_metadata({"a": 1}), "0/b": group_metadata({})}
    )
    assert dict(open_group(tmp_path / "bundle").attrs) == {"root": 1}


def test_create_nodes_rejects_a_group_that_exists(tmp_path):
    root = open_group(tmp_path / "bundle")
    create_group_with_attrs(root, "0", {})
    with pytest.raises(ContainsGroupError):
        create_nodes(root, {"0": group_metadata({})})


def test_create_nodes_handle_writes_every_all_fill_shard(tmp_path):
    root = open_group(tmp_path / "bundle")
    handles = create_nodes(
        root,
        {
            "lvl": array_metadata(
                (12,), np.float32, (4,), (8,), ChunkCodec("zstd", 5), {}
            )
        },
    )
    array = handles["lvl"]
    write_region(array, 0, np.zeros(8, dtype=np.float32))
    write_region(array, 8, np.zeros(4, dtype=np.float32))
    assert _shard_files(tmp_path / "bundle", "lvl") == ["lvl/c/0", "lvl/c/1"]


def test_create_nodes_works_in_a_memory_store():
    root = zarr.open_group(MemoryStore(), mode="a", zarr_format=3)
    handles = create_nodes(
        root,
        {
            "0/raw": array_metadata(
                (8,), np.float32, (4,), (8,), ChunkCodec("zstd", 3), {}
            )
        },
    )
    assert handles["0/raw"].shape == (8,)
    assert root["0"]["raw"].shape == (8,)


CHUNK_ROWS = 64
SHARD_ROWS = 256
SLOT_COUNT = SHARD_ROWS // CHUNK_ROWS
INDEX_BYTES = 16 * SLOT_COUNT + 4
MISSING = 2**64 - 1
ROOT = Path(__file__).resolve().parent.parent
BUILD_FIXTURES = ROOT / "scripts" / "build_fixtures.py"
CONFORMANCE = ROOT / "conformance"
CONFORMANCE_FIXTURES = json.loads(
    (CONFORMANCE / "manifest.json").read_text("utf-8")
)["fixtures"]
READABLE_CONFORMANCE = [
    name for name, entry in CONFORMANCE_FIXTURES.items() if "channels" in entry
]
WINDOWS_PER_ARRAY = 500
MAXIMUM_WINDOW_ROWS = 2000


def zarr_rows(array, start, stop):
    """Read rows through zarr, the way read_rows does for a foreign array."""
    return np.asarray(array[start:stop])


def assert_same(actual, expected, where=""):
    """Check the dtype, the shape, and every byte, so NaN payloads count."""
    assert actual.dtype == expected.dtype, where
    assert actual.shape == expected.shape, where
    assert actual.tobytes() == expected.tobytes(), where


def random_values(length, dtype, trailing=(), seed=0):
    """Return rows of random bit patterns, which include NaN payloads."""
    rng = np.random.default_rng(seed)
    dtype = np.dtype(dtype)
    size = length * int(np.prod(trailing, dtype=int)) * dtype.itemsize
    raw = rng.integers(0, 256, size, dtype=np.uint8)
    return raw.view(dtype).reshape(length, *trailing)


def filled_array(tmp_path, length, dtype=np.float32, trailing=(), seed=0, **kw):
    """Write random rows into a sharded array in a local store and return it."""
    values = random_values(length, dtype, trailing, seed)
    shape = (length, *trailing)
    array = sharded_array(
        tmp_path,
        shape,
        dtype,
        chunks=(CHUNK_ROWS, *trailing),
        shards=(SHARD_ROWS, *trailing),
        **kw,
    )
    array[:] = values
    return array


def edge_windows(length):
    """Return windows at the edges of chunks, shards, and the array."""
    return [
        (0, 0),
        (5, 5),
        (5, 6),
        (0, 1),
        (max(0, length - 1), length),
        (0, CHUNK_ROWS),
        (CHUNK_ROWS, CHUNK_ROWS + 10),
        (10, 2 * CHUNK_ROWS),
        (SHARD_ROWS - 6, SHARD_ROWS + 4),
        (SHARD_ROWS - 3, 2 * SHARD_ROWS + 3),
        (0, length),
        (max(0, length - 3), length + 50),
        (length + 5, length + 9),
    ]


def random_windows(length, seed):
    """Return WINDOWS_PER_ARRAY seeded windows that may pass either end."""
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, length + 3, WINDOWS_PER_ARRAY)
    widths = rng.integers(
        0, min(length, MAXIMUM_WINDOW_ROWS) + 3, WINDOWS_PER_ARRAY
    )
    return [(int(a), int(a + b)) for a, b in zip(starts, widths, strict=True)]


def shard_file(array, shard):
    """Return the path of a shard file in a local store.

    shard is a shard index, or a tuple of one index for each axis.
    """
    key = shard if isinstance(shard, tuple) else (shard,)
    root = Path(array.store_path.store.root) / array.path / "c"
    return root.joinpath(*map(str, key))


def rewrite_index(array, shard, edit):
    """Edit the index of a shard file and store it again with a valid checksum.

    edit receives the (slots, 2) uint64 table and changes it in place.
    """
    path = shard_file(array, shard)
    data = bytearray(path.read_bytes())
    table = (
        np.frombuffer(bytes(data[-INDEX_BYTES:-4]), dtype="<u8")
        .reshape(-1, 2)
        .copy()
    )
    edit(table)
    body = table.astype("<u8").tobytes()
    data[-INDEX_BYTES:] = body + struct.pack("<I", google_crc32c.value(body))
    path.write_bytes(bytes(data))


def fail_on_decode(monkeypatch):
    """Make any call of the shard decoder fail the test."""

    def fail(*args, **kwargs):
        raise AssertionError("the direct path ran")

    monkeypatch.setattr("timeseries_zarr.zarr_io.decode_chunk", fail)


class _VanishingStore(WrapperStore):
    """Answer every ranged read of a chunk as if the object had gone."""

    async def get(self, key, prototype, byte_range=None):
        if isinstance(byte_range, RangeByteRequest):
            return None
        return await super().get(key, prototype, byte_range)


def test_read_layout_describes_a_rank_1_array(tmp_path):
    layout = read_layout(sharded_array(tmp_path, level=7))
    assert layout.path == "raw"
    assert layout.dtype == np.dtype(np.float32)
    assert layout.chunk_rows == CHUNK_ROWS
    assert layout.chunks_per_shard == SLOT_COUNT
    assert layout.trailing_shape == ()
    assert layout.length == 1000
    assert np.isnan(layout.fill_value)


def test_read_layout_describes_a_rank_2_array(tmp_path):
    layout = read_layout(sharded_array(tmp_path, (500, 2), np.uint32))
    assert layout.trailing_shape == (2,)
    assert layout.length == 500
    assert layout.fill_value == 0


def test_read_layout_names_the_shard_object_of_each_shard(tmp_path):
    flat = read_layout(sharded_array(tmp_path))
    assert flat.shard_path((3,)).path == "raw/c/3"
    wide = read_layout(sharded_array(tmp_path, (500, 2), name="wide"))
    assert wide.shard_path((1,)).path == "wide/c/1/0"


def test_read_layout_is_computed_once_for_an_array(tmp_path, monkeypatch):
    array = sharded_array(tmp_path)
    first = read_layout(array)
    monkeypatch.setattr(zarr_io, "_check_chain", lambda *a, **k: 1 / 0)
    assert read_layout(array) is first


def test_read_layout_remembers_that_an_array_has_none(tmp_path, monkeypatch):
    array = _foreign_v2(tmp_path)
    assert read_layout(array) is None
    monkeypatch.setattr(zarr_io, "_check_chain", lambda *a, **k: 1 / 0)
    assert read_layout(array) is None


def test_read_layout_checks_the_chain_once_for_a_channel_axis(
    tmp_path, monkeypatch
):
    array = sharded_array(
        tmp_path, (500, 4), np.float32, chunks=(64, 2), shards=(256, 4)
    )
    check_chain = zarr_io._check_chain
    calls = []

    def counting(checked, **kwargs):
        calls.append(kwargs)
        return check_chain(checked, **kwargs)

    monkeypatch.setattr(zarr_io, "_check_chain", counting)
    assert read_layout(array).channel_axis
    assert len(calls) == 1


def test_read_layout_accepts_a_read_only_store(tmp_path):
    sharded_array(tmp_path)
    array = zarr.open_array(
        LocalStore(tmp_path / "bundle", read_only=True), path="raw"
    )
    assert read_layout(array) is not None


def test_read_layout_accepts_a_one_byte_dtype(tmp_path):
    layout = read_layout(sharded_array(tmp_path, (500, 3), np.uint8))
    assert layout.dtype == np.dtype(np.uint8)


def test_read_layout_returns_none_for_a_big_endian_dtype(tmp_path, monkeypatch):
    array = sharded_array(tmp_path)
    check_chain = zarr_io._check_chain

    def big_endian(checked, **kwargs):
        chain = check_chain(checked, **kwargs)
        return chain._replace(dtype=np.dtype(">f4"))

    monkeypatch.setattr(zarr_io, "_check_chain", big_endian)
    assert read_layout(array) is None


def _foreign_v2(tmp_path):
    return zarr.create_array(
        LocalStore(tmp_path / "v2"),
        name="raw",
        shape=(1000,),
        chunks=(64,),
        dtype=np.float32,
        zarr_format=2,
    )


def _foreign_unsharded(tmp_path):
    return open_group(tmp_path / "unsharded").create_array(
        name="raw", shape=(1000,), chunks=(64,), dtype=np.float32
    )


def _foreign_gzip(tmp_path):
    return open_group(tmp_path / "gzip").create_array(
        name="raw",
        shape=(1000,),
        chunks=(64,),
        shards=(256,),
        dtype=np.float32,
        compressors=GzipCodec(),
    )


def _foreign_blosc(tmp_path, **options):
    return open_group(tmp_path / "blosc").create_array(
        name="raw",
        shape=(1000,),
        chunks=(64,),
        shards=(256,),
        dtype=np.float32,
        compressors=BloscCodec(**options),
    )


def _foreign_blosc_typesize(tmp_path):
    return _foreign_blosc(tmp_path, typesize=1, cname="zstd")


def _foreign_blosc_zlib(tmp_path):
    return _foreign_blosc(tmp_path, cname="zlib")


def _foreign_index_at_start(tmp_path):
    return rewrite_metadata(
        sharded_array(tmp_path),
        lambda text: text.replace(
            '"index_location": "end"', '"index_location": "start"'
        ),
    )


def _foreign_index_without_checksum(tmp_path):
    return open_group(tmp_path / "bundle").create_array(
        name="raw",
        shape=(1000,),
        chunks=(SHARD_ROWS,),
        dtype=np.float32,
        serializer=ShardingCodec(
            chunk_shape=(CHUNK_ROWS,),
            codecs=[BytesCodec(endian="little"), ZstdCodec(level=3)],
            index_codecs=[BytesCodec(endian="little")],
        ),
        compressors=None,
    )


def _foreign_big_endian(tmp_path):
    def edit(text):
        head, tail = text.split('"codecs": [', 1)
        return (
            head
            + '"codecs": ['
            + tail.replace('"endian": "little"', '"endian": "big"', 1)
        )

    return rewrite_metadata(sharded_array(tmp_path), edit)


def _foreign_chunked_trailing_axis(tmp_path):
    return create_array(
        open_group(tmp_path / "bundle"),
        "raw",
        (1000, 4, 3),
        np.float32,
        (64, 2, 1),
        (256, 4, 1),
        {},
        ChunkCodec("zstd", 3),
    )


FOREIGN_ARRAYS = [
    pytest.param(_foreign_v2, id="v2"),
    pytest.param(_foreign_unsharded, id="no-sharding"),
    pytest.param(_foreign_gzip, id="gzip"),
    pytest.param(_foreign_blosc_typesize, id="blosc-typesize"),
    pytest.param(_foreign_blosc_zlib, id="blosc-zlib"),
    pytest.param(_foreign_index_at_start, id="index-at-start"),
    pytest.param(_foreign_index_without_checksum, id="index-without-checksum"),
    pytest.param(_foreign_big_endian, id="big-endian"),
    pytest.param(_foreign_chunked_trailing_axis, id="chunked-trailing-axis"),
]


@pytest.mark.parametrize("build", FOREIGN_ARRAYS)
def test_read_layout_returns_none_for_a_foreign_array(build, tmp_path):
    assert read_layout(build(tmp_path)) is None


@pytest.mark.parametrize("build", FOREIGN_ARRAYS)
def test_read_rows_reads_a_foreign_array_through_zarr(
    build, tmp_path, monkeypatch
):
    array = build(tmp_path)
    values = random_values(1000, np.float32, array.shape[1:], seed=5)
    array[:] = values
    fail_on_decode(monkeypatch)
    for start, stop in [(0, 1000), (100, 300), (990, 2000), (7, 7)]:
        assert_same(read_rows(array, start, stop), values[start:stop])


@pytest.mark.parametrize(
    ("dtype", "trailing"),
    [
        (np.float32, ()),
        (np.float32, (2,)),
        (np.uint32, ()),
        (np.int64, ()),
        (np.uint16, (3,)),
        (np.uint8, (5,)),
    ],
)
@pytest.mark.parametrize(
    "length",
    [
        CHUNK_ROWS,
        CHUNK_ROWS + 1,
        SHARD_ROWS,
        SHARD_ROWS + 1,
        3 * SHARD_ROWS + CHUNK_ROWS // 2,
    ],
)
def test_read_rows_matches_zarr_on_edge_windows(
    length, dtype, trailing, tmp_path
):
    array = filled_array(tmp_path, length, dtype, trailing)
    assert read_layout(array) is not None
    for start, stop in edge_windows(length):
        assert_same(
            read_rows(array, start, stop),
            zarr_rows(array, start, stop),
            f"rows [{start}, {stop})",
        )


BLOSC_CHAINS = [
    pytest.param(ChunkCodec("blosc", 3, "zstd"), id="blosc-zstd"),
    pytest.param(ChunkCodec("blosc", 5, "lz4"), id="blosc-lz4"),
]


@pytest.mark.parametrize("codec", BLOSC_CHAINS)
@pytest.mark.parametrize(
    ("dtype", "trailing"),
    [(np.float32, ()), (np.float32, (2,)), (np.uint32, ()), (np.int64, ())],
)
def test_read_rows_matches_zarr_for_blosc_chunks_that_zarr_wrote(
    codec, dtype, trailing, tmp_path
):
    length = 3 * SHARD_ROWS + CHUNK_ROWS // 2
    array = filled_array(tmp_path, length, dtype, trailing, codec=codec)
    assert read_layout(array).codec == codec
    for start, stop in edge_windows(length):
        assert_same(
            read_rows(array, start, stop),
            zarr_rows(array, start, stop),
            f"rows [{start}, {stop})",
        )


@pytest.mark.parametrize("codec", BLOSC_CHAINS)
def test_read_rows_reads_blosc_chunks_that_the_array_writer_wrote(
    codec, tmp_path
):
    length = 2 * SHARD_ROWS + 30
    values = random_values(length, np.float32, (), seed=3)
    array = sharded_array(
        tmp_path,
        (length,),
        chunks=(CHUNK_ROWS,),
        shards=(SHARD_ROWS,),
        codec=codec,
    )
    writer = ArrayWriter(shard_layout(array))
    writer.push(values)
    writer.finish()
    reopened = zarr.open_array(LocalStore(tmp_path / "bundle"), path="raw")
    assert_same(read_rows(reopened, 0, length), values)
    assert_same(zarr_rows(reopened, 0, length), values)


@pytest.mark.parametrize(
    "options",
    [{"shuffle": "shuffle"}, {"shuffle": "noshuffle", "blocksize": 64}],
)
def test_read_rows_reads_blosc_chunks_of_another_shuffle_directly(
    options, tmp_path
):
    array = _foreign_blosc(tmp_path, typesize=4, cname="zstd", **options)
    values = random_values(1000, np.float32, (), seed=5)
    array[:] = values
    assert read_layout(array) is not None
    assert_same(read_rows(array, 100, 900), values[100:900])
    with pytest.raises(ValueError, match="inner codecs must be"):
        shard_layout(array)


def test_read_layout_reads_blosc_that_declares_no_typesize(tmp_path):
    array = _foreign_blosc(tmp_path, cname="lz4")
    assert read_layout(array).codec == ChunkCodec("blosc", 5, "lz4")


def test_read_rows_returns_an_empty_window_without_a_request(tmp_path):
    filled_array(tmp_path, 1000, np.uint32, (2,))
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    store.reads.clear()
    for start, stop in [(0, 0), (500, 500), (1000, 1000), (1200, 1300)]:
        rows = read_rows(array, start, stop)
        assert rows.dtype == np.dtype(np.uint32)
        assert rows.shape == (0, 2)
    assert store.reads == []


def test_read_rows_sends_two_requests_for_part_of_a_shard(tmp_path):
    filled_array(tmp_path, 1000)
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    store.reads.clear()
    read_rows(array, 10, 20)
    assert store.reads == ["raw/c/0", "raw/c/0"]


def test_read_rows_sends_one_request_for_every_chunk_of_a_shard(tmp_path):
    filled_array(tmp_path, 1000)
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    store.reads.clear()
    read_rows(array, 0, SHARD_ROWS)
    assert store.reads == ["raw/c/0"]
    store.reads.clear()
    read_rows(array, 250, 520)
    assert sorted(store.reads) == [
        "raw/c/0",
        "raw/c/1",
        "raw/c/2",
        "raw/c/2",
    ]


def test_read_rows_returns_a_window_inside_one_chunk(tmp_path):
    array = filled_array(tmp_path, 1000)
    rows = read_rows(array, 70, 80)
    assert rows.shape == (10,)
    assert_same(rows, zarr_rows(array, 70, 80))


BUNDLE_FIXTURES = ["full_bundle", "mixed_bundle", "runs_bundle", "odd_bundle"]


@pytest.mark.parametrize("fixture", BUNDLE_FIXTURES)
def test_read_rows_matches_zarr_on_every_array_of_a_bundle(fixture, request):
    root = open_root(request.getfixturevalue(fixture))
    _, arrays = descendants(root)
    assert arrays
    try:
        for path, array in arrays.items():
            whole = zarr_rows(array, 0, array.shape[0])
            length = array.shape[0]
            windows = edge_windows(length) + random_windows(length, 11)
            for start, stop in windows:
                assert_same(
                    read_rows(array, start, stop),
                    whole[start:stop],
                    f"{fixture}/{path} rows [{start}, {stop})",
                )
    finally:
        close_store(root)


def _read_everything(channel, windows):
    """Return the arrays of a raw read of each window and of every level."""
    results = [channel.read(start, stop).values for start, stop in windows]
    for number in channel.levels:
        bins = channel.read(level=number)
        results.extend(
            part
            for part in (bins.min, bins.max, bins.mean, bins.var, bins.count)
            if part is not None
        )
    return results


@pytest.fixture(scope="module")
def built_conformance(tmp_path_factory):
    directory = tmp_path_factory.mktemp("conformance") / "conformance"
    subprocess.run(
        [sys.executable, str(BUILD_FIXTURES), str(directory)],
        check=True,
        capture_output=True,
    )
    return directory


@pytest.mark.parametrize("name", READABLE_CONFORMANCE)
def test_a_conformance_channel_reads_the_same_through_both_paths(
    name, built_conformance, monkeypatch
):
    path = built_conformance / CONFORMANCE_FIXTURES[name]["path"]
    rng = np.random.default_rng(3)
    with open_bundle(path) as bundle:
        for channel in bundle.continuous.values():
            span = max(1, channel.raw.shape[0]) * int(1e6 / channel.rate_hz + 1)
            starts = rng.integers(-span // 4, span, 100)
            widths = rng.integers(0, span, 100)
            windows = [(int(a), int(a + b)) for a, b in zip(starts, widths)]
            windows.append((None, None))
            direct = _read_everything(channel, windows)
            with monkeypatch.context() as patch:
                patch.setattr(
                    "timeseries_zarr.zarr_io.read_layout", lambda array: None
                )
                expected = _read_everything(channel, windows)
            assert len(direct) == len(expected)
            for actual, wanted in zip(direct, expected, strict=True):
                assert_same(actual, wanted, f"{name}/{channel.index}")


def test_read_rows_fills_a_shard_object_that_is_absent(tmp_path):
    array = filled_array(tmp_path, 1000)
    shard_file(array, 1).unlink()
    for start, stop in [(0, 1000), (260, 300), (200, 300)]:
        assert_same(
            read_rows(array, start, stop), zarr_rows(array, start, stop)
        )
    assert np.isnan(read_rows(array, 260, 300)).all()


def test_read_rows_fills_a_chunk_slot_that_the_index_marks_missing(tmp_path):
    array = filled_array(tmp_path, 1000, np.uint32)

    def drop_second_slot(table):
        table[1] = (MISSING, MISSING)

    rewrite_index(array, 1, drop_second_slot)
    rows = read_rows(array, 0, 1000)
    assert_same(rows, zarr_rows(array, 0, 1000))
    assert (
        rows[SHARD_ROWS + CHUNK_ROWS : SHARD_ROWS + 2 * CHUNK_ROWS] == 0
    ).all()


def test_read_rows_fills_a_run_whose_slots_are_all_missing(tmp_path):
    array = filled_array(tmp_path, 1000)

    def drop_all(table):
        table[:] = (MISSING, MISSING)

    rewrite_index(array, 0, drop_all)
    rows = read_rows(array, 10, 100)
    assert_same(rows, zarr_rows(array, 10, 100))
    assert np.isnan(rows).all()


def test_read_rows_fills_rows_in_shards_the_writer_never_created(tmp_path):
    values = random_values(1000, np.float32, seed=2)
    group = open_group(tmp_path / "bundle")
    array = create_array(
        group,
        "raw",
        (1000,),
        np.float32,
        (CHUNK_ROWS,),
        (SHARD_ROWS,),
        {},
        ChunkCodec("zstd", 3),
    )
    write_region(array, 0, values[: 2 * SHARD_ROWS])
    assert not shard_file(array, 2).exists()
    rows = read_rows(array, 400, 1000)
    assert_same(rows, zarr_rows(array, 400, 1000))
    assert np.isnan(rows[2 * SHARD_ROWS - 400 :]).all()


def test_read_rows_fills_a_shard_that_vanishes_between_its_requests(tmp_path):
    filled_array(tmp_path, 1000)
    store = _VanishingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    assert np.isnan(read_rows(array, 10, 20)).all()


def _flip_index_bit(array):
    path = shard_file(array, 1)
    data = bytearray(path.read_bytes())
    data[-10] ^= 0x01
    path.write_bytes(bytes(data))


def _truncate_shard(array):
    path = shard_file(array, 1)
    path.write_bytes(path.read_bytes()[:-1])


def _push_entry_past_the_end(array):
    def edit(table):
        table[3, 1] += 100

    rewrite_index(array, 1, edit)


def _cut_a_frame_short(array):
    def edit(table):
        table[2, 1] -= 3

    rewrite_index(array, 1, edit)


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(_flip_index_bit, id="flipped-index-bit"),
        pytest.param(_truncate_shard, id="truncated-shard"),
        pytest.param(_push_entry_past_the_end, id="entry-past-the-end"),
        pytest.param(_cut_a_frame_short, id="short-frame"),
    ],
)
def test_read_rows_names_the_array_and_shard_of_corrupt_data(corrupt, tmp_path):
    array = filled_array(tmp_path, 1000)
    corrupt(array)
    with pytest.raises(ValueError, match=r"shard 1 of array raw"):
        read_rows(array, 0, 1000)


class _CountingStore(_RecordingStore):
    """Count the reads and the bytes returned, through async reads only.

    A synchronous read raises TypeError, as FsspecStore does, so zarr reads
    through the async methods that a remote store has. Ranged reads run
    through get, so that each coalesced range counts as one request.
    """

    get_ranges = Store.get_ranges

    def __init__(self, store):
        super().__init__(store)
        self.bytes = 0

    def get_sync(self, key, *, prototype=None, byte_range=None):
        raise TypeError("no synchronous get")

    def reset(self):
        self.reads.clear()
        self.bytes = 0

    async def get(self, key, prototype, byte_range=None):
        result = await super().get(key, prototype, byte_range)
        self.bytes += 0 if result is None else len(result)
        return result

    async def get_partial_values(self, prototype, key_ranges):
        results = await super().get_partial_values(prototype, key_ranges)
        self.bytes += sum(len(part) for part in results if part is not None)
        return results


def _local_store(path):
    return LocalStore(path, read_only=True)


def _memory_tree_store(path):
    return _memory_store(path)


STORE_KINDS = [
    pytest.param(_local_store, id="local"),
    pytest.param(_memory_tree_store, id="memory"),
]


def counting_array(make_store, tmp_path):
    """Return a counting store over the array of filled_array, and the array."""
    filled_array(tmp_path, 1000)
    store = _CountingStore(make_store(tmp_path / "bundle"))
    array = zarr.open_array(store, path="raw")
    store.reset()
    return store, array


def zarr_cost(make_store, tmp_path, window, monkeypatch):
    """Return the requests and bytes of a cold read of window through zarr."""
    store, array = counting_array(make_store, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr("timeseries_zarr.zarr_io.read_layout", lambda a: None)
        read_rows(array, *window)
    return len(store.reads), store.bytes


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_cold_read_inside_one_shard_sends_two_requests_and_a_warm_read_one(
    make_store, tmp_path
):
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, 10, 20)
    assert store.reads == ["raw/c/0", "raw/c/0"]
    store.reset()
    read_rows(array, 100, 110)
    assert store.reads == ["raw/c/0"]


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_read_across_a_shard_edge_sends_four_requests_cold_and_two_warm(
    make_store, tmp_path
):
    store, array = counting_array(make_store, tmp_path)
    window = (SHARD_ROWS - 6, SHARD_ROWS + 4)
    read_rows(array, *window)
    assert sorted(store.reads) == ["raw/c/0", "raw/c/0", "raw/c/1", "raw/c/1"]
    store.reset()
    read_rows(array, *window)
    assert sorted(store.reads) == ["raw/c/0", "raw/c/1"]


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_warm_read_of_every_chunk_of_a_shard_sends_one_request(
    make_store, tmp_path
):
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, 10, 20)
    store.reset()
    rows = read_rows(array, 0, SHARD_ROWS)
    assert store.reads == ["raw/c/0"]
    assert store.bytes < INDEX_BYTES + rows.nbytes
    assert_same(rows, zarr_rows(array, 0, SHARD_ROWS))


@pytest.mark.parametrize("make_store", STORE_KINDS)
@pytest.mark.parametrize(
    "window",
    [(10, 20), (0, SHARD_ROWS), (SHARD_ROWS - 6, SHARD_ROWS + 4), (0, 1000)],
)
def test_a_cold_read_sends_no_more_requests_or_bytes_than_zarr(
    make_store, window, tmp_path, monkeypatch
):
    requests, size = zarr_cost(
        make_store, tmp_path / "zarr", window, monkeypatch
    )
    store, array = counting_array(make_store, tmp_path / "direct")
    read_rows(array, *window)
    assert len(store.reads) <= requests
    assert store.bytes <= size


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_warm_read_saves_the_index_bytes_of_the_zarr_read(
    make_store, tmp_path, monkeypatch
):
    window = (70, 130)
    requests, size = zarr_cost(
        make_store, tmp_path / "zarr", window, monkeypatch
    )
    store, array = counting_array(make_store, tmp_path / "direct")
    read_rows(array, 0, 10)
    store.reset()
    read_rows(array, *window)
    assert len(store.reads) == requests - 1
    assert store.bytes == size - INDEX_BYTES


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_second_array_of_the_store_reads_its_own_index(make_store, tmp_path):
    filled_array(tmp_path, 1000, seed=1)
    other = sharded_array(
        tmp_path, (1000,), np.float32, name="other", chunks=(64,), shards=(256,)
    )
    other[:] = random_values(1000, np.float32, seed=2)
    store = _CountingStore(make_store(tmp_path / "bundle"))
    root = zarr.open_group(store, mode="r")
    raw, other = root["raw"], root["other"]
    read_rows(raw, 10, 20)
    store.reset()
    read_rows(other, 10, 20)
    assert store.reads == ["other/c/0", "other/c/0"]


def test_close_store_makes_the_next_read_of_the_same_store_fetch_its_index(
    tmp_path,
):
    filled_array(tmp_path, 1000)
    store = _CountingStore(LocalStore(tmp_path / "bundle", read_only=True))
    root = zarr.open_group(store, mode="r")
    array = root["raw"]
    read_rows(array, 10, 20)
    store.reset()
    read_rows(array, 10, 20)
    assert store.reads == ["raw/c/0"]
    close_store(root)
    reopened = zarr.open_group(store, mode="r")["raw"]
    store.reset()
    read_rows(reopened, 10, 20)
    assert store.reads == ["raw/c/0", "raw/c/0"]


def test_close_store_keeps_the_indexes_of_another_store(tmp_path):
    filled_array(tmp_path, 1000)
    first = zarr.open_group(
        LocalStore(tmp_path / "bundle", read_only=True), mode="r"
    )
    second = _CountingStore(LocalStore(tmp_path / "bundle", read_only=True))
    kept = zarr.open_group(second, mode="r")["raw"]
    read_rows(first["raw"], 10, 20)
    read_rows(kept, 10, 20)
    close_store(first)
    second.reset()
    read_rows(kept, 10, 20)
    assert second.reads == ["raw/c/0"]


def test_a_new_bundle_on_the_same_path_fetches_the_indexes_again(tmp_path):
    path = write_many_channels(tmp_path / "many", 2)
    with open_bundle(path) as first:
        read_rows(first.continuous[0].raw, 0, 10)
        held = len(_SHARD_INDEXES)
        assert held >= 1
    with open_bundle(path) as second:
        before = len(_SHARD_INDEXES)
        read_rows(second.continuous[0].raw, 0, 10)
        assert len(_SHARD_INDEXES) == before + 1


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_stack_sends_two_requests_per_channel_cold_and_one_warm(
    make_store, tmp_path
):
    channels = 8
    path = write_many_channels(tmp_path / "bundle", channels, WriteOpts())
    store = _CountingStore(make_store(path))
    with open_bundle(store) as bundle:
        store.reset()
        for expected in (2 * channels, channels):
            bundle.stack(list(range(channels)), 0, 5_000_000, max_workers=4)
            raw = [key for key in store.reads if key.endswith("/raw/c/0/0")]
            assert len(raw) == expected
            store.reset()


def test_the_cache_drops_the_indexes_of_a_store_that_is_collected(tmp_path):
    filled_array(tmp_path, 1000)
    gc.collect()
    before = len(_SHARD_INDEXES)
    store = LocalStore(tmp_path / "bundle", read_only=True)
    array = zarr.open_array(store, path="raw")
    read_rows(array, 10, 20)
    read_rows(array, 300, 310)
    assert len(_SHARD_INDEXES) == before + 2
    del array, store
    gc.collect()
    assert len(_SHARD_INDEXES) == before


def test_a_collected_store_leaves_no_index_for_a_store_at_its_address(tmp_path):
    filled_array(tmp_path, 1000)
    for _ in range(20):
        store = _CountingStore(LocalStore(tmp_path / "bundle", read_only=True))
        array = zarr.open_array(store, path="raw")
        store.reset()
        read_rows(array, 10, 20)
        assert store.reads == ["raw/c/0", "raw/c/0"]
        del array, store
        gc.collect()


CHANNEL_COUNT = 64
CHANNEL_SAMPLES = 12_000
CHANNEL_RATE_HZ = 1000.0
CONCURRENT_STACKS = 200
CONCURRENT_SECONDS = 2.0
THREAD_COUNT = 32


def write_many_channels(path, count, opts=_SPEC_OPTS):
    """Write count channels of random samples, several shards each by default."""
    rng = np.random.default_rng(4)
    sources = [
        ArrayContinuousSource(
            rng.standard_normal(CHANNEL_SAMPLES).astype(np.float32),
            id=f"channel-{index}",
            name=f"channel-{index}",
            rate_hz=CHANNEL_RATE_HZ,
        )
        for index in range(count)
    ]
    write_bundle(sources, [], output_path=path, opts=opts)
    return path


@pytest.fixture(scope="module")
def many_channels(tmp_path_factory):
    return write_many_channels(
        tmp_path_factory.mktemp("many") / "bundle", CHANNEL_COUNT
    )


def _fsspec_store(path):
    wrapper = pytest.importorskip("fsspec.implementations.asyn_wrapper")
    local = pytest.importorskip("fsspec.implementations.local")
    filesystem = wrapper.AsyncFileSystemWrapper(
        local.LocalFileSystem(), asynchronous=True
    )
    return FsspecStore(filesystem, path=str(path), read_only=True)


CONCURRENT_STORES = [
    pytest.param(_local_store, id="local"),
    pytest.param(_fsspec_store, id="fsspec"),
]


@pytest.mark.parametrize("make_store", CONCURRENT_STORES)
def test_stack_returns_the_same_bytes_at_32_threads_as_at_one(
    make_store, many_channels
):
    rng = np.random.default_rng(8)
    span_us = int(CHANNEL_SAMPLES * 1e6 / CHANNEL_RATE_HZ)
    indices = list(range(CHANNEL_COUNT))
    with open_bundle(make_store(many_channels)) as bundle:
        for _ in range(CONCURRENT_STACKS):
            start = int(rng.integers(0, span_us))
            end = start + int(rng.integers(0, span_us // 3))
            serial = bundle.stack(indices, start, end, max_workers=1)
            parallel = bundle.stack(indices, start, end, max_workers=32)
            assert_same(parallel.values, serial.values)


@pytest.mark.parametrize("make_store", CONCURRENT_STORES)
def test_32_threads_read_random_windows_of_one_channel_as_zarr_does(
    make_store, many_channels
):
    errors = []
    with open_bundle(make_store(many_channels)) as bundle:
        raw = bundle.continuous[3].raw
        whole = zarr_rows(raw, 0, raw.shape[0])
        deadline = time.monotonic() + CONCURRENT_SECONDS

        def work(seed):
            rng = np.random.default_rng(seed)
            try:
                while time.monotonic() < deadline:
                    start = int(rng.integers(0, whole.shape[0] + 5))
                    stop = start + int(rng.integers(0, 3000))
                    assert_same(read_rows(raw, start, stop), whole[start:stop])
            except BaseException as error:
                errors.append(error)

        threads = [
            threading.Thread(target=work, args=(seed,))
            for seed in range(THREAD_COUNT)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert errors == []


BATCH_SHAPES = [
    (CHUNK_ROWS, np.float32, ()),
    (SHARD_ROWS + 1, np.float32, (2,)),
    (3 * SHARD_ROWS + CHUNK_ROWS // 2, np.uint32, ()),
    (SHARD_ROWS, np.int64, ()),
]


def batch_arrays(tmp_path):
    """Return one sharded array for each entry of BATCH_SHAPES."""
    return [
        filled_array(tmp_path / f"array{number}", length, dtype, trailing)
        for number, (length, dtype, trailing) in enumerate(BATCH_SHAPES)
    ]


def read_through_fetch(requests):
    """Return read_rows of each request that fetch_rows fetched together."""
    fetches = fetch_rows(requests)
    return [
        read_rows(array, start, stop, fetch)
        for (array, start, stop), fetch in zip(requests, fetches, strict=True)
    ]


def test_fetch_rows_matches_zarr_on_edge_windows(tmp_path):
    arrays = batch_arrays(tmp_path)
    for position in range(len(edge_windows(1000))):
        requests = [
            (array, *edge_windows(array.shape[0])[position]) for array in arrays
        ]
        for (array, start, stop), rows in zip(
            requests, read_through_fetch(requests), strict=True
        ):
            assert_same(
                rows,
                zarr_rows(array, start, stop),
                f"{array.path} rows [{start}, {stop})",
            )


def test_fetch_rows_matches_zarr_on_random_windows(tmp_path):
    arrays = batch_arrays(tmp_path)
    windows = [
        random_windows(array.shape[0], 20 + n) for n, array in enumerate(arrays)
    ]
    for position in range(WINDOWS_PER_ARRAY):
        requests = [
            (array, *windows[number][position])
            for number, array in enumerate(arrays)
        ]
        for (array, start, stop), rows in zip(
            requests, read_through_fetch(requests), strict=True
        ):
            assert_same(rows, zarr_rows(array, start, stop))


def test_fetch_rows_matches_zarr_on_one_array_in_many_windows(tmp_path):
    array = filled_array(tmp_path, 1000)
    requests = [(array, start, stop) for start, stop in edge_windows(1000)]
    for (_, start, stop), rows in zip(
        requests, read_through_fetch(requests), strict=True
    ):
        assert_same(rows, zarr_rows(array, start, stop))


def test_fetch_rows_returns_nothing_for_a_foreign_array(tmp_path):
    foreign = _foreign_gzip(tmp_path)
    values = random_values(1000, np.float32, seed=5)
    foreign[:] = values
    sharded = filled_array(tmp_path / "sharded", 1000)
    fetches = fetch_rows([(foreign, 10, 50), (sharded, 10, 50)])
    assert fetches[0] is None
    assert fetches[1] is not None
    assert_same(read_rows(foreign, 10, 50), values[10:50])


def test_fetch_rows_of_no_requests_returns_no_fetches():
    assert fetch_rows([]) == []


def test_fetch_rows_sends_no_request_for_an_empty_window(tmp_path):
    filled_array(tmp_path, 1000, np.uint32, (2,))
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    store.reads.clear()
    requests = [(array, 0, 0), (array, 1000, 1000), (array, 1200, 1300)]
    for rows in read_through_fetch(requests):
        assert rows.dtype == np.dtype(np.uint32)
        assert rows.shape == (0, 2)
    assert store.reads == []


def count_store_rounds(monkeypatch):
    """Return a list that gets one entry for each round of store reads."""
    rounds = []
    real = zarr_io.get_objects

    def counting(requests):
        rounds.append(len(requests))
        return real(requests)

    monkeypatch.setattr(zarr_io, "get_objects", counting)
    return rounds


def test_fetch_rows_reads_the_store_in_two_rounds(tmp_path, monkeypatch):
    arrays = batch_arrays(tmp_path)
    rounds = count_store_rounds(monkeypatch)
    requests = [(array, 10, array.shape[0]) for array in arrays]
    fetches = fetch_rows(requests)
    assert len(rounds) == 2
    for (array, start, stop), fetch in zip(requests, fetches, strict=True):
        read_rows(array, start, stop, fetch)
    assert len(rounds) == 2


def test_read_rows_with_a_fetch_sends_no_request(tmp_path):
    filled_array(tmp_path, 1000)
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    [fetch] = fetch_rows([(array, 10, 700)])
    store.reads.clear()
    read_rows(array, 10, 700, fetch)
    assert store.reads == []


def test_read_rows_decodes_a_fetch_on_the_calling_thread(tmp_path):
    array = filled_array(tmp_path, 1000)
    [fetch] = fetch_rows([(array, 10, 700)])
    threads = []

    def decode():
        threads.append(threading.get_ident())
        return read_rows(array, 10, 700, fetch)

    worker = threading.Thread(target=decode)
    worker.start()
    worker.join()
    assert threads == [worker.ident]


def test_fetch_rows_fills_a_shard_object_that_is_absent(tmp_path):
    array = filled_array(tmp_path, 1000)
    shard_file(array, 1).unlink()
    requests = [(array, 0, 1000), (array, 260, 300)]
    for (_, start, stop), rows in zip(
        requests, read_through_fetch(requests), strict=True
    ):
        assert_same(rows, zarr_rows(array, start, stop))


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(_flip_index_bit, id="flipped-index-bit"),
        pytest.param(_truncate_shard, id="truncated-shard"),
    ],
)
def test_fetch_rows_names_the_array_and_shard_of_a_corrupt_index(
    corrupt, tmp_path
):
    array = filled_array(tmp_path, 1000)
    other = filled_array(tmp_path / "other", 1000)
    corrupt(array)
    with pytest.raises(ValueError, match=r"shard 1 of array raw"):
        fetch_rows([(other, 0, 1000), (array, 0, 1000)])


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(_push_entry_past_the_end, id="entry-past-the-end"),
        pytest.param(_cut_a_frame_short, id="short-frame"),
    ],
)
def test_read_rows_names_the_array_and_shard_of_a_corrupt_chunk_after_a_fetch(
    corrupt, tmp_path
):
    array = filled_array(tmp_path, 1000)
    corrupt(array)
    [fetch] = fetch_rows([(array, 0, 1000)])
    with pytest.raises(ValueError, match=r"shard 1 of array raw"):
        read_rows(array, 0, 1000, fetch)


def test_fetch_rows_rejects_a_negative_start(tmp_path):
    array = filled_array(tmp_path, 1000)
    with pytest.raises(ValueError, match=r"0 <= start <= stop, got \[-2, 3\)"):
        fetch_rows([(array, 0, 5), (array, -2, 3)])


def test_fetch_rows_rejects_a_stop_below_the_start(tmp_path):
    array = filled_array(tmp_path, 1000)
    with pytest.raises(ValueError, match=r"got \[5, 4\)"):
        fetch_rows([(array, 5, 4)])


@pytest.mark.parametrize(
    ("start", "stop"), [(10, 701), (11, 700), (0, 700), (10, 1000)]
)
def test_read_rows_rejects_a_fetch_of_other_rows(tmp_path, start, stop):
    array = filled_array(tmp_path, 1000)
    [fetch] = fetch_rows([(array, 10, 700)])
    with pytest.raises(ValueError, match=r"fetch holds rows \[10, 700\)"):
        read_rows(array, start, stop, fetch)


def test_read_rows_rejects_a_fetch_of_another_array(tmp_path):
    array = filled_array(tmp_path / "a", 1000)
    other = filled_array(tmp_path / "b", 1000)
    [fetch] = fetch_rows([(array, 10, 700)])
    with pytest.raises(ValueError, match=r"fetch holds rows"):
        read_rows(other, 10, 700, fetch)


# arrays with a channel axis

CHANNEL_ROWS = 3 * SHARD_ROWS + CHUNK_ROWS // 2
CHANNEL_CODECS = [
    pytest.param(
        ZstdCodec(level=3, checksum=False),
        ChunkCodec("zstd", 3),
        id="zstd",
    ),
    pytest.param(
        BloscCodec(
            typesize=4,
            cname="zstd",
            clevel=3,
            shuffle="bitshuffle",
            blocksize=0,
        ),
        ChunkCodec("blosc", 3, "zstd"),
        id="blosc",
    ),
]
CHANNEL_SHAPES = [
    pytest.param((7,), (CHUNK_ROWS, 1), (SHARD_ROWS, 1), id="chunk1-shard1"),
    pytest.param((7,), (CHUNK_ROWS, 3), (SHARD_ROWS, 9), id="chunk3-shard9"),
    pytest.param((6,), (CHUNK_ROWS, 2), (SHARD_ROWS, 6), id="chunk2-shard6"),
    pytest.param(
        (4, 2), (CHUNK_ROWS, 1, 2), (SHARD_ROWS, 1, 2), id="minmax-chunk1"
    ),
    pytest.param(
        (4, 2), (CHUNK_ROWS, 2, 2), (SHARD_ROWS, 4, 2), id="minmax-chunk2"
    ),
]
WRITE_ORDERS = ["morton", "lexicographic"]


def channel_zarr_array(
    tmp_path, tail, chunks, shards, compressor, order, dtype=np.float32
):
    """Write random rows into an array with a channel axis through zarr."""
    shape = (CHANNEL_ROWS, *tail)
    values = random_values(CHANNEL_ROWS, dtype, tail, seed=11)
    sharding = ShardingCodec(
        chunk_shape=chunks,
        codecs=[BytesCodec(endian="little"), compressor],
        subchunk_write_order=order,
    )
    array = zarr.create_array(
        LocalStore(tmp_path / "bundle"),
        name="raw",
        shape=shape,
        chunks=shards,
        dtype=dtype,
        serializer=sharding,
        compressors=None,
        filters=None,
        fill_value=float("nan") if np.dtype(dtype).kind == "f" else 0,
        config={"write_empty_chunks": True},
    )
    array[:] = values
    return array


def zarr_block(array, start, stop, first, last):
    """Read rows and channels through zarr."""
    return np.asarray(array[start:stop, first:last])


def column_windows(columns):
    """Return channel ranges of one channel, runs, and the whole axis."""
    return [
        (0, 1),
        (columns - 1, columns),
        (1, 3),
        (0, columns),
        (2, columns + 4),
        (columns, columns + 2),
        (2, 2),
    ]


@pytest.mark.parametrize("order", WRITE_ORDERS)
@pytest.mark.parametrize(("compressor", "codec"), CHANNEL_CODECS)
@pytest.mark.parametrize(("tail", "chunks", "shards"), CHANNEL_SHAPES)
def test_read_columns_matches_zarr_on_edge_windows(
    tmp_path, tail, chunks, shards, compressor, codec, order
):
    array = channel_zarr_array(
        tmp_path, tail, chunks, shards, compressor, order
    )
    layout = read_layout(array)
    assert layout.channel_axis
    assert layout.codec == codec
    for start, stop in edge_windows(CHANNEL_ROWS):
        for first, last in column_windows(tail[0]):
            assert_same(
                read_columns(array, start, stop, first, last),
                zarr_block(array, start, stop, first, last),
                f"rows [{start}, {stop}) channels [{first}, {last})",
            )


@pytest.mark.parametrize("order", WRITE_ORDERS)
@pytest.mark.parametrize(("tail", "chunks", "shards"), CHANNEL_SHAPES)
def test_read_columns_matches_zarr_on_random_windows(
    tmp_path, tail, chunks, shards, order
):
    compressor = CHANNEL_CODECS[0].values[0]
    array = channel_zarr_array(
        tmp_path, tail, chunks, shards, compressor, order
    )
    rng = np.random.default_rng(4)
    for start, stop in random_windows(CHANNEL_ROWS, 6)[:40]:
        first = int(rng.integers(0, tail[0] + 1))
        last = first + int(rng.integers(0, tail[0] + 1))
        assert_same(
            read_columns(array, start, stop, first, last),
            zarr_block(array, start, stop, first, last),
            f"rows [{start}, {stop}) channels [{first}, {last})",
        )


@pytest.mark.parametrize("order", WRITE_ORDERS)
@pytest.mark.parametrize(("tail", "chunks", "shards"), CHANNEL_SHAPES)
def test_read_rows_returns_every_channel_of_an_array_with_a_channel_axis(
    tmp_path, tail, chunks, shards, order
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path, tail, chunks, shards, compressor, order
    )
    for start, stop in edge_windows(CHANNEL_ROWS):
        assert_same(
            read_rows(array, start, stop), zarr_rows(array, start, stop)
        )


@pytest.mark.parametrize("order", WRITE_ORDERS)
@pytest.mark.parametrize(("tail", "chunks", "shards"), CHANNEL_SHAPES)
def test_channel_array_reads_each_channel_as_zarr_does(
    tmp_path, tail, chunks, shards, order
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path, tail, chunks, shards, compressor, order
    )
    for column in range(tail[0]):
        channel = ChannelArray(array, column)
        for start, stop in edge_windows(CHANNEL_ROWS):
            assert_same(
                read_rows(channel, start, stop),
                np.asarray(array[start:stop, column]),
                f"channel {column} rows [{start}, {stop})",
            )


def test_read_columns_reads_the_integer_dtypes_of_a_channel_axis(tmp_path):
    compressor = ZstdCodec(level=3, checksum=False)
    array = channel_zarr_array(
        tmp_path,
        (5,),
        (CHUNK_ROWS, 2),
        (SHARD_ROWS, 6),
        compressor,
        "morton",
        dtype=np.uint16,
    )
    for first, last in column_windows(5):
        assert_same(
            read_columns(array, 10, 500, first, last),
            zarr_block(array, 10, 500, first, last),
        )


def channel_shard_file(array, *shard):
    """Return the path of a shard file of an array in a local store."""
    zeros = ("0",) * (array.ndim - len(shard))
    parts = ("c", *map(str, shard), *zeros)
    return Path(array.store_path.store.root, array.path, *parts)


def test_read_columns_fills_a_shard_object_that_is_absent(tmp_path):
    array = channel_zarr_array(
        tmp_path,
        (7,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    channel_shard_file(array, 1, 4).unlink()
    for first, last in [(4, 5), (3, 6), (0, 7)]:
        block = read_columns(array, 0, CHANNEL_ROWS, first, last)
        assert_same(block, zarr_block(array, 0, CHANNEL_ROWS, first, last))
    block = read_columns(array, SHARD_ROWS, 2 * SHARD_ROWS, 4, 5)
    assert np.isnan(block).all()


def test_read_columns_fills_a_chunk_that_the_index_marks_missing(tmp_path):
    array = channel_zarr_array(
        tmp_path,
        (7,),
        (CHUNK_ROWS, 3),
        (SHARD_ROWS, 9),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
        dtype=np.uint32,
    )
    path = channel_shard_file(array, 0, 0)
    data = bytearray(path.read_bytes())
    size = 16 * (SHARD_ROWS // CHUNK_ROWS) * 3 + 4
    table = (
        np.frombuffer(bytes(data[-size:-4]), dtype="<u8").reshape(-1, 2).copy()
    )
    table[1 * 3 + 1] = (MISSING, MISSING)
    body = table.tobytes()
    data[-size:] = body + struct.pack("<I", google_crc32c.value(body))
    path.write_bytes(bytes(data))
    block = read_columns(array, 0, SHARD_ROWS, 0, 7)
    assert_same(block, zarr_block(array, 0, SHARD_ROWS, 0, 7))
    assert (block[CHUNK_ROWS : 2 * CHUNK_ROWS, 3:6] == 0).all()
    assert (block[:CHUNK_ROWS, 3:6] != 0).any()


def test_read_columns_reads_a_column_of_a_shard_the_writer_never_created(
    tmp_path,
):
    group = open_group(tmp_path / "bundle")
    array = create_array(
        group,
        "raw",
        (CHANNEL_ROWS, 3),
        np.float32,
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        {},
        ChunkCodec("zstd", 3),
    )
    values = random_values(CHANNEL_ROWS, np.float32, (), seed=1)
    writer = ArrayWriter(shard_layout(array, column=0))
    writer.push(values)
    writer.finish()
    reopened = zarr.open_array(LocalStore(tmp_path / "bundle"), path="raw")
    assert_same(read_columns(reopened, 0, CHANNEL_ROWS, 0, 1)[:, 0], values)
    assert np.isnan(read_columns(reopened, 0, CHANNEL_ROWS, 1, 3)).all()


def test_read_columns_returns_the_channels_of_a_whole_row_array(tmp_path):
    array = filled_array(tmp_path, 700, np.float32, (4,))
    assert not read_layout(array).channel_axis
    for first, last in [(0, 4), (1, 3), (3, 9), (2, 2)]:
        assert_same(
            read_columns(array, 20, 600, first, last),
            zarr_block(array, 20, 600, first, last),
        )
    channel = ChannelArray(array, 2)
    assert_same(read_rows(channel, 5, 400), np.asarray(array[5:400, 2]))


def test_read_columns_reads_a_foreign_array_through_zarr(tmp_path, monkeypatch):
    array = open_group(tmp_path / "gzip").create_array(
        name="raw",
        shape=(1000, 4),
        chunks=(64, 1),
        shards=(256, 1),
        dtype=np.float32,
        compressors=GzipCodec(),
    )
    values = random_values(1000, np.float32, (4,), seed=5)
    array[:] = values
    fail_on_decode(monkeypatch)
    assert_same(read_columns(array, 100, 300, 1, 3), values[100:300, 1:3])
    assert_same(read_rows(ChannelArray(array, 1), 100, 300), values[100:300, 1])


@pytest.mark.parametrize(("first", "last"), [(-1, 2), (3, 1)])
def test_read_columns_rejects_a_bad_channel_range(tmp_path, first, last):
    array = filled_array(tmp_path, 100, np.float32, (4,))
    with pytest.raises(ValueError, match="channel range"):
        read_columns(array, 0, 10, first, last)


def test_read_columns_returns_an_empty_block_for_no_rows_or_no_channels(
    tmp_path,
):
    array = channel_zarr_array(
        tmp_path,
        (4, 2),
        (CHUNK_ROWS, 1, 2),
        (SHARD_ROWS, 1, 2),
        CHANNEL_CODECS[0].values[0],
        "morton",
    )
    assert read_columns(array, 5, 5, 0, 4).shape == (0, 4, 2)
    assert read_columns(array, 0, 10, 2, 2).shape == (10, 0, 2)
    past = read_columns(array, CHANNEL_ROWS + 5, CHANNEL_ROWS + 9, 0, 4)
    assert past.shape == (0, 4, 2)
    assert read_columns(array, 0, 10, 9, 12).dtype == np.float32


def test_a_cold_read_of_one_channel_sends_two_requests_and_a_warm_read_one(
    tmp_path,
):
    channel_zarr_array(
        tmp_path,
        (7,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    channel = ChannelArray(zarr.open_array(store, path="raw"), 3)
    store.reads.clear()
    read_rows(channel, 10, 20)
    assert store.reads == ["raw/c/0/3", "raw/c/0/3"]
    store.reads.clear()
    read_rows(channel, 100, 110)
    assert store.reads == ["raw/c/0/3"]


def test_one_channel_of_a_slot_major_shard_takes_a_range_for_each_slot(
    tmp_path,
):
    channel_zarr_array(
        tmp_path,
        (3,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 3),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    store = _RecordingStore(LocalStore(tmp_path / "bundle", read_only=True))
    array = zarr.open_array(store, path="raw")
    store.reads.clear()
    read_columns(array, 0, SHARD_ROWS, 1, 2)
    assert store.reads == ["raw/c/0/0"] * (1 + SHARD_ROWS // CHUNK_ROWS)
    store.reads.clear()
    read_columns(array, 0, SHARD_ROWS, 0, 3)
    assert store.reads == ["raw/c/0/0"]


@pytest.fixture
def channel_pair(tmp_path):
    """Return an array of 4 channels with minmax pairs and its values."""
    values = random_values(CHANNEL_ROWS, np.float32, (4, 2), seed=7)
    array = sharded_array(
        tmp_path,
        (CHANNEL_ROWS, 4, 2),
        chunks=(CHUNK_ROWS, 1, 2),
        shards=(SHARD_ROWS, 1, 2),
    )
    array[:] = values
    return array, values


def test_channel_array_names_the_rows_and_the_axes_after_the_channel_axis(
    channel_pair,
):
    array, _ = channel_pair
    channel = ChannelArray(array, 2)
    assert channel.shape == (CHANNEL_ROWS, 2)
    assert channel.ndim == 2
    assert channel.dtype == np.dtype(np.float32)
    assert channel.path == "raw"


def test_channel_array_of_a_rank_1_array_has_the_shape_of_the_array(tmp_path):
    array = filled_array(tmp_path, 300)
    channel = ChannelArray(array)
    assert channel.shape == (300,)
    assert channel.ndim == 1
    assert_same(channel[10:20], zarr_rows(array, 10, 20))
    assert_same(channel[7], np.asarray(array[7]))


def test_channel_array_indexes_a_row_and_a_slice_of_rows(channel_pair):
    array, values = channel_pair
    channel = ChannelArray(array, 3)
    assert_same(channel[5], values[5, 3])
    assert_same(channel[CHANNEL_ROWS - 1], values[-1, 3])
    assert_same(channel[-1], values[-1, 3])
    assert_same(channel[-CHANNEL_ROWS], values[0, 3])
    assert_same(channel[10:200], values[10:200, 3])
    assert_same(channel[:], values[:, 3])
    assert_same(channel[-30:], values[-30:, 3])
    assert_same(channel[:5000], values[:5000, 3])
    assert_same(channel[7:7], values[7:7, 3])
    assert_same(channel[300:100], values[300:100, 3])
    assert_same(channel[10:500:7], values[10:500:7, 3])


@pytest.mark.parametrize("row", [CHANNEL_ROWS, -CHANNEL_ROWS - 1])
def test_channel_array_rejects_a_row_outside_the_array(channel_pair, row):
    array, _ = channel_pair
    with pytest.raises(IndexError, match="outside raw"):
        ChannelArray(array, 0)[row]


def test_channel_array_rejects_a_slice_with_a_negative_step(channel_pair):
    array, _ = channel_pair
    with pytest.raises(ValueError, match="positive step"):
        ChannelArray(array, 0)[::-1]


def test_channel_array_rejects_a_key_that_is_not_a_row_or_a_slice(
    channel_pair,
):
    array, _ = channel_pair
    with pytest.raises(TypeError):
        ChannelArray(array, 0)["a"]


@pytest.mark.parametrize("column", [-1, 4])
def test_channel_array_rejects_a_column_outside_the_channel_axis(
    channel_pair, column
):
    array, _ = channel_pair
    with pytest.raises(ValueError, match="not an index along axis 1"):
        ChannelArray(array, column)


def test_channel_array_rejects_a_column_of_a_rank_1_array(tmp_path):
    array = filled_array(tmp_path, 100)
    with pytest.raises(ValueError, match="no channel axis"):
        ChannelArray(array, 0)


def test_read_rows_of_a_channel_array_rejects_a_fetch_of_another_channel(
    channel_pair,
):
    array, _ = channel_pair
    fetches = fetch_rows([(array, 0, 100)])
    with pytest.raises(ValueError, match="channels"):
        read_rows(ChannelArray(array, 1), 0, 100, fetches[0])


# fetch_rows with channels

CHANNELS = 5


class _KindStore(WrapperStore):
    """Record the key and the kind of range of every get of a chunk object."""

    def __init__(self, store):
        super().__init__(store)
        self.calls = []

    async def get(self, key, prototype, byte_range=None):
        if key.startswith("raw/c/"):
            self.calls.append((key, type(byte_range).__name__))
        return await super().get(key, prototype, byte_range)


@pytest.fixture
def group_store(tmp_path):
    """Return a store over an array with channel chunks, and its array."""
    channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    store = _KindStore(LocalStore(tmp_path / "bundle", read_only=True))
    return store, zarr.open_array(store, path="raw")


def test_fetch_rows_takes_the_indexes_of_every_channel_before_the_data(
    group_store,
):
    store, array = group_store
    requests = [(ChannelArray(array, k), 10, 100) for k in range(CHANNELS)]
    fetches = fetch_rows(requests)
    kinds = [kind for _, kind in store.calls]
    assert (
        kinds
        == ["SuffixByteRequest"] * CHANNELS + ["RangeByteRequest"] * CHANNELS
    )
    store.calls.clear()
    rows = [
        read_rows(channel, start, stop, fetch)
        for (channel, start, stop), fetch in zip(requests, fetches, strict=True)
    ]
    assert store.calls == []
    for (channel, start, stop), got in zip(requests, rows, strict=True):
        assert_same(got, np.asarray(array[start:stop, channel.column]))


def test_fetch_rows_takes_the_index_of_a_shard_once(group_store):
    store, array = group_store
    channel = ChannelArray(array, 2)
    requests = [(channel, 0, 20), (channel, 100, 130), (channel, 5, 6)]
    fetches = fetch_rows(requests)
    kinds = [kind for _, kind in store.calls]
    assert kinds == ["SuffixByteRequest"] + ["RangeByteRequest"] * 3
    for (_, start, stop), fetch in zip(requests, fetches, strict=True):
        assert_same(
            read_rows(channel, start, stop, fetch),
            np.asarray(array[start:stop, 2]),
        )


def test_fetch_rows_takes_a_whole_shard_in_one_request(group_store):
    store, array = group_store
    channels = [ChannelArray(array, k) for k in (1, 3)]
    fetches = fetch_rows([(channel, 0, SHARD_ROWS) for channel in channels])
    assert sorted(store.calls) == [
        ("raw/c/0/1", "NoneType"),
        ("raw/c/0/3", "NoneType"),
    ]
    for channel, fetch in zip(channels, fetches, strict=True):
        assert_same(
            read_rows(channel, 0, SHARD_ROWS, fetch),
            np.asarray(array[:SHARD_ROWS, channel.column]),
        )


def test_fetch_rows_skips_the_index_of_a_cached_shard(group_store):
    store, array = group_store
    channel = ChannelArray(array, 4)
    read_rows(channel, 0, 10)
    store.calls.clear()
    fetch_rows([(channel, 20, 30)])
    assert [kind for _, kind in store.calls] == ["RangeByteRequest"]


def test_fetch_rows_takes_a_channel_range_with_five_items(group_store):
    store, array = group_store
    requests = [(array, 0, 300, 1, 4), (array, 40, 60, 0, CHANNELS)]
    fetches = fetch_rows(requests)
    assert all(fetch is not None for fetch in fetches)
    store.calls.clear()
    blocks = [
        read_columns(array, start, stop, first, last, fetch)
        for (_, start, stop, first, last), fetch in zip(
            requests, fetches, strict=True
        )
    ]
    assert store.calls == []
    for (_, start, stop, first, last), block in zip(
        requests, blocks, strict=True
    ):
        assert_same(block, zarr_block(array, start, stop, first, last))


def test_fetch_rows_mixes_every_kind_of_request_in_two_rounds(
    group_store, tmp_path, monkeypatch
):
    _, array = group_store
    other = filled_array(tmp_path / "other", 500)
    rounds = count_store_rounds(monkeypatch)
    channel = ChannelArray(array, 1)
    requests = [(channel, 3, 90), (array, 0, 200, 2, 4), (other, 10, 400)]
    fetches = fetch_rows(requests)
    assert len(rounds) == 2
    assert_same(
        read_rows(channel, 3, 90, fetches[0]), np.asarray(array[3:90, 1])
    )
    assert_same(
        read_columns(array, 0, 200, 2, 4, fetches[1]),
        zarr_block(array, 0, 200, 2, 4),
    )
    assert_same(
        read_rows(other, 10, 400, fetches[2]), zarr_rows(other, 10, 400)
    )


def test_fetch_rows_fills_a_channel_whose_shard_object_is_absent(tmp_path):
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    channel_shard_file(array, 1, 2).unlink()
    channels = [ChannelArray(array, k) for k in (1, 2)]
    requests = [(channel, 0, CHANNEL_ROWS) for channel in channels]
    for channel, fetch in zip(channels, fetch_rows(requests), strict=True):
        rows = read_rows(channel, 0, CHANNEL_ROWS, fetch)
        assert_same(rows, np.asarray(array[:, channel.column]))
    assert np.isnan(read_rows(channels[1], SHARD_ROWS, 2 * SHARD_ROWS)).all()


def test_fetch_rows_returns_nothing_for_a_channel_of_a_foreign_array(tmp_path):
    array = open_group(tmp_path / "gzip").create_array(
        name="raw",
        shape=(300, 3),
        chunks=(64, 1),
        shards=(256, 1),
        dtype=np.float32,
        compressors=GzipCodec(),
    )
    array[:] = random_values(300, np.float32, (3,))
    assert fetch_rows([(ChannelArray(array, 1), 0, 100)]) == [None]
    assert fetch_rows([(array, 0, 100, 0, 2)]) == [None]


def test_fetch_rows_rejects_a_channel_range_that_is_reversed(group_store):
    _, array = group_store
    with pytest.raises(ValueError, match="channel range"):
        fetch_rows([(array, 0, 10, 3, 1)])


def test_fetch_rows_rejects_a_request_of_four_items(group_store):
    _, array = group_store
    with pytest.raises(ValueError, match="got 4 items"):
        fetch_rows([(array, 0, 10, 3)])


def test_read_columns_rejects_a_fetch_of_other_channels(group_store):
    _, array = group_store
    (fetch,) = fetch_rows([(array, 0, 100, 0, 2)])
    with pytest.raises(ValueError, match=r"channels \[0, 2\).*\[1, 3\)"):
        read_columns(array, 0, 100, 1, 3, fetch)


def test_fetch_rows_names_the_array_and_shard_of_a_corrupt_channel_index(
    tmp_path,
):
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    path = channel_shard_file(array, 1, 3)
    data = bytearray(path.read_bytes())
    data[-10] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"shard 1/3 of array raw"):
        fetch_rows([(ChannelArray(array, 3), SHARD_ROWS, SHARD_ROWS + 10)])


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_cold_read_also_fetches_the_indexes_of_neighbor_shards(
    make_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", 2 * INDEX_BYTES)
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, 10, 20)
    assert sorted(store.reads) == [
        "raw/c/0",
        "raw/c/0",
        "raw/c/1",
        "raw/c/2",
    ]


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_a_read_of_a_prefetched_neighbor_fetches_only_its_data(
    make_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", INDEX_BYTES)
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, 10, 20)
    store.reset()
    rows = read_rows(array, SHARD_ROWS + 10, SHARD_ROWS + 20)
    assert store.reads == ["raw/c/1"]
    assert_same(rows, zarr_rows(array, SHARD_ROWS + 10, SHARD_ROWS + 20))


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_prefetch_takes_the_nearest_shards_first(
    make_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", 2 * INDEX_BYTES)
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, SHARD_ROWS + 10, SHARD_ROWS + 20)
    assert sorted(store.reads) == [
        "raw/c/0",
        "raw/c/1",
        "raw/c/1",
        "raw/c/2",
    ]


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_prefetch_takes_the_neighbors_on_both_sides_of_a_shard(
    make_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", 3 * INDEX_BYTES)
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, SHARD_ROWS + 10, SHARD_ROWS + 20)
    store.reset()
    read_rows(array, 10, 20)
    read_rows(array, 3 * SHARD_ROWS + 10, 3 * SHARD_ROWS + 20)
    assert store.reads == ["raw/c/0", "raw/c/3"]


@pytest.mark.parametrize("make_store", STORE_KINDS)
def test_prefetch_budget_of_less_than_an_index_fetches_no_neighbor(
    make_store, tmp_path, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", INDEX_BYTES - 1)
    store, array = counting_array(make_store, tmp_path)
    read_rows(array, 10, 20)
    assert store.reads == ["raw/c/0", "raw/c/0"]


def test_prefetch_neighbors_in_the_channel_grid_of_a_group(
    group_store, monkeypatch
):
    monkeypatch.setattr(zarr_io, "SHARD_INDEX_PREFETCH_BYTES", 2 * INDEX_BYTES)
    store, array = group_store
    channel = ChannelArray(array, 2)
    channel[10]
    keys = sorted({key for key, _ in store.calls})
    assert keys == ["raw/c/0/1", "raw/c/0/2", "raw/c/0/3"]


# read_into

READ_WORKER_COUNTS = [1, 4, 32]


def block_read(array, start, stop, first, last, select=None):
    """Return a BlockRead with one empty out for each channel that exists."""
    rows = max(0, min(stop, array.shape[0]) - start)
    last = min(last, array.shape[1])
    tail = array.shape[2:] if select is None else array.shape[2:-1]
    outs = [
        np.full((rows, *tail), np.nan, array.dtype)
        for _ in range(max(0, last - first))
    ]
    return BlockRead(array, start, stop, first, last, outs, select)


def expected_outs(array, read):
    """Return the zarr rows of each channel of a BlockRead."""
    block = zarr_block(
        array, read.start, read.stop, read.first_column, read.stop_column
    )
    parts = [block[:, number] for number in range(block.shape[1])]
    if read.select is not None:
        parts = [part[..., read.select] for part in parts]
    return parts


@pytest.mark.parametrize("workers", READ_WORKER_COUNTS)
@pytest.mark.parametrize("order", WRITE_ORDERS)
@pytest.mark.parametrize(("tail", "chunks", "shards"), CHANNEL_SHAPES)
def test_read_into_matches_zarr_on_edge_windows(
    tmp_path, tail, chunks, shards, order, workers
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path, tail, chunks, shards, compressor, order
    )
    reads = [
        block_read(array, start, stop, first, last)
        for start, stop in edge_windows(CHANNEL_ROWS)
        for first, last in column_windows(tail[0])
    ]
    read_into(reads, workers)
    for read in reads:
        for out, expected in zip(
            read.outs, expected_outs(array, read), strict=True
        ):
            assert_same(out, expected, f"{read.start} {read.stop}")


@pytest.mark.parametrize("workers", READ_WORKER_COUNTS)
def test_read_into_keeps_the_selected_index_of_a_trailing_axis(
    tmp_path, workers
):
    compressor = CHANNEL_CODECS[0].values[0]
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS, 2),
        (CHUNK_ROWS, 1, 2),
        (SHARD_ROWS, 1, 2),
        compressor,
        "lexicographic",
    )
    reads = [
        block_read(array, start, stop, 0, CHANNELS, select)
        for start, stop in edge_windows(CHANNEL_ROWS)
        for select in (0, 1)
    ]
    read_into(reads, workers)
    for read in reads:
        for out, expected in zip(
            read.outs, expected_outs(array, read), strict=True
        ):
            assert_same(out, expected)


def test_read_into_fills_a_strided_out(tmp_path):
    compressor = CHANNEL_CODECS[0].values[0]
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        compressor,
        "lexicographic",
    )
    wide = np.zeros((CHANNEL_ROWS, 3), array.dtype)
    read = BlockRead(
        array, 0, CHANNEL_ROWS, 1, 4, [wide[:, 0], wide[:, 1], wide[:, 2]]
    )
    read_into([read])
    assert_same(wide, zarr_block(array, 0, CHANNEL_ROWS, 1, 4))


def test_read_into_decodes_aligned_chunks_of_one_channel_without_scratch(
    tmp_path, monkeypatch
):
    compressor = CHANNEL_CODECS[0].values[0]
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        compressor,
        "lexicographic",
    )

    def forbidden(*_):
        raise AssertionError("a whole chunk went through scratch memory")

    monkeypatch.setattr(zarr_io, "_scratch", forbidden)
    rows = 2 * SHARD_ROWS
    block = np.zeros((CHANNELS, rows), array.dtype)
    read = BlockRead(array, 0, rows, 0, CHANNELS, list(block))
    read_into([read])
    assert_same(block.T, zarr_block(array, 0, rows, 0, CHANNELS))


@pytest.mark.parametrize("workers", READ_WORKER_COUNTS)
def test_read_into_fills_a_rows_block_with_one_copy_per_wide_chunk(
    tmp_path, workers
):
    compressor = CHANNEL_CODECS[0].values[0]
    array = channel_zarr_array(
        tmp_path,
        (6,),
        (CHUNK_ROWS, 2),
        (SHARD_ROWS, 6),
        compressor,
        "lexicographic",
    )
    rows = 2 * SHARD_ROWS
    block = np.full((6, rows), np.nan, array.dtype)
    separate = [np.full(rows, np.nan, array.dtype) for _ in range(6)]
    read = BlockRead(array, 0, rows, 0, 6, separate, None, block)
    read_into([read], workers)
    assert_same(block.T, zarr_block(array, 0, rows, 0, 6))
    assert all(np.isnan(out).all() for out in separate)


@pytest.mark.parametrize("workers", READ_WORKER_COUNTS)
def test_read_into_fills_a_rows_block_of_blosc_chunks_on_edge_windows(
    tmp_path, workers
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path,
        (6,),
        (CHUNK_ROWS, 2),
        (SHARD_ROWS, 6),
        compressor,
        "lexicographic",
    )
    reads, blocks = [], []
    for start, stop in edge_windows(CHANNEL_ROWS):
        rows = max(0, min(stop, CHANNEL_ROWS) - start)
        block = np.full((6, rows), np.nan, array.dtype)
        blocks.append(block)
        reads.append(
            BlockRead(array, start, stop, 0, 6, list(block), None, block)
        )
    read_into(reads, workers)
    for read, block in zip(reads, blocks, strict=True):
        assert_same(block.T, zarr_block(array, read.start, read.stop, 0, 6))


@pytest.mark.parametrize("columns", [1, 2])
def test_read_into_decodes_a_frame_that_the_fast_decoder_refuses(
    tmp_path, monkeypatch, columns
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path,
        (6,),
        (CHUNK_ROWS, columns),
        (SHARD_ROWS, 6),
        compressor,
        "lexicographic",
    )
    monkeypatch.setattr(zarr_io, "decode_blosc_frame", lambda *_: False)
    block = np.full((6, CHANNEL_ROWS), np.nan, array.dtype)
    read = BlockRead(array, 0, CHANNEL_ROWS, 0, 6, list(block), None, block)
    read_into([read])
    assert_same(block.T, zarr_block(array, 0, CHANNEL_ROWS, 0, 6))


@pytest.mark.parametrize("columns", [1, 2])
def test_read_into_names_the_array_and_shard_of_a_cut_short_blosc_frame(
    tmp_path, columns
):
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path,
        (6,),
        (CHUNK_ROWS, columns),
        (SHARD_ROWS, 6),
        compressor,
        "lexicographic",
    )

    def edit(table):
        table[2, 1] -= 3

    rewrite_index(array, (1, 0), edit)
    block = np.full((6, CHANNEL_ROWS), np.nan, array.dtype)
    read = BlockRead(array, 0, CHANNEL_ROWS, 0, 6, list(block), None, block)
    with pytest.raises(ValueError, match="shard 1/0 of array raw"):
        read_into([read])


@pytest.mark.filterwarnings("ignore:invalid value encountered in cast")
def test_read_into_converts_into_an_out_of_another_dtype(tmp_path):
    dtype = np.float64
    compressor = CHANNEL_CODECS[1].values[0]
    array = channel_zarr_array(
        tmp_path,
        (3,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        compressor,
        "lexicographic",
    )
    block = np.full((3, CHANNEL_ROWS), np.nan, dtype)
    read_into([BlockRead(array, 0, CHANNEL_ROWS, 0, 3, list(block))])
    expected = zarr_block(array, 0, CHANNEL_ROWS, 0, 3).astype(dtype)
    assert_same(block.T, expected)


def test_read_into_fills_the_chunks_of_an_absent_shard(group_store):
    store, array = group_store
    path = store._store.root / "raw" / "c" / "1" / "2"
    path.unlink()
    read = block_read(array, 0, CHANNEL_ROWS, 1, 4)
    read_into([read])
    assert np.isnan(read.outs[1][SHARD_ROWS : 2 * SHARD_ROWS]).all()
    assert not np.isnan(read.outs[0][SHARD_ROWS : 2 * SHARD_ROWS]).any()


def test_read_into_reads_an_array_of_one_channel_with_whole_row_chunks(
    tmp_path,
):
    array = filled_array(tmp_path, 1000, trailing=(1,))
    read = block_read(array, 10, 700, 0, 1)
    read_into([read])
    assert_same(read.outs[0], zarr_rows(array, 10, 700)[:, 0])
    assert read_layout(array).channel_axis is False


def test_read_into_reads_channels_of_an_array_with_whole_row_chunks(tmp_path):
    array = filled_array(tmp_path, 1000, trailing=(3,))
    reads = [
        block_read(array, 10, 700, 1, 3),
        block_read(array, 0, 1000, 0, 5),
    ]
    read_into(reads)
    for read in reads:
        for out, expected in zip(
            read.outs, expected_outs(array, read), strict=True
        ):
            assert_same(out, expected)


def test_read_into_reads_an_array_that_has_no_layout_through_zarr(tmp_path):
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        GzipCodec(level=1),
        "lexicographic",
    )
    assert read_layout(array) is None
    read = block_read(array, 30, 500, 1, 3)
    read_into([read])
    for out, expected in zip(
        read.outs, expected_outs(array, read), strict=True
    ):
        assert_same(out, expected)


def test_read_into_reads_several_arrays_in_one_call(tmp_path):
    first = channel_zarr_array(
        tmp_path / "first",
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    second = channel_zarr_array(
        tmp_path / "second",
        (CHANNELS,),
        (CHUNK_ROWS, 2),
        (SHARD_ROWS, 6),
        CHANNEL_CODECS[1].values[0],
        "lexicographic",
    )
    reads = [
        block_read(first, 0, 500, 0, 2),
        block_read(second, 100, 600, 1, 5),
    ]
    read_into(reads, 4)
    for read, array in zip(reads, (first, second), strict=True):
        for out, expected in zip(
            read.outs, expected_outs(array, read), strict=True
        ):
            assert_same(out, expected)


def test_read_into_rejects_outs_that_do_not_fit(group_store):
    _, array = group_store
    read = BlockRead(array, 0, 100, 0, 2, [np.empty(100, array.dtype)])
    with pytest.raises(ValueError, match="needs 2 outs of 100 rows"):
        read_into([read])
    short = BlockRead(array, 0, 100, 0, 1, [np.empty(99, array.dtype)])
    with pytest.raises(ValueError, match="needs 1 outs of 100 rows"):
        read_into([short])


@pytest.mark.parametrize("workers", [0, -1])
def test_read_into_rejects_fewer_than_one_worker(group_store, workers):
    with pytest.raises(ValueError, match="max_workers must be at least 1"):
        read_into([], workers)


def test_read_into_names_the_shard_of_a_corrupt_index(tmp_path):
    array = channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (CHUNK_ROWS, 1),
        (SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )
    path = tmp_path / "bundle" / "raw" / "c" / "1" / "0"
    data = bytearray(path.read_bytes())
    data[-10] ^= 1
    path.write_bytes(bytes(data))
    read = block_read(array, 0, CHANNEL_ROWS, 0, 1)
    with pytest.raises(ValueError, match=r"shard 1/0 of array raw"):
        read_into([read], 4)


def _record_decode_threads(monkeypatch):
    threads = []
    real = zarr_io._decode_batch

    def recording(batch, placements, *rest):
        threads.append(threading.get_ident())
        return real(batch, placements, *rest)

    monkeypatch.setattr(zarr_io, "_decode_batch", recording)
    return threads


def test_read_into_decodes_a_read_of_many_ranges_on_the_pool(
    group_store, monkeypatch
):
    _, array = group_store
    threads = _record_decode_threads(monkeypatch)
    read = block_read(array, 0, CHANNEL_ROWS, 0, CHANNELS)
    read_into([read], 4)
    assert len(threads) > 1
    assert threading.get_ident() not in threads
    for out, expected in zip(
        read.outs, expected_outs(array, read), strict=True
    ):
        assert_same(out, expected)


def test_read_into_with_one_worker_decodes_on_the_calling_thread(
    group_store, monkeypatch
):
    _, array = group_store
    threads = _record_decode_threads(monkeypatch)
    read_into([block_read(array, 0, CHANNEL_ROWS, 0, CHANNELS)], 1)
    assert threads
    assert set(threads) == {threading.get_ident()}


def test_read_rows_of_one_range_decodes_on_the_calling_thread(
    tmp_path, monkeypatch
):
    array = filled_array(tmp_path, 1000)
    threads = _record_decode_threads(monkeypatch)
    read_rows(array, 10, 20)
    assert set(threads) == {threading.get_ident()}


# decoding the chunks of one range together

WIDE_CHUNK_ROWS = 16
WIDE_SHARD_ROWS = 512


def wide_array(tmp_path):
    """Return an array whose shard holds 32 chunks, in a local store."""
    array = sharded_array(
        tmp_path,
        (1000,),
        np.float32,
        chunks=(WIDE_CHUNK_ROWS,),
        shards=(WIDE_SHARD_ROWS,),
    )
    array[:] = random_values(1000, np.float32, seed=5)
    return array


def record_place_range(monkeypatch):
    """Return the thread and the chunk count of each place_range call."""
    calls = []
    real = zarr_io._Placement.place_range

    def recording(self, run, byte_range, data, offset, part=slice(None)):
        calls.append((threading.get_ident(), byte_range.offsets[part].size))
        return real(self, run, byte_range, data, offset, part)

    monkeypatch.setattr(zarr_io._Placement, "place_range", recording)
    return calls


def test_a_read_of_one_range_of_many_chunks_decodes_together(
    tmp_path, monkeypatch
):
    array = wide_array(tmp_path)
    read_rows(array, 0, 10)
    calls = record_place_range(monkeypatch)
    rows = read_rows(array, 0, 400)
    assert_same(rows, zarr_rows(array, 0, 400))
    assert len(calls) == zarr_io.SPLIT_DECODE_GROUPS
    assert sum(count for _, count in calls) == 25
    assert len({thread for thread, _ in calls}) > 1
    assert threading.get_ident() in {thread for thread, _ in calls}


def test_a_read_of_one_range_of_few_chunks_decodes_in_one_call(
    tmp_path, monkeypatch
):
    array = wide_array(tmp_path)
    read_rows(array, 0, 10)
    calls = record_place_range(monkeypatch)
    rows = read_rows(array, 0, 7 * WIDE_CHUNK_ROWS)
    assert_same(rows, zarr_rows(array, 0, 7 * WIDE_CHUNK_ROWS))
    assert calls == [(threading.get_ident(), 7)]


def wide_channels(tmp_path):
    """Return an array with a channel axis whose shard holds 32 chunks."""
    return channel_zarr_array(
        tmp_path,
        (CHANNELS,),
        (WIDE_CHUNK_ROWS, 1),
        (WIDE_SHARD_ROWS, 1),
        CHANNEL_CODECS[0].values[0],
        "lexicographic",
    )


@pytest.mark.parametrize(
    ("workers", "calls_made"), [(1, 1), (2, 2), (4, 4), (32, 4)]
)
def test_read_into_splits_the_chunks_of_a_lone_range_by_workers(
    tmp_path, monkeypatch, workers, calls_made
):
    array = wide_channels(tmp_path)
    read_rows(ChannelArray(array, 0), 0, 10)
    calls = record_place_range(monkeypatch)
    read = block_read(array, 0, WIDE_SHARD_ROWS, 0, 1)
    read_into([read], workers)
    assert len(calls) == calls_made
    assert sum(count for _, count in calls) == 32
    for out, expected in zip(
        read.outs, expected_outs(array, read), strict=True
    ):
        assert_same(out, expected)
    if workers == 1:
        assert {thread for thread, _ in calls} == {threading.get_ident()}


def test_the_split_decode_of_a_cold_whole_shard_matches_zarr(tmp_path):
    array = wide_array(tmp_path)
    rows = read_rows(array, 0, WIDE_SHARD_ROWS)
    assert_same(rows, zarr_rows(array, 0, WIDE_SHARD_ROWS))


def test_a_corrupt_chunk_in_a_split_decode_names_the_array_and_shard(tmp_path):
    array = wide_array(tmp_path)
    read_rows(array, 0, 10)
    path = shard_file(array, 0)
    data = bytearray(path.read_bytes())
    table = np.frombuffer(bytes(data[-(16 * 32 + 4) : -4]), dtype="<u8")
    last = int(table.reshape(-1, 2)[31, 0])
    data[last : last + 4] = b"\xff\xff\xff\xff"
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match=r"shard 0 of array raw"):
        read_rows(array, 0, WIDE_SHARD_ROWS)
