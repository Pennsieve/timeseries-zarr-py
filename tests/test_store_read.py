import asyncio

import numpy as np
import pytest
from zarr.abc.store import RangeByteRequest, SuffixByteRequest
from zarr.buffer import default_buffer_prototype
from zarr.errors import ZarrUserWarning
from zarr.storage import FsspecStore, LocalStore, MemoryStore, StorePath

from timeseries_zarr.store_read import get_objects

fsspec = pytest.importorskip("fsspec")

from fsspec.asyn import AsyncFileSystem  # noqa: E402
from fsspec.implementations.asyn_wrapper import (  # noqa: E402
    AsyncFileSystemWrapper,
)
from fsspec.implementations.local import LocalFileSystem  # noqa: E402

DATA = bytes(range(256)) * 4


class _CountingFileSystem(LocalFileSystem):
    """Record the top-level calls that read bytes."""

    cachable = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = []
        self._inside = False

    def cat_file(self, path, start=None, end=None, **kwargs):
        if not self._inside:
            self.calls.append(("cat_file", 1))
        return super().cat_file(path, start, end, **kwargs)

    def cat_ranges(self, paths, starts, ends, *args, **kwargs):
        self.calls.append(("cat_ranges", len(paths)))
        self._inside = True
        try:
            return super().cat_ranges(paths, starts, ends, *args, **kwargs)
        finally:
            self._inside = False


class _LoopFileSystem(AsyncFileSystem):
    """Read local files on a loop of its own, with no sync_fs attribute."""

    cachable = False

    def __init__(self):
        super().__init__(asynchronous=False)
        self.calls = []

    async def _cat_file(self, path, start=None, end=None, **kwargs):
        self.calls.append(("cat_file", 1))
        return LocalFileSystem().cat_file(path, start, end)

    async def _cat_ranges(self, paths, starts, ends, **kwargs):
        self.calls.append(("cat_ranges", len(paths)))
        self.loops.append(asyncio.get_running_loop())
        return [
            LocalFileSystem().cat_file(path, start, end)
            for path, start, end in zip(paths, starts, ends, strict=True)
        ]


def _loop_store(directory):
    filesystem = _LoopFileSystem()
    filesystem.loops = []
    with pytest.warns(ZarrUserWarning):
        return FsspecStore(filesystem, path=str(directory), read_only=True)


def _local(directory):
    return LocalStore(directory, read_only=True)


def _memory(directory):
    store = MemoryStore(read_only=False)
    buffer = default_buffer_prototype().buffer
    for file in directory.rglob("*"):
        if file.is_file():
            name = file.relative_to(directory).as_posix()
            store._store_dict[name] = buffer.from_bytes(file.read_bytes())
    return store


def _synchronous(directory):
    filesystem = _CountingFileSystem()
    wrapper = AsyncFileSystemWrapper(filesystem, asynchronous=True)
    return FsspecStore(wrapper, path=str(directory), read_only=True)


STORES = [
    pytest.param(_local, id="local"),
    pytest.param(_memory, id="memory"),
    pytest.param(_synchronous, id="synchronous-fsspec"),
]


@pytest.fixture
def directory(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "object").write_bytes(DATA)
    (tmp_path / "a" / "other").write_bytes(DATA[::-1])
    return tmp_path


def _bytes(value):
    return None if value is None else value.tobytes()


@pytest.mark.parametrize("make_store", STORES)
def test_get_objects_reads_a_whole_object_a_range_and_a_suffix(
    make_store, directory
):
    store = make_store(directory)
    requests = [
        (StorePath(store, "a/object"), None),
        (StorePath(store, "a/object"), RangeByteRequest(10, 30)),
        (StorePath(store, "a/other"), SuffixByteRequest(7)),
    ]
    found = [_bytes(value) for value in get_objects(requests)]
    assert found == [DATA, DATA[10:30], DATA[::-1][-7:]]


@pytest.mark.parametrize("make_store", STORES)
def test_get_objects_returns_none_for_an_absent_object(make_store, directory):
    store = make_store(directory)
    requests = [
        (StorePath(store, "a/absent"), RangeByteRequest(0, 4)),
        (StorePath(store, "a/object"), RangeByteRequest(0, 4)),
        (StorePath(store, "b/object"), SuffixByteRequest(4)),
    ]
    found = [_bytes(value) for value in get_objects(requests)]
    assert found == [None, DATA[:4], None]


@pytest.mark.parametrize("make_store", STORES)
def test_get_objects_returns_none_for_a_directory(make_store, directory):
    store = make_store(directory)
    found = get_objects([(StorePath(store, "a"), None)])
    assert found == [None]


@pytest.mark.parametrize("make_store", STORES)
def test_get_objects_of_no_request_returns_nothing(make_store, directory):
    assert get_objects([]) == []


def test_get_objects_keeps_the_order_across_stores(directory):
    first, second = _local(directory), _memory(directory)
    requests = [
        (StorePath(first, "a/object"), RangeByteRequest(0, 2)),
        (StorePath(second, "a/object"), RangeByteRequest(2, 4)),
        (StorePath(first, "a/other"), RangeByteRequest(4, 6)),
    ]
    found = [_bytes(value) for value in get_objects(requests)]
    assert found == [DATA[0:2], DATA[2:4], DATA[::-1][4:6]]


def test_a_local_store_reads_without_the_store_get(directory, monkeypatch):
    store = _local(directory)

    async def refuse(*args, **kwargs):
        raise AssertionError("get called")

    monkeypatch.setattr(store, "get", refuse)
    found = get_objects([(StorePath(store, "a/object"), None)])
    assert _bytes(found[0]) == DATA


def test_a_synchronous_filesystem_reads_one_request_with_cat_file(directory):
    store = _synchronous(directory)
    get_objects([(StorePath(store, "a/object"), RangeByteRequest(0, 8))])
    assert store.fs.sync_fs.calls == [("cat_file", 1)]


def test_a_synchronous_filesystem_reads_many_requests_in_one_call(directory):
    store = _synchronous(directory)
    get_objects(
        [
            (StorePath(store, "a/object"), RangeByteRequest(0, 8)),
            (StorePath(store, "a/other"), SuffixByteRequest(8)),
            (StorePath(store, "a/object"), None),
        ]
    )
    assert store.fs.sync_fs.calls == [("cat_ranges", 3)]


def test_a_loop_filesystem_without_sync_fs_reads_on_its_own_loop(directory):
    store = _loop_store(directory)
    assert not hasattr(store.fs, "sync_fs")
    found = get_objects(
        [
            (StorePath(store, "a/object"), RangeByteRequest(0, 8)),
            (StorePath(store, "a/other"), SuffixByteRequest(8)),
        ]
    )
    assert [_bytes(value) for value in found] == [DATA[:8], DATA[::-1][-8:]]
    assert store.fs.calls == [("cat_ranges", 2)]
    assert store.fs.loops == [store.fs.loop]


def test_a_loop_filesystem_reads_one_request_in_one_call(directory):
    store = _loop_store(directory)
    [found] = get_objects([(StorePath(store, "a/object"), None)])
    assert _bytes(found) == DATA
    assert store.fs.calls == [("cat_file", 1)]


def test_a_failed_read_comes_back_as_an_exception(directory, monkeypatch):
    store = _local(directory)

    def fail(*args, **kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr("os.open", fail)
    [found] = get_objects([(StorePath(store, "a/object"), None)])
    assert isinstance(found, PermissionError)


def test_the_bytes_of_a_range_past_the_end_are_cut_at_the_end(directory):
    store = _local(directory)
    [found] = get_objects(
        [(StorePath(store, "a/object"), RangeByteRequest(len(DATA) - 2, 5000))]
    )
    assert _bytes(found) == DATA[-2:]
    assert isinstance(found, np.ndarray)
