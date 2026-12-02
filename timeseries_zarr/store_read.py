"""Fetch byte ranges of store objects, one store call for each store."""

import asyncio
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
from zarr.abc.store import RangeByteRequest, Store, SuffixByteRequest
from zarr.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.storage import FsspecStore, LocalStore, StorePath

if TYPE_CHECKING:
    from fsspec.spec import AbstractFileSystem

type ByteRequest = RangeByteRequest | SuffixByteRequest | None
type ObjectRequest = tuple[StorePath, ByteRequest]
type Fetched = npt.NDArray[np.uint8] | None | Exception

_MISSING_FILE = (FileNotFoundError, IsADirectoryError, NotADirectoryError)


def get_objects(requests: Sequence[ObjectRequest]) -> list[Fetched]:
    """Fetch the bytes of each request, with one call for each store.

    A request names an object and a byte range, or the whole object when the
    range is None. An FsspecStore over a filesystem with a synchronous
    implementation, or over one that runs blocking calls on its own loop,
    reads through that filesystem in the calling thread. One over a filesystem
    made with asynchronous=True makes one call on the zarr event loop.
    A LocalStore reads with os.pread in the calling thread. Any other store
    gets every request in one gather.

    Args:
        requests: The object path and byte range of each read.

    Returns:
        One entry per request. The entry is the bytes, None for an object that
        is absent, or the exception that the read raised. The call raises
        only for a failure of the store call itself.
    """
    results: list[Fetched] = [None] * len(requests)
    by_store: dict[int, list[int]] = {}
    for position, (path, _) in enumerate(requests):
        by_store.setdefault(id(path.store), []).append(position)
    for positions in by_store.values():
        store = requests[positions[0]][0].store
        found = _get_from_store(store, [requests[p] for p in positions])
        for position, value in zip(positions, found, strict=True):
            results[position] = value
    return results


def _get_from_store(
    store: Store, requests: Sequence[ObjectRequest]
) -> list[Fetched]:
    """Fetch the requests of one store in the way that suits its type."""
    if isinstance(store, FsspecStore):
        return _get_fsspec(store, requests)
    if isinstance(store, LocalStore) and hasattr(os, "pread"):
        return [
            _pread(store, path, byte_range) for path, byte_range in requests
        ]
    return sync(_gather(requests))


def _bounds(byte_request: ByteRequest) -> tuple[int | None, int | None]:
    """Return the start and end that fsspec takes for a byte request.

    A negative start counts from the end of the object.
    """
    match byte_request:
        case None:
            return None, None
        case RangeByteRequest(start, end):
            return start, end
        case SuffixByteRequest(suffix):
            return -suffix, None
        case _:
            raise ValueError(f"unexpected byte range {byte_request}")


def _get_fsspec(
    store: FsspecStore, requests: Sequence[ObjectRequest]
) -> list[Fetched]:
    """Fetch the requests of an FsspecStore in one call to its filesystem."""
    root = store.path.rstrip("/")
    paths = [
        (f"{root}/{path.path}" if root else path.path).rstrip("/")
        for path, _ in requests
    ]
    bounds = [_bounds(byte_range) for _, byte_range in requests]
    starts = [start for start, _ in bounds]
    ends = [end for _, end in bounds]
    synchronous = _blocking_filesystem(store)
    values: list[object]
    if synchronous is None:
        values = sync(store.fs._cat_ranges(paths, starts, ends))  # noqa: SLF001
    elif len(paths) == 1:
        try:
            values = [synchronous.cat_file(paths[0], starts[0], ends[0])]
        except Exception as error:  # noqa: BLE001
            values = [error]
    else:
        values = synchronous.cat_ranges(paths, starts, ends, on_error="return")
    return [_fsspec_value(store, value) for value in values]


def _blocking_filesystem(
    store: FsspecStore,
) -> "AbstractFileSystem | None":
    """Return the filesystem object whose blocking calls read for the store.

    That is the synchronous filesystem under a wrapper, or a filesystem that
    runs its blocking calls on a loop of its own. Both read in one hop from the
    calling thread. A filesystem made with asynchronous=True has no loop of its
    own, so this returns None and the read runs on the zarr loop.
    """
    wrapped = getattr(store.fs, "sync_fs", None)
    if wrapped is not None:
        return wrapped
    return None if store.fs.asynchronous else store.fs


def _fsspec_value(store: FsspecStore, value: object) -> Fetched:
    """Return the bytes of one fsspec result, or None for a missing object."""
    if isinstance(value, Exception):
        if isinstance(value, store.allowed_exceptions):
            return None
        # The empty range of an object that S3 cannot satisfy.
        if isinstance(value, OSError) and "not satisfiable" in str(value):
            return np.empty(0, np.uint8)
        return value
    return np.frombuffer(cast(bytes, value), dtype=np.uint8)


def _pread(
    store: LocalStore, path: StorePath, byte_request: ByteRequest
) -> Fetched:
    """Read one object or range of a local store."""
    target = store.root / path.path
    try:
        descriptor = os.open(target, os.O_RDONLY)
    except _MISSING_FILE:
        return None
    except OSError as error:
        return error
    try:
        size = os.fstat(descriptor).st_size
        match byte_request:
            case None:
                start, stop = 0, size
            case RangeByteRequest(first, last):
                start, stop = first, last
            case SuffixByteRequest(suffix):
                start, stop = max(0, size - suffix), size
            case _:
                raise ValueError(f"unexpected byte range {byte_request}")
        parts: list[bytes] = []
        wanted = stop - start
        while wanted > 0:
            part = os.pread(descriptor, wanted, start)
            if not part:
                break
            parts.append(part)
            start += len(part)
            wanted -= len(part)
        return np.frombuffer(b"".join(parts), dtype=np.uint8)
    except _MISSING_FILE:
        return None
    except OSError as error:
        return error
    finally:
        os.close(descriptor)


async def _gather(requests: Sequence[ObjectRequest]) -> list[Fetched]:
    """Fetch the requests together through the get of their stores."""
    prototype = default_buffer_prototype()
    buffers = await asyncio.gather(
        *(path.get(prototype, byte_range) for path, byte_range in requests),
        return_exceptions=True,
    )
    results: list[Fetched] = []
    for value in buffers:
        if isinstance(value, BaseException) and not isinstance(
            value, Exception
        ):
            raise value
        results.append(
            None
            if value is None
            else value
            if isinstance(value, Exception)
            else value.as_numpy_array()
        )
    return results
