"""A shared thread pool that runs the fetch and decode tasks of reads."""

import threading
from collections.abc import Callable, Sequence
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ThreadPoolExecutor,
    wait,
)

from timeseries_zarr.constants import READ_WORKERS

_lock = threading.Lock()
_pool: ThreadPoolExecutor | None = None


def read_pool() -> ThreadPoolExecutor:
    """Return the pool of READ_WORKERS threads, creating it on first use."""
    global _pool  # noqa: PLW0603
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(
                READ_WORKERS, thread_name_prefix="tsz-read"
            )
        return _pool


def run_tasks(tasks: Sequence[Callable[[], None]], workers: int) -> None:
    """Run the tasks, with at most workers of them in flight at once.

    One task, and any number of tasks with a single worker, run on the calling
    thread in order. Otherwise the tasks run on the shared pool and the
    calling thread waits. The call returns after every started task ends.

    Args:
        tasks: The tasks to run.
        workers: The most tasks to run at once. The pool size caps it.

    Raises:
        Exception: The exception of the first task in order that raises one.
            Tasks that have not started by then do not run.
    """
    limit = min(workers, READ_WORKERS)
    if len(tasks) <= 1 or limit <= 1:
        for task in tasks:
            task()
        return
    pool = read_pool()
    futures: list[Future[None]] = []
    pending: set[Future[None]] = set()
    failed = False
    for task in tasks:
        done = {future for future in pending if future.done()}
        while len(pending) - len(done) >= limit:
            wait(pending - done, return_when=FIRST_COMPLETED)
            done = {future for future in pending if future.done()}
        pending -= done
        failed = failed or any(future.exception() for future in done)
        if failed:
            break
        future = pool.submit(task)
        futures.append(future)
        pending.add(future)
    wait(pending)
    # Tasks start in order, so every task before a failed one has run. The
    # first failure in task order does not depend on the timing of the pool.
    for future in futures:
        error = future.exception()
        if error is not None:
            raise error
