import threading
import time

import pytest

from timeseries_zarr.constants import READ_WORKERS
from timeseries_zarr.read_pool import read_pool as get_pool
from timeseries_zarr.read_pool import run_tasks, run_together


def test_the_pool_has_read_workers_threads_and_is_made_once():
    pool = get_pool()
    assert pool._max_workers == READ_WORKERS
    assert get_pool() is pool


def test_one_task_runs_on_the_calling_thread():
    threads = []
    run_tasks([lambda: threads.append(threading.get_ident())], 8)
    assert threads == [threading.get_ident()]


def test_a_single_worker_runs_every_task_in_order_on_the_calling_thread():
    seen = []
    tasks = [
        lambda number=number: seen.append((number, threading.get_ident()))
        for number in range(5)
    ]
    run_tasks(tasks, 1)
    assert seen == [(number, threading.get_ident()) for number in range(5)]


def test_several_workers_run_the_tasks_on_the_pool():
    threads = set()
    lock = threading.Lock()

    def task():
        with lock:
            threads.add(threading.get_ident())
        time.sleep(0.01)

    run_tasks([task] * 8, 4)
    assert threading.get_ident() not in threads
    assert len(threads) > 1


@pytest.mark.parametrize("workers", [2, 3])
def test_no_more_tasks_run_at_once_than_workers(workers):
    state = {"now": 0, "most": 0}
    lock = threading.Lock()

    def task():
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.01)
        with lock:
            state["now"] -= 1

    run_tasks([task] * 12, workers)
    assert state["most"] == workers


def test_workers_above_the_pool_size_run_no_more_than_the_pool_holds():
    state = {"now": 0, "most": 0}
    lock = threading.Lock()

    def task():
        with lock:
            state["now"] += 1
            state["most"] = max(state["most"], state["now"])
        time.sleep(0.005)
        with lock:
            state["now"] -= 1

    run_tasks([task] * (3 * READ_WORKERS), 10 * READ_WORKERS)
    assert state["most"] <= READ_WORKERS


def test_the_first_failure_in_task_order_is_raised():
    def failing(number):
        def task():
            time.sleep(0.05 if number == 1 else 0)
            raise RuntimeError(f"task {number}")

        return task

    tasks = [lambda: None, failing(1), failing(2), failing(3)]
    with pytest.raises(RuntimeError, match="task 1"):
        run_tasks(tasks, 4)


def test_tasks_after_a_failure_do_not_start():
    started = []

    def fail():
        raise RuntimeError("stop")

    def later(number):
        return lambda: started.append(number)

    tasks = [fail, *(later(number) for number in range(200))]
    with pytest.raises(RuntimeError, match="stop"):
        run_tasks(tasks, 2)
    assert len(started) < 200


def test_the_call_returns_after_every_started_task_ends():
    finished = []

    def slow():
        time.sleep(0.05)
        finished.append(True)

    def fail():
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        run_tasks([slow, fail], 2)
    assert finished == [True]


def test_no_tasks_run_nothing():
    run_tasks([], 4)


def test_run_together_runs_one_task_here_and_the_rest_on_the_pool():
    threads = []
    lock = threading.Lock()

    def task():
        with lock:
            threads.append(threading.get_ident())
        time.sleep(0.01)

    run_together([task] * 4)
    assert threads.count(threading.get_ident()) == 1
    assert len(threads) == 4


def test_run_together_of_one_task_runs_it_here():
    threads = []
    run_together([lambda: threads.append(threading.get_ident())])
    assert threads == [threading.get_ident()]


def test_run_together_raises_the_first_failure_in_task_order_after_all_end():
    finished = []

    def slow():
        time.sleep(0.05)
        finished.append(True)

    def failing(name):
        def task():
            raise RuntimeError(name)

        return task

    with pytest.raises(RuntimeError, match="first"):
        run_together([failing("first"), slow, failing("last")])
    assert finished == [True]
    with pytest.raises(RuntimeError, match="second"):
        run_together([slow, failing("second"), failing("third")])
