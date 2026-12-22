"""Ordered consumption with independent completion-driven bounded dispatch."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from threading import Condition, Thread
from pathlib import Path
import logging
import multiprocessing as mp
import time
import pyarrow.parquet as pq

log = logging.getLogger(__name__)


def positive_setting(args, name, default, integer=True):
    value = args.get_config("Parallel", name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 or value == float("inf") or value != value:
        raise ValueError(f"Parallel.{name} must be finite and positive")
    if integer and int(value) != value:
        raise ValueError(f"Parallel.{name} must be an integer")
    return int(value) if integer else float(value)


def settings(args):
    return dict(task_rows=positive_setting(args, "task_rows", 4096),
                write_processes=positive_setting(args, "write_processes", 8),
                staging_bytes=int(positive_setting(args, "max_staging_gb", 32., False)*1024**3),
                estimated_bytes_per_row=positive_setting(args, "estimated_staging_bytes_per_row", 32768))


def split_tasks(source_tasks, target_rows):
    """Bundle complete row groups; preserve absolute source row IDs and ordering.

    A max_rows limit may cut the final row group, just as in the original reader.
    No row group is decoded by two tasks; unusually large groups remain indivisible.
    """
    result = []
    for source_id, name, limit in source_tasks:
        pf = pq.ParquetFile(name)
        offset, start, rows, groups = 0, 0, 0, []
        for group in range(pf.num_row_groups):
            if offset == limit:
                break
            available = min(pf.metadata.row_group(group).num_rows, limit-offset)
            if available <= 0:
                continue
            groups.append(group)
            rows += available
            offset += available
            if rows >= target_rows or offset == limit:
                result.append(dict(idx=len(result), source_id=source_id, name=name,
                                   start=start, limit=rows, row_groups=groups))
                start, rows, groups = offset, 0, []
        if offset != limit:
            raise ValueError("Source row count changed during task planning")
    return result


class OrderedStagePool:
    """Feeder runs while the consumer merges/waits for writer processes.

    Running + ready + currently consumed tasks are all bounded by max_in_flight.
    Disk budget reserves an estimated size for running tasks and measures completed
    files. An indivisible oversized task may run alone; actual data can exceed its
    estimate, at which point further dispatch pauses until consumption catches up.
    """
    def __init__(self, tasks, work, workers, max_in_flight, budget, bytes_per_row, interval=5., pool_factory=None):
        self.tasks, self.work = tasks, work
        self.workers = workers
        self.max_in_flight, self.budget, self.bytes_per_row = max_in_flight, budget, bytes_per_row
        self.interval, self.condition = interval, Condition()
        self.active, self.ready, self.reserved = {}, {}, {}
        self.next_task, self.error, self.stop = 0, None, False
        self.metrics = dict(tasks=len(tasks), completed_tasks=0, peak_active_tasks=0,
                            peak_ready_tasks=0, peak_reserved_bytes=0, max_task_seconds=0., worker_pids=set())
        self.pool_factory = pool_factory
        self.thread = None

    def __enter__(self):
        self.pool = (self.pool_factory() if self.pool_factory else ProcessPoolExecutor(
            max_workers=min(self.max_in_flight, len(self.tasks), self.workers), mp_context=mp.get_context("spawn")))
        self.thread = Thread(target=self._feed, name="rawsupport-dispatch", daemon=False)
        self.thread.start()
        return self

    def _feed(self):
        last = time.monotonic()
        try:
            while True:
                with self.condition:
                    if self.stop:
                        return
                    while self.next_task < len(self.tasks) and len(self.reserved) < self.max_in_flight:
                        task = self.tasks[self.next_task]
                        estimate = task["limit"] * self.bytes_per_row
                        if self.reserved and sum(self.reserved.values()) + estimate > self.budget:
                            break
                        idx = self.next_task
                        future = self.pool.submit(self.work, task)
                        self.active[future] = idx
                        self.reserved[idx] = estimate
                        self.next_task += 1
                    self.metrics["peak_active_tasks"] = max(self.metrics["peak_active_tasks"], len(self.active))
                    self.metrics["peak_ready_tasks"] = max(self.metrics["peak_ready_tasks"], len(self.ready))
                    self.metrics["peak_reserved_bytes"] = max(self.metrics["peak_reserved_bytes"], sum(self.reserved.values()))
                    active = list(self.active)
                    if not active and self.next_task == len(self.tasks):
                        return
                if active:
                    done, _ = wait(active, timeout=.2, return_when=FIRST_COMPLETED)
                    for future in done:
                        value = future.result()
                        filename, stat = value
                        with self.condition:
                            idx = self.active.pop(future)
                            self.ready[idx] = value
                            self.reserved[idx] = Path(filename).stat().st_size
                            self.metrics["completed_tasks"] += 1
                            self.metrics["max_task_seconds"] = max(self.metrics["max_task_seconds"], stat.get("seconds", 0.))
                            if "worker_pid" in stat:
                                self.metrics["worker_pids"].add(stat["worker_pid"])
                            self.condition.notify_all()
                else:
                    with self.condition:
                        self.condition.wait(.2)
                if time.monotonic()-last >= self.interval:
                    with self.condition:
                        log.info("Stage completed=%d/%d submitted=%d active=%d ready=%d reserved=%.2f GiB",
                                 self.metrics["completed_tasks"], len(self.tasks), self.next_task,
                                 len(self.active), len(self.ready), sum(self.reserved.values())/1024**3)
                    last = time.monotonic()
        except BaseException as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def get(self, idx):
        with self.condition:
            while idx not in self.ready:
                if self.error is not None:
                    raise self.error
                self.condition.wait(.2)
            if self.error is not None:
                raise self.error
            return self.ready.pop(idx)

    def release(self, idx):
        with self.condition:
            self.reserved.pop(idx)
            self.condition.notify_all()

    def __exit__(self, typ, value, traceback):
        with self.condition:
            self.stop = True
            self.condition.notify_all()
        self.thread.join()
        self.pool.shutdown(wait=True, cancel_futures=typ is not None)
        self.metrics["worker_pids"] = sorted(self.metrics["worker_pids"])
        if typ is None and self.error is not None:
            raise self.error
