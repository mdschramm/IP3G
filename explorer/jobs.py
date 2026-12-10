"""Background jobs: one GPU worker thread and one CPU worker thread.

Generation runs on a single dedicated thread because the model and TensorFlow's
global RNG state are shared — two samplers interleaving would make seeded
results depend on scheduling. t-SNE and other CPU work get their own thread so
a long embedding never queues behind a generation (or the reverse).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
import traceback


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, job_id, kind, params):
        self.id = job_id
        self.kind = kind
        self.params = params
        self.status = "queued"        # queued | running | done | error | cancelled
        self.progress = 0.0
        self.message = ""
        self.result = None
        self.error = None
        self.created = time.time()
        self.started = None
        self.finished = None
        self._cancel = threading.Event()

    def update(self, progress=None, message=None):
        if progress is not None:
            self.progress = float(progress)
        if message is not None:
            self.message = message
        if self._cancel.is_set():
            raise Cancelled()

    def cancel(self):
        self._cancel.set()

    @property
    def cancel_requested(self):
        return self._cancel.is_set()

    def to_dict(self, with_result=True):
        d = {"id": self.id, "kind": self.kind, "params": self.params,
             "status": self.status, "progress": self.progress, "message": self.message,
             "error": self.error, "created": self.created, "started": self.started,
             "finished": self.finished}
        if with_result:
            d["result"] = self.result
        return d


class _Worker(threading.Thread):
    def __init__(self, name):
        super().__init__(name=name, daemon=True)
        self.q: queue.Queue = queue.Queue()

    def run(self):
        while True:
            job, fn = self.q.get()
            if job.cancel_requested:
                job.status, job.finished = "cancelled", time.time()
                continue
            job.status, job.started = "running", time.time()
            try:
                job.result = fn(job)
                job.status, job.progress = "done", 1.0
            except Cancelled:
                job.status = "cancelled"
            except Exception as exc:            # surfaced to the UI, not swallowed
                job.status = "error"
                job.error = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                job.finished = time.time()


class JobManager:
    def __init__(self, keep=200):
        self.jobs: dict[str, Job] = {}
        self._ids = itertools.count(1)
        self._keep = keep
        self._lock = threading.Lock()
        self._workers = {"gpu": _Worker("explorer-gpu"), "cpu": _Worker("explorer-cpu")}
        for w in self._workers.values():
            w.start()

    def submit(self, kind, params, fn, lane="gpu"):
        with self._lock:
            job = Job(f"{kind}-{next(self._ids)}", kind, params)
            self.jobs[job.id] = job
            if len(self.jobs) > self._keep:
                for old in sorted(self.jobs.values(), key=lambda j: j.created):
                    if old.status in ("done", "error", "cancelled"):
                        del self.jobs[old.id]
                        break
        self._workers[lane].q.put((job, fn))
        return job

    def get(self, job_id):
        return self.jobs[job_id]

    def listing(self):
        return [j.to_dict(with_result=False)
                for j in sorted(self.jobs.values(), key=lambda j: -j.created)]
