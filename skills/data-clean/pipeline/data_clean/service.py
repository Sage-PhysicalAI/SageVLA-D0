"""Local task service using the same engine, with a bounded single task runner."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import threading
import uuid

import pyarrow.parquet as pq

from .engine import run, preflight, RunFailed
from .io import jsonl_read


class TaskService:
    def __init__(self, max_tasks=2):
        if type(max_tasks) is not int or max_tasks < 1:
            raise ValueError("max_tasks must be a positive integer")
        self.max_tasks = max_tasks
        self.tasks, self.lock = {}, threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clean-task")

    def submit(self, config):
        config, _ = preflight(config)
        with self.lock:
            if sum(t["status"] in {"queued", "running"} for t in self.tasks.values()) >= self.max_tasks:
                raise ValueError("Task queue is full")
            if any(t["output_dir"] == config["run"]["output_dir"] and t["status"] in {"queued", "running"} for t in self.tasks.values()):
                raise ValueError("Another task already reserves this output directory")
            task_id = uuid.uuid4().hex
            self.tasks[task_id] = {"id": task_id, "status": "queued", "output_dir": config["run"]["output_dir"], "progress": None, "report": None, "error": None}
        self.executor.submit(self._execute, task_id, config)
        return task_id

    def _execute(self, task_id, config):
        def progress(event):
            with self.lock:
                self.tasks[task_id]["progress"] = event
        with self.lock:
            self.tasks[task_id]["status"] = "running"
        try:
            report = run(config, progress)
        except Exception as exc:
            with self.lock:
                self.tasks[task_id].update(status="failed", error=str(exc), report=exc.summary if isinstance(exc, RunFailed) else None)
        else:
            with self.lock:
                self.tasks[task_id].update(status=report["status"], report=report)

    def status(self, task_id):
        with self.lock:
            return deepcopy(self.tasks[task_id])

    def episodes(self, task_id, dataset_id):
        task = self.status(task_id)
        if not task["report"] or dataset_id not in task["report"]["datasets"]:
            raise KeyError("Task report or dataset not available")
        return jsonl_read(Path(task["output_dir"]) / dataset_id / "episodes.jsonl")

    def locate(self, task_id, dataset_id, episode_index, frame_index=None):
        task = self.status(task_id)
        if not task["report"] or dataset_id not in task["report"]["datasets"]:
            raise KeyError("Task report or dataset not available")
        path = Path(task["output_dir"]) / dataset_id / "source_map.parquet"
        filters = [("episode_index", "=", episode_index)]
        if frame_index is not None:
            filters.append(("frame_index", "=", frame_index))
        return pq.read_table(path, filters=filters).to_pylist()

    def close(self):
        self.executor.shutdown(wait=True)


def serve(host="127.0.0.1", port=8765, max_tasks=2):
    from .visualization.integration import serve as serve_review
    return serve_review(host, port, max_tasks)
