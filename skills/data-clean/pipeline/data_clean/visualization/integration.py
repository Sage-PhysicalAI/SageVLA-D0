"""Adapt the existing review UI to cleaning reports and the shared task engine."""
from pathlib import Path
import json
import tempfile
from http.server import ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .review_server import DatasetStore, ReviewHandler, parquet_rows, jsonl_rows, json_safe
from ..service import TaskService


class CleaningStore(DatasetStore):
    def _report_context(self, root):
        directory = root.parent
        task_root = directory.parent
        if root.name != "dataset" or not (task_root / "summary.json").is_file() or not (directory / "episodes.jsonl").is_file():
            return None
        return {"task_root": task_root, "directory": directory, "dataset_id": directory.name, "view": "output"}

    def open(self, raw):
        payload = super().open(raw)
        root = self.sessions[payload["session"]]["root"]
        report = self._report_context(root)
        if report:
            self.sessions[payload["session"]]["cleaning"] = report
            payload["cleaning"] = {"task_root": str(report["task_root"]), "dataset_id": report["dataset_id"], "view": "output"}
        return payload

    def open_report(self, raw, dataset_id=None, view="output"):
        if view not in {"source", "output"}:
            raise ValueError("view must be source or output")
        task_root = self.check_path(raw)
        summary = json.loads((task_root / "summary.json").read_text())
        datasets = list(summary["datasets"])
        if dataset_id is None:
            if len(datasets) != 1:
                return {"summary": summary, "datasets": datasets, "select_dataset": True}
            dataset_id = datasets[0]
        if dataset_id not in datasets:
            raise ValueError("Unknown report dataset")
        directory = task_root / dataset_id
        if view == "output" and not (directory / "dataset/meta/info.json").is_file():
            view = "source"  # dry-run has no output data; review original data and rule masks.
        if view == "source":
            provenance = json.loads((task_root / "provenance.json").read_text())
            target = provenance["inputs"][dataset_id]["path"]
        else:
            target = str(directory / "dataset")
        payload = self.open(target)
        report = {"task_root": task_root, "directory": directory, "dataset_id": dataset_id, "view": view}
        self.sessions[payload["session"]]["cleaning"] = report
        payload["cleaning"] = {"task_root": str(task_root), "dataset_id": dataset_id, "view": view, "summary": summary["datasets"][dataset_id], "task_status": summary["status"], "datasets": datasets, "has_output": (directory / "dataset/meta/info.json").is_file()}
        if view == "source":
            by_episode = {r["source_episode"]: r for r in jsonl_rows(directory / "episodes.jsonl")}
            for episode in payload["episodes"]:
                record = by_episode.get(episode["episode_index"])
                if record:
                    episode["cleaning_status"] = record["status"]
        return payload

    def episode_data(self, session, episode, requested_features=None):
        payload = super().episode_data(session, episode, requested_features)
        state = self.sessions[session]
        report = state.get("cleaning")
        if not report:
            return payload
        directory = report["directory"]
        records = {r["source_episode"]: r for r in jsonl_rows(directory / "episodes.jsonl")}
        if report["view"] == "source":
            source_episode = episode
            mapping = []
        else:
            mapping = parquet_rows(directory / "source_map.parquet", filters=[("episode_index", "=", episode)])
            source_episode = mapping[0]["source_episode"] if mapping else None
        record = records.get(source_episode)
        reasons = parquet_rows(directory / "frame_reasons.parquet", filters=[("source_episode", "=", source_episode)]) if source_episode is not None and (directory / "frame_reasons.parquet").exists() else []
        by_frame = {row["frame_index"]: row for row in mapping}
        for sample in payload.get("samples", []):
            row = by_frame.get(sample["frame"])
            source_frame = row["source_frame"] if row else sample["frame"]
            sample["source_frame"] = source_frame
            sample["source_episode"] = source_episode
            sample["source_timestamp"] = row["source_timestamp"] if row else sample["time"]
            sample["cleaning_reasons"] = [{"rule_id": r["rule_id"], "kind": r["kind"]} for r in reasons if r["start"] <= source_frame < r["stop"]]
        payload["cleaning"] = {"view": report["view"], "source_episode": source_episode, "record": record, "reasons": reasons, "mapping_rows": len(mapping)}
        return json_safe(payload)


class CleaningHandler(ReviewHandler):
    def do_POST(self):
        path = urlparse(self.path).path
        if path not in {"/api/report/open", "/tasks"}:
            return super().do_POST()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1024 * 1024:
                raise ValueError("Invalid request size")
            body = json.loads(self.rfile.read(length))
            if path == "/api/report/open":
                self.send_json(self.server.store.open_report(body["path"], body.get("dataset_id"), body.get("view", "output")))
            else:
                if set(body) != {"config"}:
                    raise ValueError("Provide config YAML path or object")
                self.send_json({"task_id": self.server.tasks.submit(body["config"])}, 202)
        except Exception as exc:
            self.error(exc)

    def route(self, head=False):
        parts = urlparse(self.path).path.strip("/").split("/")
        if parts[0] != "tasks":
            return super().route(head)
        try:
            query = parse_qs(urlparse(self.path).query)
            if len(parts) == 2:
                self.send_json(self.server.tasks.status(parts[1]))
            elif len(parts) == 3 and parts[2] == "report":
                self.send_json(self.server.tasks.status(parts[1])["report"])
            elif len(parts) == 5 and parts[2] == "datasets" and parts[4] == "episodes":
                self.send_json(self.server.tasks.episodes(parts[1], parts[3]))
            elif len(parts) == 5 and parts[2] == "datasets" and parts[4] == "locate":
                self.send_json(self.server.tasks.locate(parts[1], parts[3], int(query["episode"][0]), int(query["frame"][0]) if "frame" in query else None))
            else:
                self.send_error(404)
        except (KeyError, FileNotFoundError) as exc:
            self.error(exc, 404)
        except Exception as exc:
            self.error(exc)


def create_server(host="127.0.0.1", port=8765, max_tasks=2, roots=None, cache_dir=None, initial_path=None):
    server = ThreadingHTTPServer((host, port), CleaningHandler)
    server.review_root = Path(__file__).parent
    server.store = CleaningStore([Path(p) for p in roots] if roots else None, Path(cache_dir) if cache_dir else Path(tempfile.gettempdir()) / "data-clean-review/transcoded")
    server.tasks = TaskService(max_tasks)
    server.quiet = True
    return server


def serve(host="127.0.0.1", port=8765, max_tasks=2, roots=None, cache_dir=None, initial_path=None):
    server = create_server(host, port, max_tasks, roots, cache_dir)
    from urllib.parse import urlencode
    query = "?" + urlencode({"path": str(Path(initial_path).expanduser().resolve())}) if initial_path else ""
    print(f"数据清洗与可视化：http://{host}:{server.server_port}/{query}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        server.tasks.close()
