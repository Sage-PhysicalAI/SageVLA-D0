#!/usr/bin/env python3
"""A small, read-only LeRobot V3/V2.1 browser for an SSH tunnel.

The server deliberately does not copy data or build a second dataset.  It reads
metadata on open, reads only the selected parquet file for an episode, and
streams allow-listed MP4 files with HTTP Range support.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)$")
MAX_SAMPLES = 720


def json_safe(value: Any) -> Any:
    """Convert Arrow/numpy-ish values to JSON without NaN or giant objects."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    try:
        return json_safe(value.item())
    except Exception:
        return str(value)


def first(row: dict, *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return default


def int_or(value: Any, default: int | None = None) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def float_or(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def require_pyarrow():
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on cluster runtime
        raise RuntimeError(
            "读取 LeRobot parquet 需要 pyarrow。请用包含 LeRobot/pyarrow 的环境启动，"
            "或先安装 pyarrow。"
        ) from exc
    return pq


def _parquet_rows_direct(
    path: Path,
    columns: list[str] | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
) -> list[dict]:
    pq = require_pyarrow()
    available = pq.ParquetFile(path).schema_arrow.names
    selected = [column for column in (columns or available) if column in available]
    safe_filters = filters if filters and all(item[0] in available for item in filters) else None
    return pq.read_table(path, columns=selected or None, filters=safe_filters).to_pylist()


def parquet_rows(
    path: Path,
    columns: list[str] | None = None,
    filters: list[tuple[str, str, Any]] | None = None,
) -> list[dict]:
    """Read parquet in a short-lived worker.

    The OpenPI environment currently has an intermittent libarrow segfault when
    parquet is opened from this long-lived threaded HTTP process.  Keeping the
    Arrow import in a subprocess prevents one bad file from taking down the
    review server and also lets Arrow apply an episode filter before materialising rows.
    """
    if os.environ.get("LEROBOT_REVIEW_PARQUET_WORKER") == "1":
        return _parquet_rows_direct(path, columns, filters)
    payload = json.dumps({"columns": columns, "filters": filters}, ensure_ascii=False)
    worker = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--parquet-worker", str(path)],
        input=payload,
        text=True,
        capture_output=True,
        env={**os.environ, "LEROBOT_REVIEW_PARQUET_WORKER": "1"},
        check=False,
    )
    if worker.returncode != 0:
        detail = worker.stderr.strip() or f"worker exit code {worker.returncode}"
        raise RuntimeError(f"读取 parquet 失败：{path}\n{detail}")
    try:
        return json.loads(worker.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"parquet worker 返回了无效 JSON：{path}") from exc


def parquet_many_rows(paths: list[Path]) -> list[dict]:
    """Read many small metadata parquet files in one Arrow worker."""
    if os.environ.get("LEROBOT_REVIEW_PARQUET_WORKER") == "1":
        rows: list[dict] = []
        for path in paths:
            columns = [name for name in require_pyarrow().read_schema(path).names if not name.startswith('stats/')]
            rows.extend(_parquet_rows_direct(path, columns))
        return rows
    worker = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--episodes-worker"],
        input=json.dumps([str(path) for path in paths]),
        text=True,
        capture_output=True,
        env={**os.environ, "LEROBOT_REVIEW_PARQUET_WORKER": "1"},
        check=False,
    )
    if worker.returncode != 0:
        raise RuntimeError(f"读取 episode 元数据失败：{worker.stderr.strip() or worker.returncode}")
    return json.loads(worker.stdout)


def jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dataset_roots(path: Path) -> list[Path]:
    """Find LeRobot roots without walking an entire storage mount."""
    path = path.expanduser().resolve()
    if not path.exists() or not path.is_dir():
        raise ValueError(f"路径不存在或不是目录：{path}")
    if (path / "meta/info.json").is_file():
        return [path]
    found: list[Path] = []
    # A collection directory normally has dataset children one or two levels down.
    for info in path.glob("**/meta/info.json"):
        try:
            relative_depth = len(info.parent.parent.relative_to(path).parts)
        except ValueError:
            continue
        # Dataset collections can be nested under cache/export namespaces
        # (for example .../huggingface_datasets/org/name/split).  Keep a
        # finite bound so an accidental scan of a whole mount remains sane.
        if relative_depth <= 12:
            found.append(info.parent.parent)
    return sorted(set(found), key=lambda item: str(item))


def info_for(root: Path) -> dict:
    try:
        return json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"无法读取 {root}/meta/info.json：{exc}") from exc


def detect_version(root: Path, info: dict) -> str:
    value = str(info.get("codebase_version") or info.get("version") or "")
    if value:
        return value
    return "v3" if (root / "meta/episodes").is_dir() else "v2.1"


def task_map(root: Path) -> dict[str | int, str]:
    def build(rows: list[dict]) -> dict[str | int, str]:
        mapping: dict[str | int, str] = {}
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            instruction = str(first(row, "task_instruction", "task", "name", "__index_level_0__", default=row))
            numeric_id = int_or(first(row, "task_index", "id"))
            if numeric_id is not None:
                mapping[numeric_id] = instruction
            for field in ("episode_id", "task", "name", "id"):
                value = row.get(field)
                if value is not None:
                    mapping[str(value)] = instruction
        return mapping

    for candidate in (root / "meta/tasks.jsonl", root / "meta/tasks.json"):
        if candidate.is_file():
            rows = jsonl_rows(candidate) if candidate.suffix == ".jsonl" else json.loads(candidate.read_text())
            if isinstance(rows, dict):
                rows = rows.get("tasks", [])
            return build(rows)

    candidate = root / "meta/tasks.parquet"
    if candidate.is_file():
        return build(parquet_rows(candidate))
    return {}


def episode_rows(root: Path) -> list[dict]:
    candidates: list[Path] = []
    for name in ("episodes.jsonl", "episodes.json", "episodes.parquet"):
        candidate = root / "meta" / name
        if candidate.is_file():
            candidates.append(candidate)
    episode_parquets = sorted((root / "meta/episodes").rglob("*.parquet"))
    if episode_parquets:
        return parquet_many_rows(episode_parquets)
    for candidate in candidates:
        if candidate.suffix == ".jsonl":
            rows = jsonl_rows(candidate)
        elif candidate.suffix == ".json":
            value = json.loads(candidate.read_text(encoding="utf-8"))
            rows = value if isinstance(value, list) else value.get("episodes", [])
        else:
            rows = parquet_rows(candidate)
        if rows:
            return rows

    files = sorted((root / "data").rglob("*.parquet"))
    if not files:
        return []
    grouped: dict[int, dict] = {}
    for path in files:
        for row in parquet_rows(path, ["episode_index", "frame_index", "timestamp"]):
            episode = int_or(row.get("episode_index"))
            if episode is None:
                continue
            item = grouped.setdefault(episode, {"episode_index": episode, "length": 0})
            item["length"] += 1
            item["data_path"] = str(path)
    return [grouped[index] for index in sorted(grouped)]


def feature_info(info: dict) -> dict[str, dict]:
    features = info.get("features") or {}
    return features if isinstance(features, dict) else {}


REVIEW_FEATURE_ALLOWLIST = (
    "action",
    "observation.state",
    "observation.force",
    "observation.torque",
    "next.reward",
    "next.done",
)

FEATURE_METADATA_KEYS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


def feature_catalog(info: dict) -> list[str]:
    features = feature_info(info)
    return [
        key for key, feature in features.items()
        if key not in FEATURE_METADATA_KEYS
        and str((feature or {}).get("dtype", "")) not in {"video", "image"}
    ]


def review_feature_keys(info: dict) -> list[str]:
    features = feature_info(info)
    selected = [key for key in REVIEW_FEATURE_ALLOWLIST if key in features]
    if selected:
        return selected

    # Keep other datasets usable without serialising image/depth/embedding tensors.
    result: list[str] = []
    for key, feature in features.items():
        dtype = str((feature or {}).get("dtype", ""))
        if dtype in {"video", "image"}:
            continue
        if key.startswith("observation.depth") or "language_embedding" in key:
            continue
        shape = (feature or {}).get("shape") or []
        size = 1
        for dimension in shape:
            try:
                size *= int(dimension)
            except (TypeError, ValueError):
                size = 65
                break
        if size <= 64:
            result.append(key)
    return result


def video_keys(root: Path, info: dict) -> list[str]:
    answer = []
    for key, feature in feature_info(info).items():
        dtype = str((feature or {}).get("dtype", ""))
        if dtype == "video" or key.startswith("observation.images."):
            if (root / "videos" / key).exists() or (root / "videos").is_dir() and info.get("video_path"):
                answer.append(key)
    return sorted(answer)


def data_files(root: Path) -> list[Path]:
    return sorted((root / "data").rglob("*.parquet"))


def indexed_path(root: Path, template: str | None, **values: int | str) -> Path | None:
    if not template:
        return None
    try:
        candidate = root / str(template).format(**values)
    except (KeyError, IndexError, ValueError):
        return None
    candidate = candidate.resolve()
    if root.resolve() not in candidate.parents:
        raise ValueError("元数据路径越过数据集根目录")
    return candidate if candidate.is_file() else None


def data_file_for(root: Path, row: dict, info: dict | None = None) -> Path | None:
    explicit = first(row, "data_path", "data_file")
    if explicit:
        candidate = Path(str(explicit))
        if not candidate.is_absolute():
            candidate = root / candidate
        candidate = candidate.resolve()
        if root.resolve() not in candidate.parents:
            raise ValueError("元数据数据文件路径越过数据集根目录")
        if candidate.is_file():
            return candidate
    chunk = int_or(first(row, "data/chunk_index", "data_chunk_index"))
    file_index = int_or(first(row, "data/file_index", "data_file_index"))
    if chunk is not None and file_index is not None:
        candidate = indexed_path(root, (info or {}).get("data_path"), chunk_index=chunk, file_index=file_index)
        if candidate:
            return candidate
        for width in (3, 6):
            candidate = root / "data" / f"chunk-{chunk:03d}" / f"file-{file_index:0{width}d}.parquet"
            if candidate.is_file():
                return candidate
    if info:
        episode = int_or(first(row, "episode_index", "index"))
        chunk_size = int_or(info.get("chunks_size"), 1000) or 1000
        if episode is not None:
            chunk = episode // chunk_size
            candidate = indexed_path(root, info.get("data_path"), episode_index=episode, episode_chunk=chunk, chunk_index=chunk, file_index=0)
            if candidate:
                return candidate
            candidate = indexed_path(root, info.get("data_path"), chunk_index=chunk, file_index=0)
            if candidate:
                return candidate
            candidate = root / "data" / f"chunk-{chunk:03d}" / "file-000.parquet"
            if candidate.is_file():
                return candidate
    files = data_files(root)
    return files[0] if len(files) == 1 else None


def video_descriptor(root: Path, row: dict, key: str, length: int, fps: float, info: dict | None = None) -> dict | None:
    base = root / "videos" / key
    chunk = int_or(first(row, f"videos/{key}/chunk_index", f"videos/{key}/chunk"), 0)
    file_index = int_or(first(row, f"videos/{key}/file_index", f"videos/{key}/file"), 0)
    if info and not any(f"videos/{key}/{suffix}" in row for suffix in ("chunk_index", "chunk", "file_index", "file")):
        episode = int_or(first(row, "episode_index", "index"))
        chunk_size = int_or(info.get("chunks_size"), 1000) or 1000
        chunk = (episode // chunk_size) if episode is not None else 0
        file_index = 0
    episode = int_or(first(row, "episode_index", "index"), 0) or 0
    path = indexed_path(root, (info or {}).get("video_path"), video_key=key, chunk_index=chunk, file_index=file_index, episode_index=episode, episode_chunk=chunk)
    if path is None:
        path = base / f"chunk-{chunk:03d}" / f"file-{file_index:03d}.mp4"
    if not path.is_file():
        matches = sorted(base.glob("chunk-*/file-*.mp4"))
        path = matches[0] if matches else path
    if not path.is_file():
        return None
    start = float_or(first(row, f"videos/{key}/from_timestamp", f"videos/{key}/start", "_review_video_start"), 0.0)
    end = float_or(first(row, f"videos/{key}/to_timestamp", f"videos/{key}/end", "_review_video_end"), length / max(fps, 1.0))
    if "{episode_index" in str((info or {}).get("video_path", "")):
        start, end = 0.0, length / max(fps, 1.0)
    return {"_path": str(path.resolve()), "start": start, "end": max(start, end), "duration": max(0.0, end - start), "frames": length}


def flatten_numeric(value: Any, prefix: str, output: dict[str, float]) -> None:
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            flatten_numeric(child, f"{prefix}[{index}]", output)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if number == number and abs(number) != float("inf"):
            output[prefix] = number


def sample_rows(rows: list[dict], columns: list[str]) -> dict:
    if not rows:
        return {"fields": [], "samples": [], "count": 0}
    stride = max(1, (len(rows) + MAX_SAMPLES - 1) // MAX_SAMPLES)
    selected = rows[::stride]
    if selected[-1] is not rows[-1]:
        selected.append(rows[-1])
    samples = []
    fields: set[str] = set()
    for row in selected:
        values: dict[str, float] = {}
        for column in columns:
            flatten_numeric(row.get(column), column, values)
        fields.update(values)
        samples.append({
            "frame": int_or(first(row, "frame_index", "index"), len(samples)),
            "time": float_or(first(row, "timestamp", "time"), len(samples)),
            "values": values,
        })
    return {"fields": sorted(fields), "samples": samples, "count": len(rows)}


class DatasetStore:
    def __init__(self, allowed_roots: list[Path] | None = None, transcode_dir: Path | None = None):
        self.allowed_roots = [p.resolve() for p in (allowed_roots or [])]
        self.sessions: dict[str, dict] = {}
        self.discovery_cache: dict[str, list[dict]] = {}
        self.transcode_dir = (transcode_dir or Path(__file__).resolve().parent / "runtime/transcoded").resolve()
        self.transcode_dir.mkdir(parents=True, exist_ok=True)
        self.transcode_lock = threading.Lock()
        self.codec_cache: dict[str, str] = {}
        self.image_cache = OrderedDict()
        self.image_cache_bytes = 0
        self.image_cache_budget = 64 * 1024 * 1024
        self.lock = threading.Lock()

    def check_path(self, raw: str) -> Path:
        raw = raw.strip()
        path = Path(raw).expanduser().resolve()
        if not path.is_absolute():
            raise ValueError("数据集地址必须是绝对路径")
        if self.allowed_roots and not any(path == root or root in path.parents for root in self.allowed_roots):
            raise ValueError("该路径不在服务端允许的 --roots 范围内")
        return path

    def discover(self, raw: str) -> list[dict]:
        search_path = self.check_path(raw)
        cache_key = str(search_path)
        with self.lock:
            cached = self.discovery_cache.get(cache_key)
        if cached is not None:
            return cached
        roots = dataset_roots(search_path)
        answer = []
        for root in roots:
            info = info_for(root)
            answer.append({
                "path": str(root),
                "name": root.name,
                "version": detect_version(root, info),
                "fps": float_or(info.get("fps"), 0.0),
                "features": len(feature_info(info)),
                "videos": len(video_keys(root, info)),
            })
        with self.lock:
            self.discovery_cache[cache_key] = answer
        return answer

    def browse(self, raw: str) -> dict:
        """List only the next directory level after an explicit user click."""
        path = self.check_path(raw)
        if not path.is_dir():
            raise ValueError(f"不是目录：{path}")
        entries = []
        for child in sorted(path.iterdir(), key=lambda item: item.name.lower()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            is_dataset = (child / "meta/info.json").is_file()
            entries.append({
                "name": child.name,
                "path": str(child),
                "is_dataset": is_dataset,
                "has_children": any(grandchild.is_dir() for grandchild in child.iterdir()),
            })
        return {
            "path": str(path),
            "parent": str(path.parent) if path.parent != path else None,
            "is_dataset": (path / "meta/info.json").is_file(),
            "entries": entries,
        }

    def validate(self, root: Path, info: dict, episodes: list[dict], videos: list[str], tasks: dict[int, str]) -> dict:
        data = data_files(root)
        errors: list[str] = []
        warnings: list[str] = []
        if not (root / "meta/info.json").is_file():
            errors.append("缺少 meta/info.json")
        if not episodes:
            errors.append("没有找到 episode 元数据（meta/episodes/*.parquet 或 meta/episodes.jsonl）")
        if not data:
            errors.append("没有找到 data/**/*.parquet")
        if not videos and not any(spec.get('dtype') == 'image' for spec in feature_info(info).values()):
            warnings.append("没有找到视频 feature；这可能是纯状态/action 数据集")
        keys = feature_info(info)
        if not any(key == "action" or key.startswith("action.") or key.startswith("action[") for key in keys):
            warnings.append("info.json 中没有 action 类 feature")
        if not any(key.startswith("observation.") and any(token in key for token in ("state", "pose", "joint", "mano")) for key in keys):
            warnings.append("info.json 中没有 observation state/pose 类 feature")
        missing_data = 0
        bad_lengths = 0
        for row in episodes:
            length = int_or(first(row, "length", "num_frames"), 0) or 0
            if length <= 0:
                bad_lengths += 1
            if data_file_for(root, row, info) is None:
                missing_data += 1
        if missing_data:
            errors.append(f"{missing_data} 个 episode 找不到对应 data parquet")
        if bad_lengths:
            warnings.append(f"{bad_lengths} 个 episode 的 length 不大于 0")
        missing_videos = 0
        for row in episodes:
            length = int_or(first(row, "length", "num_frames"), 0) or 0
            for key in videos:
                if video_descriptor(root, row, key, length, float_or(info.get("fps"), 30.0), info) is None:
                    missing_videos += 1
        if missing_videos:
            warnings.append(f"{missing_videos} 个 episode-camera 组合找不到 MP4")
        return {
            "ok": not errors,
            "errors": errors,
            "warnings": warnings,
            "stats": {
                "episodes": len(episodes),
                "frames": sum(int_or(first(row, "length", "num_frames"), 0) or 0 for row in episodes),
                "data_files": len(data),
                "video_features": len(videos),
                "tasks": len(tasks),
            },
        }

    def open(self, raw: str) -> dict:
        root = self.check_path(raw)
        if not (root / "meta/info.json").is_file():
            if root.is_dir():
                children = [child for child in root.iterdir() if (child / "meta/info.json").is_file()]
                if children:
                    raise ValueError(f"这是数据集集合目录，请选择其中的具体 LeRobot task：{root}")
            raise ValueError(f"不是 LeRobot 数据集根目录或路径不存在：{root}")
        info = info_for(root)
        fps = float_or(info.get("fps"), 30.0)
        tasks = task_map(root)
        videos = video_keys(root, info)
        episode_metadata = [dict(row) for row in episode_rows(root)]
        # V2.1 may store one data/video file per chunk and omit per-episode
        # timestamp columns.  Derive the segment offset from episode lengths.
        chunk_size = int_or(info.get("chunks_size"), 1000) or 1000
        offsets: dict[int, float] = {}
        for row in episode_metadata:
            episode = int_or(first(row, "episode_index", "index"))
            length = int_or(first(row, "length", "num_frames"), 0) or 0
            if episode is not None:
                chunk = episode // chunk_size
                row["_review_video_start"] = offsets.get(chunk, 0.0)
                row["_review_video_end"] = row["_review_video_start"] + length / max(fps, 1.0)
                offsets[chunk] = row["_review_video_end"]
        media: dict[str, str] = {}
        episodes = []
        for position, row in enumerate(episode_metadata):
            index = int_or(first(row, "episode_index", "index"), position)
            length = int_or(first(row, "length", "num_frames"), 0) or 0
            task_index = int_or(first(row, "task_index"))
            task_value = first(row, "task")
            if task_value is None:
                task_value = first(row, "tasks")
            if isinstance(task_value, list):
                resolved = [tasks.get(str(value), str(value)) for value in task_value]
                task_value = ", ".join(resolved)
            elif task_value is not None:
                task_value = tasks.get(str(task_value), task_value)
            task_value = str(task_value or (tasks.get(task_index, "") if task_index is not None else ""))
            descriptor_map = {}
            for key in videos:
                descriptor = video_descriptor(root, row, key, length, fps, info)
                if descriptor:
                    media_path = descriptor.pop("_path")
                    media_id = hashlib.sha1(media_path.encode()).hexdigest()[:24]
                    media[media_id] = media_path
                    descriptor["media_id"] = media_id
                    descriptor_map[key] = descriptor
            episodes.append({
                "episode_index": index,
                "length": length,
                "task": task_value,
                "data_path": str(data_file_for(root, row, info) or ""),
                "data_from": int_or(first(row, "data/from_index", "dataset_from_index")),
                "data_to": int_or(first(row, "data/to_index", "dataset_to_index")),
                "videos": descriptor_map,
                "images": [key for key, spec in feature_info(info).items() if spec.get('dtype') == 'image'],
            })
        numeric = review_feature_keys(info)
        catalog = feature_catalog(info)
        payload = {
            "name": root.name,
            "path": str(root),
            "version": detect_version(root, info),
            "fps": fps,
            "episodes": episodes,
            "features": catalog,
            "default_features": numeric,
            "video_features": videos,
            "frame_count": sum(item["length"] for item in episodes),
            "media": media,
            "validation": self.validate(root, info, episode_metadata, videos, tasks),
        }
        session = secrets.token_urlsafe(18)
        with self.lock:
            self.sessions[session] = {"root": root, "payload": payload, "rows": episode_metadata, "media": media}
        return {"session": session, **{key: value for key, value in payload.items() if key != "media"}}

    def episode_data(self, session: str, episode: int, requested_features: list[str] | None = None) -> dict:
        state = self.sessions.get(session)
        if not state:
            raise ValueError("review 会话已失效，请重新打开数据集")
        payload = state["payload"]
        available = set(payload.get("features", []))
        if requested_features is None:
            selected = list(payload.get("default_features", []))
        else:
            selected = [name for name in requested_features if name in available]
        if not selected and requested_features:
            raise ValueError("没有请求到可读取的 feature")
        item = next((row for row in payload["episodes"] if row["episode_index"] == episode), None)
        if not item:
            raise ValueError(f"episode {episode} 不存在")
        root: Path = state["root"]
        files = [Path(item["data_path"])] if item["data_path"] else data_files(root)
        files = [path for path in files if path.is_file()]
        columns = ["episode_index", "frame_index", "timestamp", *selected]
        rows: list[dict] = []
        for path in files:
            rows.extend(parquet_rows(path, columns, [("episode_index", "=", episode)]))
        rows = [row for row in rows if int_or(row.get("episode_index"), episode) == episode]
        if item["data_from"] is not None and not any("episode_index" in row for row in rows):
            left, right = item["data_from"], item["data_to"]
            rows = rows[left:right] if right is not None else rows[left:]
        return {"episode_index": episode, "requested_features": selected, **sample_rows(rows, selected)}

    def image_frame(self, session, episode, camera, frame):
        state = self.sessions.get(session)
        if state is None:
            raise ValueError('review 会话已失效')
        item = next((row for row in state['payload']['episodes'] if row['episode_index'] == episode), None)
        if item is None or camera not in item['images'] or not 0 <= frame < item['length']:
            raise ValueError('图片相机、episode 或 frame 不存在')
        block_start = frame // 32 * 32
        key = (session, episode, camera, block_start)
        with self.lock:
            values = self.image_cache.get(key)
            if values is not None:
                self.image_cache.move_to_end(key)
        if values is None:
            # Cache small frame blocks across cameras; scrolling does not load
            # an entire image episode or evict the other camera on every request.
            import pyarrow.parquet as pq
            table = pq.read_table(item['data_path'], columns=[camera, 'frame_index'],
                                  filters=[('episode_index', '=', episode),
                                           ('frame_index', '>=', block_start),
                                           ('frame_index', '<', block_start + 32)], use_threads=False)
            values = {int(row['frame_index']): row[camera] for row in table.to_pylist()}
            size = sum(len(value.get('bytes') or b'') for value in values.values() if isinstance(value, dict))
            with self.lock:
                if key not in self.image_cache and size <= self.image_cache_budget:
                    while self.image_cache and (self.image_cache_bytes + size > self.image_cache_budget or len(self.image_cache) >= 16):
                        _, removed = self.image_cache.popitem(last=False)
                        self.image_cache_bytes -= sum(len(value.get('bytes') or b'') for value in removed.values() if isinstance(value, dict))
                    self.image_cache[key] = values
                    self.image_cache_bytes += size
        value = values[frame]
        from ..io import encoded_image
        content = encoded_image(value, state['root'])
        if content.startswith(b'\x89PNG\r\n\x1a\n'):
            mime = 'image/png'
        elif content.startswith(b'\xff\xd8'):
            mime = 'image/jpeg'
        elif content.startswith(b'RIFF') and content[8:12] == b'WEBP':
            mime = 'image/webp'
        else:
            raise ValueError('浏览器暂不支持此嵌入图片编码')
        return content, mime

    def browser_media_path(self, source: Path, start: float | None = None, end: float | None = None) -> Path:
        """Return a browser-playable file, transcoding only the requested AV1 segment."""
        source_key = str(source)
        with self.lock:
            codec = self.codec_cache.get(source_key)
        if codec is None:
            try:
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0",
                     "-show_entries", "stream=codec_name", "-of", "default=nw=1:nk=1", str(source)],
                    text=True, capture_output=True, timeout=15, check=False,
                )
                codec = probe.stdout.strip().splitlines()[0].lower() if probe.returncode == 0 and probe.stdout.strip() else ""
            except (FileNotFoundError, subprocess.TimeoutExpired):
                codec = ""
            with self.lock:
                self.codec_cache[source_key] = codec
        # AV1 is valid in the files, but browser support/clock handling varies
        # across the in-app browser.  Normalize it to H.264 for stable review.
        if codec in {"h264", "vp8", "vp9", "vp09"} or not codec:
            return source
        import hashlib
        segment_key = f"{source}|{start:.6f}|{end:.6f}" if start is not None and end is not None else str(source)
        target = self.transcode_dir / f"{hashlib.sha256(segment_key.encode()).hexdigest()[:24]}.mp4"
        if target.is_file() and target.stat().st_size > 1024:
            return target
        with self.transcode_lock:
            if target.is_file() and target.stat().st_size > 1024:
                return target
            partial = target.with_suffix(".part.mp4")
            partial.unlink(missing_ok=True)
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
            if start is not None and end is not None and end > start:
                command += ["-ss", f"{start:.6f}"]
            command += ["-i", str(source)]
            if start is not None and end is not None and end > start:
                command += ["-t", f"{end - start:.6f}"]
            command += ["-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
            result = subprocess.run(command, text=True, capture_output=True, timeout=900, check=False)
            if result.returncode != 0 or not partial.is_file() or partial.stat().st_size <= 1024:
                partial.unlink(missing_ok=True)
                raise RuntimeError(f"视频需要转码但 ffmpeg 失败：{result.stderr[-1000:]}")
            partial.replace(target)
        return target

    def media_path(self, session: str, media_id: str, start: float | None = None, end: float | None = None) -> Path:
        state = self.sessions.get(session)
        if not state or media_id not in state["media"]:
            raise FileNotFoundError(media_id)
        return self.browser_media_path(Path(state["media"][media_id]), start, end)


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "LeRobotOnlineReview/1.0"

    def send_json(self, value: Any, status: int = 200) -> None:
        body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def error(self, exc: Exception, status: int = 400) -> None:
        self.send_json({"error": str(exc)}, status)

    def send_file(self, path: Path, allow_range: bool = False, head: bool = False) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end, status = 0, size - 1, 200
        if allow_range and self.headers.get("Range"):
            match = RANGE_RE.fullmatch(self.headers["Range"].strip())
            if not match:
                self.send_error(416)
                return
            left, right = match.groups()
            if left:
                start = int(left)
                end = min(int(right), size - 1) if right else size - 1
            elif right:
                length = min(int(right), size)
                start, end = size - length, size - 1
            if start < 0 or start >= size or end < start:
                self.send_response(416); self.send_header("Content-Range", f"bytes */{size}"); self.end_headers(); return
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Cache-Control", "public, max-age=3600" if allow_range else "no-store")
        if allow_range:
            self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head:
            return
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining:
                block = handle.read(min(1024 * 1024, remaining))
                if not block:
                    break
                try:
                    self.wfile.write(block)
                except (BrokenPipeError, ConnectionResetError):
                    break
                remaining -= len(block)

    def route(self, head: bool = False) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in {"/", "/index.html"}:
            self.send_file(self.server.review_root / "index.html", head=head); return
        if path == "/health":
            self.send_json({"status": "ok", "ok": True, "pyarrow": _pyarrow_available()}); return
        if path == "/api/discover":
            try:
                self.send_json({"datasets": self.server.store.discover(parse_qs(parsed.query).get("path", [""])[0])})
            except Exception as exc:
                self.error(exc); return
            return
        if path == "/api/browse":
            try:
                self.send_json(self.server.store.browse(parse_qs(parsed.query).get("path", [""])[0]))
            except Exception as exc:
                self.error(exc); return
            return
        if path == "/api/episode":
            query = parse_qs(parsed.query)
            try:
                fields = query.get("fields")
                requested = fields[0].split(",") if fields and fields[0] else None
                self.send_json(self.server.store.episode_data(query["session"][0], int(query["episode"][0]), requested))
            except Exception as exc:
                self.error(exc); return
            return
        if path == '/api/image':
            query = parse_qs(parsed.query)
            try:
                content, mime = self.server.store.image_frame(query['session'][0], int(query['episode'][0]), query['camera'][0], int(query['frame'][0]))
                self.send_response(200)
                self.send_header('Content-Type', mime)
                self.send_header('Content-Length', str(len(content)))
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                if not head:
                    self.wfile.write(content)
            except Exception as exc:
                self.error(exc)
            return
        if path.startswith("/media/"):
            parts = path.split("/")
            if len(parts) == 4:
                try:
                    query = parse_qs(parsed.query)
                    start = float(query["start"][0]) if query.get("start") else None
                    end = float(query["end"][0]) if query.get("end") else None
                    target = self.server.store.media_path(parts[2], parts[3], start, end)
                    self.send_file(target, allow_range=True, head=head)
                except FileNotFoundError:
                    self.send_error(404)
                except Exception as exc:
                    self.error(exc, 502)
                return
        self.send_error(404)

    def do_GET(self) -> None:
        self.route()

    def do_HEAD(self) -> None:
        self.route(head=True)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/api/open":
            self.send_error(404); return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            self.send_json(self.server.store.open(str(body["path"])))
        except KeyError:
            self.error(ValueError("缺少 path"))
        except Exception as exc:
            self.error(exc)

    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.quiet:
            super().log_message(fmt, *args)


def _pyarrow_available() -> bool:
    try:
        import importlib.util
        return importlib.util.find_spec("pyarrow") is not None
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--roots", type=Path, action="append", help="可重复指定允许访问的路径前缀")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), ReviewHandler)
    server.review_root = args.root.resolve()
    server.store = DatasetStore(args.roots, args.root / "runtime/transcoded")
    server.quiet = args.quiet
    print(f"LeRobot review server: http://{args.host}:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--parquet-worker":
        request = json.loads(sys.stdin.read() or "{}")
        result = _parquet_rows_direct(
            Path(sys.argv[2]),
            request.get("columns"),
            request.get("filters"),
        )
        print(json.dumps(json_safe(result), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    elif len(sys.argv) >= 2 and sys.argv[1] == "--episodes-worker":
        paths = [Path(path) for path in json.loads(sys.stdin.read() or "[]")]
        print(json.dumps(json_safe(parquet_many_rows(paths)), ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    else:
        main()
