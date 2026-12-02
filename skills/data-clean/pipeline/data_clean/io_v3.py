"""LeRobot v3.0 storage: file shards, Arrow episode metadata and video offsets."""
from pathlib import Path
import json
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .types import EpisodeRef

DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
EPISODES_PATH = "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


def shard_path(root, template, chunk_index, file_index, camera=None):
    if type(chunk_index) is not int or chunk_index < 0 or type(file_index) is not int or file_index < 0:
        raise ValueError("Invalid v3 chunk/file indices")
    path = (Path(root) / template.format(chunk_index=chunk_index, file_index=file_index, video_key=camera)).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError("Dataset metadata path escapes dataset root")
    return path


def episode_metadata(root, include_stats=True):
    files = sorted((Path(root) / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise ValueError("v3 requires meta/episodes/chunk-*/file-*.parquet")
    rows = []
    for path in files:
        columns = None if include_stats else [name for name in pq.read_schema(path).names if not name.startswith('stats/')]
        rows.extend(pq.read_table(path, columns=columns).to_pylist())
    return rows


def task_metadata(root):
    table = pq.read_table(Path(root) / "meta/tasks.parquet")
    # Official v3 stores text as the pandas DataFrame index, not a task column.
    metadata = json.loads((table.schema.metadata or {}).get(b"pandas", b"{}"))
    index_columns = [c for c in metadata.get("index_columns", []) if isinstance(c, str)]
    text_column = next((c for c in [*index_columns, "task", "__index_level_0__"] if c in table.column_names), None)
    if text_column is None or "task_index" not in table.column_names:
        raise ValueError("v3 tasks.parquet requires task_index and task text index")
    return [{"task_index": row["task_index"], "task": row[text_column], **({'episode_id': row['episode_id']} if row.get('episode_id') else {})} for row in table.to_pylist()]


def references(dataset, info, rows):
    refs = []
    cameras = [field for field, spec in info["features"].items() if spec["dtype"] == "video"]
    previous_stop = 0
    files = {}
    def location(template, chunk, file, camera=None):
        key = (template, chunk, file, camera)
        if key not in files:
            files[key] = shard_path(dataset['input'], template, chunk, file, camera)
        return files[key]
    for row in rows:
        episode = row["episode_index"]
        start, stop = row["dataset_from_index"], row["dataset_to_index"]
        if type(start) is not int or type(stop) is not int or start < 0 or stop - start != row["length"] or start != previous_stop:
            raise ValueError("v3 dataset_from/to_index must be contiguous and match episode lengths")
        previous_stop = stop
        path = location(info["data_path"], row["data/chunk_index"], row["data/file_index"])
        videos = {}
        for camera in cameras:
            prefix = f"videos/{camera}/"
            keys = [prefix + suffix for suffix in ["chunk_index", "file_index", "from_timestamp", "to_timestamp"]]
            if any(key not in row or row[key] is None for key in keys):
                # Missing camera location remains visible to camera_count/decode_failure.
                continue
            begin, end = row[keys[2]], row[keys[3]]
            if not isinstance(begin, (int, float)) or not isinstance(end, (int, float)) or not math.isfinite(begin) or not math.isfinite(end) or begin < 0 or end <= begin:
                raise ValueError(f"v3 invalid video timestamps: episode {episode}, camera {camera}")
            videos[camera] = {"path": str(location(info["video_path"], row[keys[0]], row[keys[1]], camera)), "start": float(begin), "stop": float(end)}
        refs.append(EpisodeRef(dataset["id"], episode, path, row["length"], tuple(row.get("tasks", [])), start, stop, videos))
    return refs


def write_tasks(root, tasks):
    path = Path(root) / "meta/tasks.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Arrow pandas metadata recreates the exact official text-index DataFrame.
    table = pa.table({"task_index": pa.array([r["task_index"] for r in tasks], type=pa.int64()), "__index_level_0__": pa.array([r["task"] for r in tasks], type=pa.string())})
    pandas_metadata = {"index_columns": ["__index_level_0__"], "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}], "columns": [
        {"name": "task_index", "field_name": "task_index", "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
        {"name": None, "field_name": "__index_level_0__", "pandas_type": "unicode", "numpy_type": "object", "metadata": None}], "creator": {"library": "pyarrow", "version": pa.__version__}, "pandas_version": "2.0.0"}
    pq.write_table(table.replace_schema_metadata({b"pandas": json.dumps(pandas_metadata).encode()}), path)


class V3Writer:
    """Stream numeric segments into bounded shards; video segment files are independent.

    Multiple episodes share a numeric file, and each output video segment starts at zero.
    Metadata records actual file locations rather than inferring episode/file identity.
    """
    def __init__(self, root, info):
        self.root, self.info = Path(root), info
        self.data_writer = None
        self.file_number, self.file_bytes = 0, 0
        self.episode_buffer, self.metadata_file_number = [], 0
        values = sum(int(np.prod(spec['shape'])) if spec['dtype'] not in {'image', 'video', 'string'} else 3
                     for spec in info['features'].values())
        # Nested depth statistics can contain hundreds of thousands of values
        # per episode. Budget Python-list storage instead of assuming small vectors.
        self.metadata_rows = max(1, min(1000, (64 * 1024**2) // max(1, values * 4 * 32)))
        self.meta_writer = None
        self.copied_videos = {}
        self.video_alignment_proofs = []

    def copy_video_source(self, camera, source, start, stop, timestamp_scale=1, timestamp_grid=None):
        import errno
        import os
        import shutil
        key = (camera, source)
        if key not in self.copied_videos:
            number = sum(c == camera for c, _ in self.copied_videos)
            chunk, file = divmod(number, self.info['chunks_size'])
            target = shard_path(self.root, self.info['video_path'], chunk, file, camera)
            target.parent.mkdir(parents=True, exist_ok=True)
            if timestamp_grid is not None:
                if timestamp_scale != 1:
                    raise ValueError('Timestamp grid cannot be combined with timebase scaling')
                from .timing import align_video_timestamps
                proof = align_video_timestamps(source, target, self.info['fps'], timestamp_grid)
                self.video_alignment_proofs.append({'camera': camera, 'source': source, **proof})
            elif timestamp_scale != 1:
                from .timing import retime_video
                retime_video(source, target, timestamp_scale, self.info['fps']*timestamp_scale)
            else:
                # copy_shards never changes compressed video bytes. Reuse
                # immutable source files on the same filesystem, as the
                # compaction path already does, and copy across filesystems.
                try:
                    os.link(source, target)
                except OSError as exc:
                    if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES,
                                         errno.ENOTSUP, errno.EMLINK}:
                        raise
                    shutil.copyfile(source, target)
                if target.stat().st_size != Path(source).stat().st_size:
                    raise ValueError('Copied source video size mismatch')
            self.copied_videos[key] = (chunk, file)
        chunk, file = self.copied_videos[key]
        prefix = f'videos/{camera}/'
        return {prefix+'chunk_index': chunk, prefix+'file_index': file, prefix+'from_timestamp': start, prefix+'to_timestamp': stop}

    def write_data(self, table, episode_index, global_index):
        limit = self.info["data_files_size_in_mb"] * 1024 ** 2
        if self.data_writer and self.file_bytes + table.nbytes > limit:
            self.data_writer.close()
            self.data_writer = None
            self.file_number += 1
            self.file_bytes = 0
        chunk, file = divmod(self.file_number, self.info["chunks_size"])
        path = shard_path(self.root, self.info["data_path"], chunk, file)
        if self.data_writer is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.data_writer = pq.ParquetWriter(path, table.schema, compression="snappy")
        from .io import parquet_batches
        for batch in parquet_batches(table):
            self.data_writer.write_table(batch, row_group_size=len(batch))
        self.file_bytes += table.nbytes
        return {"data/chunk_index": chunk, "data/file_index": file, "dataset_from_index": global_index, "dataset_to_index": global_index + len(table)}

    def video_target(self, camera, episode_index, length):
        chunk, file = divmod(episode_index, self.info["chunks_size"])
        path = shard_path(self.root, self.info["video_path"], chunk, file, camera)
        prefix = f"videos/{camera}/"
        return path, {prefix + "chunk_index": chunk, prefix + "file_index": file,
                      prefix + "from_timestamp": 0.0, prefix + "to_timestamp": length / self.info["fps"]}

    def write_episode(self, episode, stats, location):
        chunk, file = divmod(self.metadata_file_number, self.info["chunks_size"])
        row = {**episode, **location, "meta/episodes/chunk_index": chunk, "meta/episodes/file_index": file}
        for field, values in stats.items():
            for key, value in values.items():
                row[f"stats/{field}/{key}"] = value
        self.episode_buffer.append(row)
        if len(self.episode_buffer) >= self.metadata_rows:
            self.flush_metadata()

    def flush_metadata(self):
        if not self.episode_buffer:
            return
        chunk, file = divmod(self.metadata_file_number, self.info["chunks_size"])
        path = shard_path(self.root, EPISODES_PATH, chunk, file)
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(self.episode_buffer), path)
        self.episode_buffer.clear()
        self.metadata_file_number += 1

    def close(self):
        if self.data_writer:
            self.data_writer.close()
            self.data_writer = None
        self.flush_metadata()
        if self.metadata_file_number == 0:
            schema = pa.schema([("episode_index", pa.int64()), ("length", pa.int64()), ("tasks", pa.list_(pa.string())), ("data/chunk_index", pa.int64()), ("data/file_index", pa.int64()), ("dataset_from_index", pa.int64()), ("dataset_to_index", pa.int64()), ("meta/episodes/chunk_index", pa.int64()), ("meta/episodes/file_index", pa.int64())])
            path = shard_path(self.root, EPISODES_PATH, 0, 0)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist([], schema=schema), path)
