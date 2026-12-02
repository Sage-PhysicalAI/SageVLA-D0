"""LeRobot v3.0/v2.1 adapter. Physical paths always come from metadata."""
from copy import deepcopy
from dataclasses import replace
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .types import EpisodeRef
from .transforms import derived_feature

DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
FORMAT_FIELDS = ("timestamp", "frame_index", "episode_index", "index", "task_index")
_SHARD_CACHE = {}
_PARQUET_CACHE = {}
_SHARD_CACHE_BYTES = 512 * 1024 ** 2
_PARQUET_ROW_GROUP_BYTES = 64 * 1024 ** 2


def parquet_batches(table):
    """Bound decoded row groups, including embedded PNGs with uneven sizes.

    A nested binary column cannot be decoded when a single row group exceeds
    Arrow's 2 GiB binary-offset limit. Keep original types and frame order.
    """
    rows = max(1, min(65536, int(_PARQUET_ROW_GROUP_BYTES * len(table) / max(1, table.nbytes))))
    for start in range(0, len(table), rows):
        pending = [table.slice(start, rows)]
        while pending:
            batch = pending.pop()
            if batch.nbytes > _PARQUET_ROW_GROUP_BYTES and len(batch) > 1:
                half = len(batch) // 2
                pending.extend([batch.slice(half), batch.slice(0, half)])
            else:
                yield batch


def write_parquet(table, path):
    with pq.ParquetWriter(path, table.schema, compression="snappy") as writer:
        for batch in parquet_batches(table):
            writer.write_table(batch, row_group_size=len(batch))


def json_read(path):
    return json.loads(Path(path).read_text())


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name + '-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def jsonl_read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def jsonl_write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def safe_path(root, template, episode, chunks_size, camera=None):
    values = {"episode_index": episode, "episode_chunk": episode // chunks_size, "video_key": camera}
    path = (Path(root) / template.format(**values)).resolve()
    if Path(root).resolve() not in path.parents:
        raise ValueError("Dataset metadata path escapes dataset root")
    return path


def video_path(dataset, info, episode, camera):
    if not info.get("video_path"):
        raise ValueError("Missing video_path in metadata")
    if info["codebase_version"] == "v3.0":
        from .io_v3 import shard_path
        row = info["_episodes"][str(episode)]
        chunk, file = row.get(f"videos/{camera}/chunk_index"), row.get(f"videos/{camera}/file_index")
        if chunk is None or file is None:
            return Path(dataset["input"]) / ".missing-video" / str(episode) / camera
        return shard_path(dataset["input"], info["video_path"], chunk, file, camera)
    return safe_path(dataset["input"], info["video_path"], episode, info["chunks_size"], camera)


def _episode_and_task_metadata(root, version):
    if version == "v3.0":
        from .io_v3 import episode_metadata, task_metadata
        return episode_metadata(root, include_stats=False), task_metadata(root)
    return jsonl_read(root / "meta/episodes.jsonl"), jsonl_read(root / "meta/tasks.jsonl")


def inspect_dataset(dataset):
    from .config import ConfigError
    root = Path(dataset["input"])
    try:
        info = json_read(root / "meta/info.json")
        expected_version = "v3.0" if dataset.get("lerobot_version", "v3") in {"v3", "v3.0"} else "v2.1"
        if info.get("codebase_version") != expected_version:
            raise ConfigError(f"{dataset['id']}: configured {expected_version}, metadata declares {info.get('codebase_version')!r}. Set lerobot_version explicitly to match the input.")
        if not isinstance(info.get("features"), dict) or not info["features"]:
            raise ConfigError("meta/info.json: features must be a nonempty mapping")
        from .config import number
        number(info.get("fps"), "metadata.fps", 0.001)
        if expected_version == 'v3.0':
            # V3 locations carry explicit chunk/file indices. Missing chunk
            # capacity does not affect reads; use the standard writer capacity.
            info.setdefault('chunks_size', 1000)
        number(info.get("chunks_size"), "metadata.chunks_size", 1, integer=True)
        if expected_version == "v3.0":
            for name, default in [("data_files_size_in_mb", 100), ("video_files_size_in_mb", 200)]:
                info.setdefault(name, default)
                number(info[name], "metadata." + name, 0.000001)
        if not isinstance(info.get("data_path"), str):
            raise ConfigError("meta/info.json: data_path is required")
        for field, spec in info["features"].items():
            if spec.get("dtype") in {'image', 'video'} and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", field):
                raise ConfigError(f"Unsafe camera field name: {field}")
            if not isinstance(spec.get("shape"), list) or not spec["shape"] or any(type(x) is not int or x < 1 for x in spec["shape"]):
                raise ConfigError(f"{field}: invalid metadata shape")
            if spec.get("dtype") not in {"video", "image", "string"}:
                np.dtype(spec.get("dtype"))
        # Some exporters omit bookkeeping feature declarations even though the
        # columns exist. Verify the stored type before restoring that declaration.
        first_data = next((root/'data').rglob('*.parquet'), None)
        if first_data and set(FORMAT_FIELDS) - set(info['features']):
            stored = pq.read_schema(first_data)
            for field in FORMAT_FIELDS:
                if field not in info['features'] and field in stored.names:
                    dtype = np.dtype(stored.field(field).type.to_pandas_dtype()).name
                    info['features'][field] = {'dtype': dtype, 'shape': [1], 'names': None}
        episodes, tasks_list = _episode_and_task_metadata(root, expected_version)
        episodes.sort(key=lambda row: row["episode_index"])
        task_remaps = {}
        if 'Dexora' in root.parts and (root / 'meta/episode_instruction_mapping.jsonl').is_file():
            from .dexora import episode_tasks
            tasks_list, task_remaps = episode_tasks(root, episodes, tasks_list)
        tasks = {row["task_index"]: row["task"] for row in tasks_list}
        if len(tasks) != len(tasks_list) or any(type(i) is not int or i < 0 or not isinstance(t, str) for i, t in tasks.items()):
            raise ConfigError("Invalid or duplicate task indices")
        ids = [row["episode_index"] for row in episodes]
        if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
            raise ConfigError("Invalid or duplicate episode indices")
        if info.get("total_episodes") != len(episodes) or info.get("total_frames") != sum(row["length"] for row in episodes):
            raise ConfigError("Episode counts in info.json and episodes.jsonl are inconsistent")
        refs = []
        task_texts = set(tasks.values())
        aliases = {r.get('episode_id'): r['task'] for r in tasks_list if r.get('episode_id')}
        for row in episodes:
            number(row["length"], "episode.length", 1, integer=True)
            if any(t not in task_texts for t in row.get("tasks", [])):
                # HRDexDB keeps its source episode ID in the metadata task list,
                # while tasks.parquet contains instructions and matching episode_id.
                if not aliases or any(t not in task_texts and t not in aliases for t in row.get('tasks', [])):
                    raise ConfigError("Episode refers to an unknown task")
                row['tasks'] = [aliases.get(t, t) for t in row['tasks']]
            if expected_version == "v2.1":
                refs.append(EpisodeRef(dataset["id"], row["episode_index"], safe_path(root, info["data_path"], row["episode_index"], info["chunks_size"]), row["length"], tuple(row.get("tasks", []))))
        if expected_version == "v3.0":
            from .io_v3 import references
            refs = references(dataset, info, episodes)
            info["_episodes"] = {str(row["episode_index"]): {key: value for key, value in row.items() if not key.startswith("stats/")} for row in episodes}
        if task_remaps:
            refs = [replace(ref, task_index_remap=task_remaps[ref.episode_index]) for ref in refs]
    except (OSError, KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, ConfigError):
            raise
        raise ConfigError(f"{dataset['id']}: invalid LeRobot metadata: {exc}") from exc
    features = deepcopy(info["features"])
    check_available = set(features)
    for transform in dataset["transforms"]:
        if transform["name"] != "derive":
            continue
        p = transform["params"]
        if p["output"] in features:
            raise ConfigError(f"Derived output conflicts with existing field: {p['output']}")
        if any(field not in features for field in p["inputs"]):
            raise ConfigError(f"Derived input not available in list order: {p['inputs']}")
        if p["stage"] == "check" and any(field not in check_available for field in p["inputs"]):
            raise ConfigError("Check-derived field depends on an output-only field")
        features[p["output"]] = derived_feature(transform)
        if p["stage"] == "check":
            check_available.add(p["output"])
    used_signals = set()
    for rule in dataset["rules"]:
        p = rule["params"]
        used_signals.update(p[key] for key in ["signal", "state_signal", "action_signal", "eef_signal", "joint_signal", "companion_signal"] if p.get(key))
        used_signals.update(p.get("guard_signals", []))
        if rule['name'] == 'robust_boundary_static':
            used_signals.update(p['signals'])
        if rule["name"] == "numeric_validity" and p["fields"] != "required":
            if any(field not in check_available for field in p["fields"]):
                raise ConfigError("numeric_validity references unknown or output-only fields")
    for name in used_signals:
        spec = dataset["schema"][name]
        field = spec["field"]
        if field not in check_available:
            raise ConfigError(f"Signal {name}: missing or output-only field {field}")
        if max(spec["dims"]) >= int(np.prod(features[field]["shape"])):
            raise ConfigError(f"Signal {name}: dimension out of bounds")
    cameras = [key for key, spec in features.items() if spec["dtype"] in {'video', 'image'}]
    for rule in dataset["rules"]:
        from .filters import REGISTRY
        if REGISTRY[rule["name"]].stage == "video":
            if "images" not in dataset["schema"]:
                raise ConfigError("Video checks require schema.images color_space and pixel_range")
            candidates = cameras if rule['name'] == 'decode_failure' else [c for c in cameras if features[c]['dtype'] == 'video' or features[c]['shape'][-1] == 3]
            selected = candidates if rule["params"]["cameras"] == "all" else rule["params"]["cameras"]
            if not selected or set(selected) - set(cameras):
                raise ConfigError(f"{rule['id']}: unknown or empty camera selection")
            if rule['name'] != 'decode_failure' and rule['params']['cameras'] != 'all' and any(
                    features[c]['dtype'] == 'image' and features[c]['shape'][-1] != 3 for c in selected):
                raise ConfigError(f"{rule['id']}: depth/grayscale images support decode_failure; RGB quality thresholds require three channels")
    for transform in dataset["transforms"]:
        if transform["name"] in {"resize", "color_space", "swap_red_blue"}:
            p = transform["params"]
            if p["cameras"] != "all" and set(p["cameras"]) - set(cameras):
                raise ConfigError("Image transform references unknown cameras")
            selected = cameras if p['cameras'] == 'all' else p['cameras']
            if any(features[c]['dtype'] == 'image' for c in selected):
                raise ConfigError('Embedded image pixel transforms are not supported; retain encoded image bytes')
            if transform["name"] == "resize":
                for camera, field in p["intrinsics"].items():
                    if camera not in cameras or field not in features or features[field]["shape"] != [3, 3]:
                        raise ConfigError("resize.intrinsics requires known camera and 3x3 field")
                for spec in dataset["schema"].values():
                    camera = spec.get("intrinsics_for")
                    if camera and (p["cameras"] == "all" or camera in p["cameras"]) and p["intrinsics"].get(camera) != spec["field"]:
                        raise ConfigError(f"Resize must update declared intrinsics for {camera}")
    if set(dataset["output"]["drop_fields"]) - set(features):
        raise ConfigError("output.drop_fields contains unknown fields")
    if dataset["output"]["terminal_action"] == "zero" and "action" not in features:
        raise ConfigError("terminal_action: zero requires an action field")
    return info, refs, tasks


def _parquet_entry(path):
    # Keep one open footer: a shard with thousands of row groups can have tens
    # of MB of metadata. Reopening it for every episode dominates validation.
    stat = path.stat()
    signature = (str(path), stat.st_mtime_ns, stat.st_size)
    entry = _PARQUET_CACHE.get(signature)
    if entry is None:
        for previous in _PARQUET_CACHE.values():
            previous['file'].close()
        _PARQUET_CACHE.clear()
        _SHARD_CACHE.clear()
        entry = {'file': pq.ParquetFile(path), 'sizes': {}, 'ranges': None}
        _PARQUET_CACHE[signature] = entry
    return signature, entry


def _selected_bytes(entry, columns):
    key = None if columns is None else tuple(columns)
    if key not in entry['sizes']:
        metadata = entry['file'].metadata
        if columns is None:
            size = sum(metadata.row_group(i).total_byte_size for i in range(metadata.num_row_groups))
        else:
            leaves = []
            if metadata.num_row_groups:
                group = metadata.row_group(0)
                leaves = [i for i in range(group.num_columns) if any(
                    group.column(i).path_in_schema == name or
                    group.column(i).path_in_schema.startswith(name + '.') for name in columns)]
            size = sum(max(0, metadata.row_group(i).column(j).total_uncompressed_size)
                       for i in range(metadata.num_row_groups) for j in leaves)
        entry['sizes'][key] = size
    return entry['sizes'][key]


def _episode_row_groups(entry, start, stop):
    if entry['ranges'] is None:
        metadata = entry['file'].metadata
        ranges = []
        for i in range(metadata.num_row_groups):
            group = metadata.row_group(i)
            column = next((group.column(j) for j in range(group.num_columns)
                           if group.column(j).path_in_schema == 'index'), None)
            stats = column.statistics if column is not None else None
            # Missing statistics are read conservatively rather than guessed.
            ranges.append((stats.min, stats.max) if stats is not None and stats.has_min_max else None)
        entry['ranges'] = ranges
    return [i for i, bounds in enumerate(entry['ranges'])
            if bounds is None or (bounds[0] < stop and bounds[1] >= start)]


def _remap_episode_tasks(table, ref):
    if ref.task_index_remap and 'task_index' in table.column_names:
        ids = table['task_index'].to_pylist()
        if set(ids) - ref.task_index_remap.keys():
            raise ValueError(f'Dexora annotation does not match stored action: episode {ref.episode_index}')
        table = replace_column(table, 'task_index', [ref.task_index_remap[i] for i in ids])
    return table


def read_episode(ref, columns=None):
    # A physical Parquet file may hold more than one episode: filter at the adapter boundary.
    signature, entry = _parquet_entry(ref.path)
    file = entry['file']
    schema = file.schema_arrow
    selected = None if columns is None else [c for c in columns if c in schema.names]
    if selected is not None and "episode_index" in schema.names and "episode_index" not in selected:
        selected.append("episode_index")
    if ref.data_from_index is not None and 'index' in schema.names:
        # Small shards are reused whole. Large image/depth shards read only
        # overlapping row groups, with the same exact global-index slicing.
        if selected is not None and 'index' not in selected:
            selected.append('index')
        key = (*signature, tuple(selected) if selected else None)
        cached = _SHARD_CACHE.get(key)
        if cached is None:
            whole_shard = _selected_bytes(entry, selected) <= _SHARD_CACHE_BYTES
            if whole_shard:
                table = file.read(columns=selected, use_threads=False)
            else:
                groups = _episode_row_groups(entry, ref.data_from_index, ref.data_to_index)
                # Reading several individually bounded groups together can
                # exceed Arrow's binary-offset limit inside an image struct.
                # Keep each group's nested arrays chunked when joining them.
                tables = [file.read_row_group(group, columns=selected, use_threads=False)
                          for group in groups]
                table = pa.concat_tables(tables) if tables else pa.Table.from_batches(
                    [], schema=schema if selected is None else pa.schema(
                        [schema.field(name) for name in selected], metadata=schema.metadata))
            if whole_shard:
                # Dictionary encoding can make footer estimates smaller than
                # the decoded Arrow table. Use the measured size next time.
                size_key = None if selected is None else tuple(selected)
                entry['sizes'][size_key] = max(entry['sizes'][size_key], table.nbytes)
            index = table['index'].combine_chunks().to_numpy(zero_copy_only=False)
            # Conservatively read groups without stats may be separated by
            # skipped groups outside this episode. Those gaps are expected.
            steps = np.diff(index)
            if len(steps) and (np.any(steps <= 0) or (whole_shard and np.any(steps != 1))):
                raise ValueError(f'Non-contiguous v3 shard index: {ref.path}')
            cached = (table, index)
            if whole_shard and table.nbytes <= _SHARD_CACHE_BYTES:
                _SHARD_CACHE.clear()
                _SHARD_CACHE[key] = cached
        table, index = cached
        a, b = np.searchsorted(index, [ref.data_from_index, ref.data_to_index])
        if b - a > 1 and not np.all(np.diff(index[a:b]) == 1):
            raise ValueError(f'Non-contiguous v3 episode index: {ref.path}')
        return _remap_episode_tasks(table.slice(int(a), int(b - a)), ref)
    filters = [("index", ">=", ref.data_from_index), ("index", "<", ref.data_to_index)] if ref.data_from_index is not None and "index" in schema.names else None
    if filters is None and "episode_index" in schema.names:
        filters = [("episode_index", "=", ref.episode_index)]
    table = pq.read_table(ref.path, columns=selected, filters=filters)
    if "episode_index" in table.column_names and ref.data_from_index is None:
        table = table.filter(pc.equal(table["episode_index"], ref.episode_index))
    return _remap_episode_tasks(table, ref)


def output_info(source, dataset):
    info = deepcopy(source)
    from .timing import output_fps
    info['fps'] = output_fps(dataset, source['fps'])
    for spec in info['features'].values():
        if spec['dtype'] == 'video' and spec.get('info'):
            spec['info']['video.fps'] = info['fps']
    info.pop("_episodes", None)
    if dataset["lerobot_version"] == "v3":
        from .io_v3 import DATA_PATH as v3_data, VIDEO_PATH as v3_video
        info.update(codebase_version="v3.0", chunks_size=1000, data_path=v3_data, video_path=v3_video)
        info.setdefault("data_files_size_in_mb", 100)
        info.setdefault("video_files_size_in_mb", 200)
    else:
        info.update(codebase_version="v2.1", chunks_size=1000, data_path=DATA_PATH, video_path=VIDEO_PATH)
    for transform in dataset["transforms"]:
        if transform["name"] == "derive":
            info["features"][transform["params"]["output"]] = derived_feature(transform)
    for field in dataset["output"]["drop_fields"]:
        info["features"].pop(field, None)
    for transform in dataset["transforms"]:
        if transform["name"] not in {"resize", "color_space"}:
            continue
        p = transform["params"]
        for camera, spec in info["features"].items():
            if spec["dtype"] != "video" or (p["cameras"] != "all" and camera not in p["cameras"]):
                continue
            if transform["name"] == "resize":
                spec["shape"] = [p["height"], p["width"], 3]
    if not any(s["dtype"] == "video" for s in info["features"].values()):
        info["video_path"] = None
    return info


def replace_column(table, field, values):
    array = pa.array(values, type=table[field].type)
    return table.set_column(table.column_names.index(field), field, array)


def encoded_image(value, root):
    """Resolve image references inside the current dataset after a source move."""
    if not isinstance(value, dict):
        raise ValueError('Image value must contain bytes or a path')
    if value.get('bytes'):
        return value['bytes']
    raw = value.get('path')
    if not isinstance(raw, str) or not raw:
        raise ValueError('Image has neither bytes nor path')
    root = Path(root).resolve()
    path = Path(raw)
    if path.is_absolute():
        try:
            relative = path.relative_to(root)
        except ValueError:
            if 'images' not in path.parts:
                raise ValueError(f'Image path is outside dataset and cannot be relocated: {raw}')
            relative = Path(*path.parts[path.parts.index('images'):])
    else:
        relative = path
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError(f'Image path escapes dataset: {raw}')
    return path.read_bytes()


def materialize_images(table, dataset, info, skip_statistics=()):
    """Make retained path images portable; preserve encoded bytes and bit depth."""
    import cv2
    stats = {}
    for field, spec in info['features'].items():
        if spec['dtype'] != 'image' or field not in table.column_names:
            continue
        values = table[field].to_pylist()
        converted, moments = [], StatsAccumulator()
        for value in values:
            content = encoded_image(value, dataset['input'])
            converted.append({'bytes': content, 'path': None})
            if spec['shape'][-1] != 3 and field not in skip_statistics:
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_UNCHANGED)
                if image is None:
                    raise ValueError(f'{field}: invalid image bytes')
                if image.ndim == 2:
                    image = image[..., None]
                if list(image.shape) != spec['shape']:
                    raise ValueError(f'{field}: image shape {image.shape} != metadata {spec["shape"]}')
                image = image.astype(np.float64)
                row = {'mean': image.mean(axis=(0, 1)), 'std': image.std(axis=(0, 1)),
                       'min': image.min(axis=(0, 1)), 'max': image.max(axis=(0, 1))}
                moments.update({field: {**{key: value.reshape(-1, 1, 1).tolist() for key, value in row.items()}, 'count': [1]}})
        table = replace_column(table, field, converted)
        stats.update(moments.result())
    return table, stats


def column_numpy(column):
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
    shape = [len(column)]
    leaf = column
    while pa.types.is_fixed_size_list(leaf.type) or pa.types.is_list(leaf.type) or pa.types.is_large_list(leaf.type):
        if leaf.null_count:
            raise ValueError('Nested numeric list contains null rows')
        if pa.types.is_fixed_size_list(leaf.type):
            size = leaf.type.list_size
            begin, count = leaf.offset * size, len(leaf) * size
        else:
            offsets = leaf.offsets.to_numpy(zero_copy_only=False)
            sizes = np.diff(offsets)
            size = int(sizes[0]) if len(sizes) else 0
            if np.any(sizes != size):
                raise ValueError('Nested numeric rows have inconsistent shape')
            begin, count = int(offsets[0]), int(offsets[-1] - offsets[0])
        shape.append(size)
        leaf = leaf.values.slice(begin, count)
    if len(shape) > 1:
        return leaf.to_numpy(zero_copy_only=False).reshape(shape)
    return column.to_numpy(zero_copy_only=False)


def numeric_stats(table, features):
    result = {}
    for field in table.column_names:
        if field not in features or features[field]["dtype"] in {"image", "video", "string"}:
            continue
        data = column_numpy(table[field]).astype(np.float64, copy=False)
        if not np.isfinite(data).all():
            raise ValueError(f"Output {field} has nonfinite values")
        stats = {"min": data.min(axis=0), "max": data.max(axis=0), "mean": data.mean(axis=0), "std": data.std(axis=0)}
        result[field] = {key: np.atleast_1d(value).tolist() for key, value in stats.items()}
        result[field]["count"] = [len(data)]
    return result


class StatsAccumulator:
    """Weighted population moments retain one array per field, across all episodes."""
    def __init__(self):
        self.fields = {}

    def update(self, stats):
        for field, row in stats.items():
            count = int(row['count'][0])
            mean, std, low, high = [np.asarray(row[key], dtype=np.float64) for key in ['mean', 'std', 'min', 'max']]
            previous = self.fields.get(field)
            if previous is None:
                self.fields[field] = {'count': count, 'mean': mean, 'm2': std**2 * count, 'min': low, 'max': high}
                continue
            total = previous['count'] + count
            delta = mean - previous['mean']
            previous['m2'] += std**2 * count + delta**2 * previous['count'] * count / total
            previous['mean'] += delta * count / total
            previous['min'] = np.minimum(previous['min'], low)
            previous['max'] = np.maximum(previous['max'], high)
            previous['count'] = total

    def result(self):
        result = {}
        for field, row in self.fields.items():
            result[field] = {key: row[key].tolist() for key in ['min', 'max', 'mean']}
            result[field].update(std=np.sqrt(np.maximum(0, row['m2'] / row['count'])).tolist(), count=[row['count']])
        return result


def aggregate_stats(stats_list):
    accumulator = StatsAccumulator()
    for stats in stats_list:
        accumulator.update(stats)
    return accumulator.result()


def _checked_output_episodes(root, info, episodes, task_ids):
    """Read each output table once and yield its metadata and referenced task IDs."""
    fields = {key for key, spec in info["features"].items() if spec["dtype"] != "video"}
    total = 0
    for row in episodes:
        episode = row["episode_index"]
        length = row["length"]
        if info["codebase_version"] == "v3.0":
            from .io_v3 import shard_path
            start, stop = row["dataset_from_index"], row["dataset_to_index"]
            if start != total or stop != total + length:
                raise ValueError("Output global episode boundaries mismatch")
            path = shard_path(root, info["data_path"], row["data/chunk_index"], row["data/file_index"])
            table = read_episode(EpisodeRef("output", episode, path, length, (), start, stop))
        else:
            table = pq.read_table(safe_path(root, info["data_path"], episode, info["chunks_size"]))
        if len(table) != length or set(table.column_names) != fields:
            raise ValueError("Output length/schema mismatch")
        for field, expected in (
            ("frame_index", np.arange(length)),
            ("index", np.arange(total, total + length)),
            ("episode_index", np.full(length, episode)),
        ):
            if not np.array_equal(np.asarray(table[field]), expected):
                raise ValueError(f"Output {field} mismatch")
        if not np.allclose(np.asarray(table["timestamp"]), np.arange(length) / info["fps"], atol=1e-5):
            raise ValueError("Output timestamps mismatch")
        referenced = set(table["task_index"].to_pylist())
        if referenced - task_ids:
            raise ValueError("Unknown output task_index")
        numeric_stats(table, info["features"])
        total += length
        yield row, referenced
    if total != info["total_frames"]:
        raise ValueError("Output total_frames invalid")


def validate_output_tables(root, info):
    root = Path(root)
    episodes, task_rows = _episode_and_task_metadata(root, info["codebase_version"])
    tasks = {row["task_index"]: row["task"] for row in task_rows}
    if len(tasks) != len(task_rows):
        raise ValueError("Duplicate output task indices")
    for episode, ids in _checked_output_episodes(root, info, episodes, tasks.keys()):
        if {tasks[i] for i in ids} != set(episode.get("tasks", [])):
            raise ValueError("Output episode instructions differ from frame task indices")


def validate_output(root, info):
    from .video import validate_video
    from .io_v3 import shard_path

    root = Path(root)
    episodes, task_rows = _episode_and_task_metadata(root, info["codebase_version"])
    if len(episodes) != info["total_episodes"]:
        raise ValueError("Output metadata counts mismatch")
    task_ids = {row["task_index"] for row in task_rows}
    for row, _ in _checked_output_episodes(root, info, episodes, task_ids):
        for camera, spec in info["features"].items():
            if spec["dtype"] != "video":
                continue
            if info["codebase_version"] == "v3.0":
                key = f"videos/{camera}/"
                path = shard_path(root, info["video_path"], row[key + "chunk_index"], row[key + "file_index"], camera)
                validate_video(path, row["length"], info["fps"], spec["shape"], row[key + "from_timestamp"], row[key + "to_timestamp"])
            else:
                path = safe_path(root, info["video_path"], row["episode_index"], info["chunks_size"], camera)
                validate_video(path, row["length"], info["fps"], spec["shape"])
