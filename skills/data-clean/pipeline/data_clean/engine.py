"""One execution entry and one episode workflow for CLI and services."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import multiprocessing
import os
from pathlib import Path
import platform
import resource
import shutil
import tempfile
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from . import __version__
from .config import load_config, ConfigError
from .context import EpisodeContext
from .filters import REGISTRY, evaluate
from .filters.validity import check_structure, evaluate as validity
from .io import (inspect_dataset, read_episode, video_path, output_info, replace_column,
                 numeric_stats, StatsAccumulator, safe_path, json_write,
                 jsonl_write, write_parquet, FORMAT_FIELDS)
from .report import dataset_summary, write_episode_reports, write_problem_paths
from .statistics import prepare
from .transforms import apply_derived, prepare_prompts, update_intrinsics
from .types import EpisodeRef, EpisodeResult, RuleResult, merge_results, contiguous_ranges
from .video import collect, encode_segment, validate_video

_WORKER = {}


class RunFailed(RuntimeError):
    def __init__(self, summary):
        self.summary = summary
        super().__init__(f"Cleaning task failed; report: {summary['output_dir']}")


def preflight(config):
    config = load_config(config)
    output = Path(config["run"]["output_dir"])
    if output.exists():
        raise ConfigError(f"Output already exists: {output}. Choose a new output_dir.")
    inputs = {}
    for dataset in config["datasets"]:
        info, refs, tasks = inspect_dataset(dataset)
        if 'episodes' in dataset:
            requested = set(dataset['episodes'])
            unknown = requested - {r.episode_index for r in refs}
            if unknown:
                raise ConfigError(f"Unknown source episodes: {sorted(unknown)}")
            refs = [r for r in refs if r.episode_index in requested]
        inputs[dataset["id"]] = {"info": info, "refs": refs, "tasks": tasks}
    return config, inputs


def _init_worker(config, inputs, statistics, temporary):
    global _WORKER
    _WORKER = {"config": config, "inputs": inputs, "statistics": statistics, "temporary": temporary,
               "datasets": {d["id"]: d for d in config["datasets"]}}
    import cv2
    cv2.setNumThreads(config["run"]["native_threads_per_worker"])
    from threadpoolctl import threadpool_limits
    _WORKER["thread_limit"] = threadpool_limits(limits=config["run"]["native_threads_per_worker"])
    # Native thread environment is also set by the parent before process spawn.
    np.random.seed(config["run"]["seed"])


def _automatic(rule_id, name, params=None, on_hit="drop_episode"):
    return {"id": rule_id, "name": name, "params": params or {}, "on_hit": on_hit, "on_unable": "report"}


def _selected_columns(dataset, info, dry_run):
    if not dry_run:
        return None
    columns = set(FORMAT_FIELDS) | set(dataset["required_fields"])
    for rule in dataset["rules"]:
        p = rule["params"]
        if REGISTRY[rule['name']].stage == 'video':
            selected = [field for field, spec in info['features'].items() if spec['dtype'] == 'image'] if p['cameras'] == 'all' else p['cameras']
            columns.update(field for field in selected if info['features'][field]['dtype'] == 'image')
        for name in ["signal", "state_signal", "action_signal", "eef_signal", "joint_signal", "companion_signal"]:
            if p.get(name):
                columns.add(dataset["schema"][p[name]]["field"])
        for signal in p.get("guard_signals", []):
            columns.add(dataset["schema"][signal]["field"])
        if rule['name'] == 'robust_boundary_static':
            columns.update(dataset['schema'][signal]['field'] for signal in p['signals'])
        if rule["name"] == "numeric_validity" and p["fields"] != "required":
            columns.update(p["fields"])
    if dataset.get("synchronization"):
        columns.add(dataset["synchronization"]["frame_id_field"])
    for transform in dataset["transforms"]:
        if transform["name"] == "derive" and transform["params"]["stage"] == "check":
            columns.update(transform["params"]["inputs"])
    return sorted(columns - {f for f, spec in info["features"].items() if spec["dtype"] == "video"})


def _process_episode(ref):
    config, dataset = _WORKER["config"], _WORKER["datasets"][ref.dataset_id]
    run_config = config["run"]
    info = _WORKER["inputs"][ref.dataset_id]["info"]
    from .timing import minimum_segment_frames, output_fps
    minimum = minimum_segment_frames(dataset, info['fps'])
    temp = Path(_WORKER["temporary"]) / ref.dataset_id / f"source_{ref.episode_index:06d}"
    results = []
    metrics = {"source_reads": 0, "encode_s": 0.0, "write_s": 0.0}
    started, stage, active_rule_id = time.perf_counter(), "read", None
    try:
        temp.mkdir(parents=True, exist_ok=False)
        read_started = time.perf_counter()
        columns = _selected_columns(dataset, info, run_config["dry_run"])
        table = read_episode(ref, columns)
        metrics["source_reads"] = 1
        metrics["read_s"] = time.perf_counter() - read_started
        context = EpisodeContext(ref, table, dataset, info, _WORKER["statistics"][ref.dataset_id])
        # For dry runs, structural checks apply only to selected columns plus required fields.
        base_info = info
        if columns is not None:
            base_info = deepcopy(info)
            base_info["features"] = {k: v for k, v in info["features"].items() if k in columns or v["dtype"] == "video"}
            context.info = base_info
        stage = "structure"
        issues = check_structure(context)
        structural = RuleResult("__structure", "hit" if issues else "passed", "; ".join(issues) if issues else None, bool(issues), metrics={"issues": issues})
        results.append(structural)
        from .synchronization import all_zero_arm, check_time, split_gaps, mapping_integrity
        zero_arm = all_zero_arm(context)
        if zero_arm is not None:
            results.append(zero_arm)
        mapping = mapping_integrity(context) if not structural.drop_episode and not (zero_arm is not None and zero_arm.drop_episode) else None
        if mapping is not None:
            results.append(mapping)
        if structural.drop_episode or (zero_arm is not None and zero_arm.drop_episode) or (mapping is not None and mapping.drop_episode):
            results.extend(RuleResult(r["id"], "not_run", "Invalid source structure") for r in dataset["rules"])
            segments = []
            merged = {"removed_frames": context.length}
        else:
            stage = "check_transforms"
            table = apply_derived(table, dataset["transforms"], "check")
            context = EpisodeContext(ref, table, dataset, info, _WORKER["statistics"][ref.dataset_id])
            context.cameras = [camera for camera, spec in info["features"].items() if (spec['dtype'] == 'image' and camera in table.column_names) or (spec["dtype"] == "video" and video_path(dataset, info, ref.episode_index, camera).is_file())]
            rules_started = time.perf_counter()
            # Output numerical validity is mandatory; dry runs check enabled numeric fields.
            numeric_fields = [field for field in table.column_names if (field in info["features"] and info["features"][field]["dtype"] not in {"string", "video", "image"}) and field not in dataset["output"]["drop_fields"]]
            results.append(validity(context, _automatic("__finite", "numeric_validity", {"fields": numeric_fields, "max_invalid_fraction": 1.0}, "drop_invalid_frames")))
            results.append(check_time(context) if dataset.get("synchronization") else validity(context, _automatic("__time", "timestamps", {"tolerance_s": 0.001}, "drop_invalid_frames")))
            # Unknown task references are a dataset-content defect, not a Python execution failure.
            unknown = set(context.array("task_index").reshape(-1).tolist()) - set(_WORKER["inputs"][ref.dataset_id]["tasks"])
            if unknown:
                results.append(RuleResult("__tasks", "hit", f"Unknown task indices: {sorted(unknown)}", True))
            stage = "rules"
            ordered = sorted(dataset["rules"], key=lambda r: {"base": 0, "motion": 1, "signal": 2, "video": 3}[REGISTRY[r["name"]].stage])
            video_rules = []
            for rule in ordered:
                if REGISTRY[rule["name"]].stage == "video":
                    video_rules.append(rule)
                    continue
                if run_config["diagnostics"] == "fast" and any(r.drop_episode for r in results):
                    results.append(RuleResult(rule["id"], "not_run", "Episode already dropped"))
                else:
                    active_rule_id = rule["id"]
                    if rule['name'] == 'robust_boundary_static' and rule['on_hit'] == 'drop_redundant_frames':
                        result = RuleResult(rule['id'], metrics={'runs': []})
                    elif rule["name"] == "required_fields" and columns is not None:
                        old_info = context.info
                        context.info = base_info
                        result = evaluate(context, rule)
                        context.info = old_info
                    else:
                        result = evaluate(context, rule)
                    results.append(result)
                    active_rule_id = None
            metrics["rules_s"] = time.perf_counter() - rules_started
            stage = "video"
            spool = {}
            drop = any(r.drop_episode for r in results)
            if not drop and run_config['diagnostics'] == 'fast':
                preview_segments, _ = merge_results(results, context.length, minimum)
                if not preview_segments:
                    drop = True
            if drop and run_config["diagnostics"] == "fast":
                results.extend(RuleResult(r["id"], "not_run", "Episode already dropped") for r in video_rules)
            else:
                export = not run_config["dry_run"] and not drop
                video_results, spool, video_metrics = collect(context, video_rules, temp / "frames", export,
                    int(run_config["temp_disk_budget_gb"] * 1024 ** 3 / max(1, run_config["workers"])))
                results.extend(video_results)
                metrics.update(video_metrics)
            stage = "merge"
            # Keep candidate ranges until all gap/boundary edits are known, so
            # the final length gate records every short discarded range.
            segments, merged = merge_results(results, context.length, 1)
            segments = split_gaps(context, segments, 1)
            from .filters.motion import trim_exposed_boundaries
            segments = trim_exposed_boundaries(context, dataset['rules'], results, segments, 1)
            merged['removed_frames'] = context.length - sum(b-a for a,b in segments)
            if dataset["output"]["terminal_action"] == "drop_last":
                segments = [(a, b - 1) for a, b in segments if b - a > 1]
                merged["removed_frames"] = context.length - sum(b - a for a, b in segments)
            from .timing import filter_short_segments
            segments, length_rule = filter_short_segments(segments, minimum)
            results.append(length_rule)
            merged['removed_frames'] = context.length - sum(b - a for a, b in segments)
            metrics["feature_computations"] = context.feature_computations
            if segments and not run_config["dry_run"]:
                stage = "output"
                converted = update_intrinsics(table, dataset["transforms"], {camera: tuple(spec["shape"]) for camera, spec in info["features"].items() if spec["dtype"] == "video"})
                for segment_index, (a, b) in enumerate(segments):
                    write_started = time.perf_counter()
                    segment = converted.slice(a, b - a)
                    segment = apply_derived(segment, dataset["transforms"], "output")
                    segment = segment.drop([f for f in dataset["output"]["drop_fields"] if f in segment.column_names])
                    from .io import materialize_images
                    segment, image_stats = materialize_images(segment, dataset, info, skip_statistics=spool)
                    for camera, stats in image_stats.items():
                        json_write(temp / f'segment_{segment_index:06d}' / (camera+'.stats.json'), stats)
                    segment = replace_column(segment, "frame_index", list(range(b - a)))
                    segment = replace_column(segment, "timestamp", (np.arange(b - a) / output_fps(dataset, info["fps"])).tolist())
                    for field in ["next.done", "next.truncated", "done"]:
                        if field in segment.column_names:
                            values = segment[field].to_pylist()
                            if field != "next.truncated" or b < context.length:
                                values[-1] = [True] if isinstance(values[-1], list) else True
                            segment = replace_column(segment, field, values)
                    if dataset["output"]["terminal_action"] == "zero":
                        values = segment["action"].to_pylist()
                        values[-1] = np.zeros_like(values[-1]).tolist()
                        segment = replace_column(segment, "action", values)
                    write_parquet(segment, temp / f"segment_{segment_index:06d}.parquet")
                    metrics["write_s"] += time.perf_counter() - write_started
                    for camera, frame_spool in spool.items():
                        if 'stats_path' in frame_spool:
                            frame_stats = np.load(frame_spool['stats_path'], mmap_mode='r')[a:b]
                            mean = frame_stats[:, 0].mean(axis=0)
                            stats = {'mean': mean, 'std': np.sqrt(np.maximum(0, frame_stats[:, 1].mean(axis=0) - mean**2)), 'min': frame_stats[:, 2].min(axis=0), 'max': frame_stats[:, 3].max(axis=0)}
                            stats = {key: value.reshape(-1, 1, 1).tolist() for key, value in stats.items()}
                            stats['count'] = [b-a]
                            json_write(temp / f'segment_{segment_index:06d}' / (camera+'.stats.json'), stats)
                        else:
                            metrics["encode_s"] += encode_segment(frame_spool, camera, a, b, temp / f"segment_{segment_index:06d}" / (camera + ".mp4"), context)
                # Source mapping uses original IDs and timestamps, regardless of output timestamp reset.
                rows = []
                for segment_index, (a, b) in enumerate(segments):
                    for frame_index, source_row in enumerate(range(a, b)):
                        rows.append({"segment_index": segment_index, "frame_index": frame_index, "source_episode": ref.episode_index, "source_frame": int(context.array("frame_index")[source_row]), "source_index": int(context.array("index")[source_row]), "source_timestamp": float(context.array("timestamp").reshape(-1)[source_row])})
                pq.write_table(pa.Table.from_pylist(rows), temp / "source_map.parquet")
            shutil.rmtree(temp / "frames", ignore_errors=True)
        stage = "report"
        if run_config["frame_reasons"]:
            rows = []
            for result in results:
                if result.rule_id=='__minimum_segment_frames':
                    rows.extend({'source_episode':ref.episode_index,'rule_id':result.rule_id,'kind':'short_segment',
                        'start':a,'stop':b} for a,b in result.metrics['ranges'])
                for kind in ["invalid", "redundant", "protect"]:
                    mask = getattr(result, kind)
                    if mask is not None:
                        rows.extend({"source_episode": ref.episode_index, "rule_id": result.rule_id, "kind": kind, "start": a, "stop": b} for a, b in contiguous_ranges(mask))
            schema = pa.schema([("source_episode", pa.int64()), ("rule_id", pa.string()), ("kind", pa.string()), ("start", pa.int64()), ("stop", pa.int64())])
            pq.write_table(pa.Table.from_pylist(rows, schema=schema), temp / "frame_reasons.parquet")
        metrics.update(merged)
        status = "kept" if segments else "dropped"
        error = None
    except Exception as exc:
        status, segments = "failed", []
        error = {"dataset_id": ref.dataset_id, "source_episode": ref.episode_index, "stage": stage, "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        existing = {r.rule_id for r in results}
        for rule in dataset["rules"]:
            if rule["id"] not in existing:
                is_failed = rule["id"] == active_rule_id
                results.append(RuleResult(rule["id"], "failed" if is_failed else "not_run", str(exc) if is_failed else "Episode processing failed"))
        shutil.rmtree(temp / "frames", ignore_errors=True)
    metrics["total_s"] = time.perf_counter() - started
    metrics["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return EpisodeResult(ref.dataset_id, ref.episode_index, status, ref.length, segments,
                         [r.summary() for r in results], str(temp), metrics, error)


def _round_robin(inputs):
    iterators = [iter(data["refs"]) for data in inputs.values()]
    while iterators:
        remaining = []
        for iterator in iterators:
            try:
                yield next(iterator)
                remaining.append(iterator)
            except StopIteration:
                pass
        iterators = remaining


def _dispatch(config, inputs, statistics, temporary, progress):
    results = {dsid: [] for dsid in inputs}
    total = sum(len(data["refs"]) for data in inputs.values())
    completed = 0
    stop = False
    def record(result):
        nonlocal completed, stop
        results[result.dataset_id].append(result)
        completed += 1
        if progress:
            progress({"phase": "episodes", "completed": completed, "total": total, "dataset_id": result.dataset_id, "source_episode": result.source_episode, "status": result.status})
        if result.status == "failed" and config["run"]["on_error"] == "fail":
            stop = True
    refs = _round_robin(inputs)
    if config["run"]["workers"] == 1:
        _init_worker(config, inputs, statistics, temporary)
        for ref in refs:
            record(_process_episode(ref))
            if stop:
                break
    else:
        with ProcessPoolExecutor(max_workers=config["run"]["workers"], mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker, initargs=(config, inputs, statistics, temporary)) as pool:
            pending = {}
            def fill():
                while not stop and len(pending) < config["run"]["max_in_flight"]:
                    try:
                        ref = next(refs)
                    except StopIteration:
                        break
                    pending[pool.submit(_process_episode, ref)] = ref
            fill()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    ref = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = EpisodeResult(ref.dataset_id, ref.episode_index, "failed", ref.length, error={"dataset_id": ref.dataset_id, "source_episode": ref.episode_index, "stage": "worker", "type": type(exc).__name__, "message": str(exc)})
                    record(result)
                fill()
    return results, stop


def _commit_dataset(directory, dataset, source, results, prompts):
    info = output_info(source["info"], dataset)
    root = directory / "dataset"
    root.mkdir(parents=True)
    tasks, task_to_id, episodes, all_stats = [], {}, [], []
    statistics = StatsAccumulator()
    map_schema = pa.schema([("frame_index", pa.int64()), ("source_episode", pa.int64()), ("source_frame", pa.int64()), ("source_index", pa.int64()), ("source_timestamp", pa.float64()), ("episode_index", pa.int64()), ("index", pa.int64())])
    map_writer = pq.ParquetWriter(directory / "source_map.parquet", map_schema)
    from .io_v3 import V3Writer
    v3_writer = V3Writer(root, info) if dataset["lerobot_version"] == "v3" else None
    output_episode, global_index = 0, 0
    source_refs = {ref.episode_index: ref for ref in source['refs']}
    video_grids = {}
    if dataset['output']['align_video_timestamps']:
        for result in results:
            if result.status != 'kept':
                continue
            for camera, video in source_refs[result.source_episode].videos.items():
                key = (camera, video['path'])
                for a, b in result.segments:
                    video_grids.setdefault(key, []).append((video['start'] + a / source['info']['fps'], b - a))
    for result in sorted(results, key=lambda r: r.source_episode):
        if result.status != "kept":
            continue
        temp = Path(result.temp_dir)
        source_map = pq.read_table(temp / "source_map.parquet")
        for segment_index, (a, b) in enumerate(result.segments):
            table = pq.read_table(temp / f"segment_{segment_index:06d}.parquet")
            n = len(table)
            task_ids = []
            for source_id in table["task_index"].to_pylist():
                text = prompts[source["tasks"][source_id]]
                if text not in task_to_id:
                    task_to_id[text] = len(tasks)
                    tasks.append({"task_index": len(tasks), "task": text})
                task_ids.append(task_to_id[text])
            table = replace_column(table, "task_index", task_ids)
            table = replace_column(table, "episode_index", [output_episode] * n)
            table = replace_column(table, "index", list(range(global_index, global_index + n)))
            location = {}
            if v3_writer:
                location = v3_writer.write_data(table, output_episode, global_index)
            else:
                path = safe_path(root, info["data_path"], output_episode, info["chunks_size"])
                path.parent.mkdir(parents=True, exist_ok=True)
                write_parquet(table, path)
            stats = numeric_stats(table, info["features"])
            validation_started = time.perf_counter()
            for camera, spec in info["features"].items():
                if spec['dtype'] == 'image' and (temp / f'segment_{segment_index:06d}' / (camera+'.stats.json')).exists():
                    import json
                    stats[camera] = json.loads((temp / f'segment_{segment_index:06d}' / (camera+'.stats.json')).read_text())
                if spec["dtype"] != "video":
                    continue
                source_video = temp / f"segment_{segment_index:06d}" / (camera + ".mp4")
                if dataset['output']['video_mode'] == 'copy_shards':
                    ref = source_refs[result.source_episode]
                    original = ref.videos[camera]
                    if dataset.get('synchronization'):
                        policy = dataset['synchronization']
                        ids = table[policy['frame_id_field']].to_pylist()
                        begin = (ids[0] - policy['frame_id_base']) / source['info']['fps']
                        end = (ids[-1] - policy['frame_id_base'] + 1) / source['info']['fps']
                    else:
                        begin, end = a/source['info']['fps'], b/source['info']['fps']
                    scale = source['info']['fps'] / info['fps']
                    video_location = v3_writer.copy_video_source(camera, original['path'],
                        (original['start'] + begin) * scale, (original['start'] + end) * scale, timestamp_scale=scale,
                        timestamp_grid=video_grids.get((camera, original['path'])))
                    location.update(video_location)
                    import json
                    stats[camera] = json.loads((source_video.with_suffix('.stats.json')).read_text())
                    continue
                if v3_writer:
                    target, video_location = v3_writer.video_target(camera, output_episode, n)
                    location.update(video_location)
                else:
                    target = safe_path(root, info["video_path"], output_episode, info["chunks_size"], camera)
                target.parent.mkdir(parents=True, exist_ok=True)
                scale = source['info']['fps'] / info['fps']
                if scale != 1:
                    from .timing import retime_video
                    retime_video(source_video, target, scale, source['info']['fps'])
                else:
                    shutil.move(source_video, target)
                stats[camera], spec["info"] = validate_video(target, n, info["fps"], spec["shape"])
            result.metrics["output_video_validation_s"] = result.metrics.get("output_video_validation_s", 0) + time.perf_counter() - validation_started
            statistics.update(stats)
            if not v3_writer:
                all_stats.append({"episode_index": output_episode, "stats": stats})
            episode_metadata = {"episode_index": output_episode, "length": n, "tasks": [tasks[i]["task"] for i in dict.fromkeys(task_ids)]}
            episodes.append(episode_metadata)
            if v3_writer:
                v3_writer.write_episode(episode_metadata, stats, location)
            fragment = source_map.filter(pa.compute.equal(source_map["segment_index"], segment_index)).drop(["segment_index"])
            fragment = fragment.append_column("episode_index", pa.array([output_episode] * n, type=pa.int64()))
            fragment = fragment.append_column("index", pa.array(range(global_index, global_index + n), type=pa.int64()))
            map_writer.write_table(fragment.select(map_schema.names).cast(map_schema))
            output_episode += 1
            global_index += n
    info.update(total_episodes=output_episode, total_frames=global_index, total_tasks=len(tasks), total_chunks=(output_episode + 999) // 1000,
                total_videos=output_episode * sum(spec["dtype"] == "video" for spec in info["features"].values()), splits={"train": f"0:{output_episode}"} if output_episode else {})
    if dataset['output']['video_mode'] == 'copy_shards':
        info['total_videos'] = len(v3_writer.copied_videos)
    json_write(root / "meta/info.json", info)
    if v3_writer:
        from .io_v3 import write_tasks
        v3_writer.close()
        if v3_writer.video_alignment_proofs:
            json_write(directory / 'video_timestamp_alignment.json', v3_writer.video_alignment_proofs)
        write_tasks(root, tasks)
    else:
        jsonl_write(root / "meta/episodes.jsonl", episodes)
        jsonl_write(root / "meta/tasks.jsonl", tasks)
        jsonl_write(root / "meta/episodes_stats.jsonl", all_stats)
    json_write(root / "meta/stats.json", statistics.result())
    map_writer.close()
    # Tables are reopened here; encoded videos were already fully decoded above.
    validate_output_tables(root, info)
    return info


def validate_output_tables(root, info):
    from .io import jsonl_read
    if info["codebase_version"] == "v3.0":
        from .io_v3 import episode_metadata, shard_path
        episodes = episode_metadata(root, include_stats=False)
    else:
        episodes = jsonl_read(root / "meta/episodes.jsonl")
    if info['codebase_version'] == 'v3.0':
        from .io_v3 import task_metadata
        task_rows = task_metadata(root)
    else:
        task_rows = jsonl_read(root / 'meta/tasks.jsonl')
    tasks = {row['task_index']: row['task'] for row in task_rows}
    if len(tasks) != len(task_rows):
        raise ValueError('Duplicate output task indices')
    total = 0
    for episode in episodes:
        if info["codebase_version"] == "v3.0":
            path = shard_path(root, info["data_path"], episode["data/chunk_index"], episode["data/file_index"])
            ref = EpisodeRef('output', episode['episode_index'], path, episode['length'], (), episode['dataset_from_index'], episode['dataset_to_index'])
            table = read_episode(ref)
            if episode["dataset_from_index"] != total or episode["dataset_to_index"] != total + episode["length"]:
                raise ValueError("v3 output global episode boundaries invalid")
        else:
            table = pq.read_table(safe_path(root, info["data_path"], episode["episode_index"], info["chunks_size"]))
        n = episode["length"]
        if len(table) != n or set(table.column_names) != {f for f, spec in info["features"].items() if spec["dtype"] != "video"}:
            raise ValueError("Output schema or length invalid")
        for field, expected in [("frame_index", np.arange(n)), ("index", np.arange(total, total + n)), ("episode_index", np.full(n, episode["episode_index"]))]:
            if not np.array_equal(np.asarray(table[field]), expected):
                raise ValueError(f"Output {field} invalid")
        if not np.allclose(np.asarray(table["timestamp"]), np.arange(n) / info["fps"], atol=1e-5):
            raise ValueError("Output timestamps invalid")
        ids = set(table['task_index'].to_pylist())
        if ids - tasks.keys():
            raise ValueError('Unknown output task_index')
        if {tasks[i] for i in ids} != set(episode.get('tasks', [])):
            raise ValueError('Output episode instructions differ from frame task indices')
        numeric_stats(table, info["features"])
        total += n
    if total != info["total_frames"]:
        raise ValueError("Output total_frames invalid")


def run(config, progress=None):
    """Run a YAML path or configuration dict. Returns the published summary.

    progress optionally receives small JSON-compatible event dictionaries.
    Failed episodes with on_error=continue produce status=partial_failure.
    """
    started = time.perf_counter()
    config, inputs = preflight(config)
    output = Path(config["run"]["output_dir"])
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp-", dir=output.parent))
    temporary = stage / ".episodes"
    if config['run']['temp_dir']:
        temp_parent = Path(config['run']['temp_dir'])
        temp_parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=output.name+'-', dir=temp_parent))
    old_environment = {name: os.environ.get(name) for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]}
    for name in old_environment:
        os.environ[name] = str(config["run"]["native_threads_per_worker"])
    summary = None
    try:
        (stage / "resolved_config.yaml").write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
        groups = {}
        for dataset in config['datasets']:
            if 'group_id' in dataset:
                groups.setdefault(dataset['group_id'], []).append({
                    'dataset_id': dataset['id'], 'relative_input': dataset['relative_input'],
                    'input': dataset['input'], 'output': dataset['id'] + '/dataset'})
        if groups:
            json_write(stage / 'group_index.json', groups)
        json_write(stage / "provenance.json", {"software_version": __version__, "python": platform.python_version(), "seed": config["run"]["seed"], "inputs": {dsid: {"path": next(d["input"] for d in config["datasets"] if d["id"] == dsid), "info": data["info"]} for dsid, data in inputs.items()}})
        statistics, stats_metrics, prompt_maps = {}, {}, {}
        for dataset in config["datasets"]:
            dsid = dataset["id"]
            directory = stage / dsid
            directory.mkdir()
            if progress:
                progress({"phase": "prepare", "dataset_id": dsid})
            statistics[dsid], stats_metrics[dsid] = prepare(dataset, inputs[dsid]["info"], inputs[dsid]["refs"], config["run"]["seed"])
            json_write(directory / "filter_statistics.json", statistics[dsid])
            if config["run"]["dry_run"]:
                prompt_maps[dsid] = inputs[dsid]["tasks"]
            else:
                prompt_maps[dsid], prompt_rows = prepare_prompts(dataset, inputs[dsid]["tasks"])
                jsonl_write(directory / "prompt_cache.jsonl", prompt_rows)
        results, stopped = _dispatch(config, inputs, statistics, str(temporary), progress)
        summaries = {}
        for dataset in config["datasets"]:
            dsid = dataset["id"]
            directory = stage / dsid
            if progress:
                progress({"phase": "finalize", "dataset_id": dsid})
            if not config["run"]["dry_run"]:
                _commit_dataset(directory, dataset, inputs[dsid], results[dsid], prompt_maps[dsid])
            write_episode_reports(directory, results[dsid], config["run"]["frame_reasons"])
            write_problem_paths(directory, dataset, inputs[dsid]['refs'], results[dsid])
            summaries[dsid] = dataset_summary(results[dsid])
            summaries[dsid]["scheduled_input_episodes"] = len(inputs[dsid]["refs"])
            summaries[dsid]["not_processed_episodes"] = len(inputs[dsid]["refs"]) - len(results[dsid])
            summaries[dsid].update(stats_metrics[dsid])
        failed = sum(data["failed_episodes"] for data in summaries.values())
        elapsed = time.perf_counter() - started
        summary = {"status": "failed" if stopped else "partial_failure" if failed else "success", "dry_run": config["run"]["dry_run"], "output_dir": str(output), "software_version": __version__, "datasets": summaries,
                   "elapsed_s": elapsed, "episodes_per_s": sum(len(r) for r in results.values()) / max(elapsed, 1e-9), "peak_main_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
        json_write(stage / "summary.json", summary)
        shutil.rmtree(temporary, ignore_errors=True)
        # Atomic reservation refuses an existing target, including an empty directory.
        output.mkdir(exist_ok=False)
        try:
            os.rename(stage, output)
        except BaseException:
            output.rmdir()
            raise
    except BaseException as exc:
        if stage.exists():
            json_write(stage / "task_error.json", {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
            shutil.rmtree(temporary, ignore_errors=True)
        raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
        if _WORKER.get("thread_limit") and config["run"]["workers"] == 1:
            _WORKER["thread_limit"].restore_original_limits()
        for name, previous in old_environment.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous
    if stopped:
        raise RunFailed(summary)
    return summary
