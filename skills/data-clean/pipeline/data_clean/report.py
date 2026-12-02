from dataclasses import asdict
from collections import Counter
from pathlib import Path
import json
import csv

import pyarrow as pa
import pyarrow.parquet as pq

from .io import jsonl_write


def write_problem_paths(directory, dataset, refs, results):
    """List original addresses and reasons for review, including harmless trimming."""
    directory = Path(directory)
    reference = {r.episode_index: r for r in refs}
    rows = []
    for result in sorted(results, key=lambda r: r.source_episode):
        ref = reference[result.source_episode]
        reasons = [r for r in result.rules if r['status'] in {'hit', 'unable'} and not r.get('protect_frames')]
        if not reasons and not result.error:
            continue
        rows.append({'source_root': dataset['input'], 'source_episode': result.source_episode,
                     'source_parquet': str(ref.path), 'dataset_from_index': ref.data_from_index, 'dataset_to_index': ref.data_to_index,
                     'source_videos': ref.videos, 'status': result.status, 'retained_ranges': result.segments,
                     'rule_ids': [r['id'] for r in reasons], 'reasons': reasons, 'error': result.error})
    jsonl_write(directory / 'problem_episodes.jsonl', rows)
    with (directory / 'problem_episodes.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_root', 'source_episode', 'source_parquet', 'dataset_from_index', 'dataset_to_index', 'status', 'rule_ids'])
        writer.writerows([r['source_root'], r['source_episode'], r['source_parquet'], r['dataset_from_index'], r['dataset_to_index'], r['status'], ','.join(r['rule_ids'])] for r in rows)
    (directory / 'problem_paths.txt').write_text('\n'.join(sorted({r['source_parquet'] for r in rows})) + ('\n' if rows else ''))


def write_episode_reports(directory, results, frame_reasons=True):
    directory = Path(directory)
    rows = [asdict(result) for result in sorted(results, key=lambda r: r.source_episode)]
    for row in rows:
        row.pop("temp_dir", None)
    jsonl_write(directory / "episodes.jsonl", rows)
    jsonl_write(directory / "errors.jsonl", [r.error for r in results if r.error])
    if frame_reasons:
        schema = pa.schema([("source_episode", pa.int64()), ("rule_id", pa.string()), ("kind", pa.string()), ("start", pa.int64()), ("stop", pa.int64())])
        with pq.ParquetWriter(directory / "frame_reasons.parquet", schema) as writer:
            for result in sorted(results, key=lambda r: r.source_episode):
                if result.temp_dir:
                    path = Path(result.temp_dir) / "frame_reasons.parquet"
                    if path.exists():
                        writer.write_table(pq.read_table(path))


def dataset_summary(results):
    states = Counter(r.status for r in results)
    rules = {}
    for result in results:
        for rule in result.rules:
            counts = rules.setdefault(rule["id"], Counter())
            counts[rule["status"]] += 1
    return {"input_episodes": len(results), "kept_episodes": states["kept"], "dropped_episodes": states["dropped"], "failed_episodes": states["failed"],
            "removed_short_segments":sum(r['metrics'].get('removed_segments',0) for result in results for r in result.rules if r['id']=='__minimum_segment_frames'),
            "removed_short_frames":sum(r['metrics'].get('removed_frames',0) for result in results for r in result.rules if r['id']=='__minimum_segment_frames'),
            "output_segments": sum(len(r.segments) for r in results if r.status == "kept"),
            "input_frames": sum(r.input_frames for r in results), "retained_frames": sum(b - a for r in results if r.status == "kept" for a, b in r.segments),
            "rule_status_counts": {key: dict(value) for key, value in rules.items()},
            "worker_peak_rss_mb": max((r.metrics.get("peak_rss_mb", 0) for r in results), default=0),
            "source_reads": sum(r.metrics.get("source_reads", 0) for r in results),
            "source_decode_calls": sum(r.metrics.get("source_decode_calls", 0) for r in results),
            "decoded_source_frames": sum(r.metrics.get("decoded_source_frames", 0) for r in results),
            "feature_computations": sum(r.metrics.get("feature_computations", 0) for r in results),
            "timing_s": {key: sum(r.metrics.get(key, 0) for r in results) for key in ["read_s", "rules_s", "decode_s", "encode_s", "write_s", "output_video_validation_s", "total_s"]}}


def load_report(directory):
    return json.loads((Path(directory) / "summary.json").read_text())
