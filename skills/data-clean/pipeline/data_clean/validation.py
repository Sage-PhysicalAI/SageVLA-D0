"""Resume sample checks of published outputs against their original source frames."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from .campaign import process_live
from .config import load_config
from .io import inspect_dataset, json_read, json_write, read_episode


RESET_FIELDS = {'index', 'episode_index', 'frame_index', 'timestamp', 'task_index',
                'next.done', 'next.truncated', 'done'}
VALIDATION_VERSION = 2


def output_signature(root):
    paths = [root / 'meta/info.json', root.parent / 'source_map.parquet',
             root.parents[1] / 'resolved_config.yaml']
    paths.extend(sorted((root / 'data').rglob('*.parquet')))
    paths.extend(sorted((root / 'meta').rglob('*.parquet')))
    paths.extend(sorted((root / 'meta').glob('*.jsonl')))
    paths.extend(sorted((root / 'videos').rglob('*.mp4')))
    return [[str(p.relative_to(root.parents[1])), p.stat().st_mtime_ns, p.stat().st_size]
            for p in paths]


def validate_dataset(root, reader_class=None):
    """Check first, middle and last frames; export already validates every output row."""
    root = Path(root).resolve()
    config = load_config(root.parents[1] / 'resolved_config.yaml')
    source = next(d for d in config['datasets'] if d['id'] == root.parent.name)
    source_info, source_refs, source_tasks = inspect_dataset(source)
    from .transforms import prepare_prompts
    prompt_map, _ = prepare_prompts(source, source_tasks)
    output = deepcopy(source)
    output.update(input=str(root), rules=[], transforms=[], schema={})
    output['output']['drop_fields'] = []
    info, refs, tasks = inspect_dataset(output)
    frames = info['total_frames']
    if frames <= 0:
        raise ValueError('Published training root contains no frames')
    indices = sorted({0, frames // 2, frames - 1})
    mappings = pq.read_table(root.parent / 'source_map.parquet',
                             filters=[('index', 'in', indices)]).to_pylist()
    if len(mappings) != len(indices) or {m['index'] for m in mappings} != set(indices):
        raise ValueError('Source map must contain exactly one row for each sampled index')
    source_refs = {ref.episode_index: ref for ref in source_refs}
    refs = {ref.episode_index: ref for ref in refs}
    modified = {field for t in source['transforms'] if t['name'] == 'resize'
                for field in t['params']['intrinsics'].values()}
    fields = sorted(f for f, spec in info['features'].items()
                    if f in source_info['features'] and f not in RESET_FIELDS | modified
                    and spec['dtype'] not in {'image', 'video', 'string'})
    reader = reader_class('local/validation', root=root, video_backend='pyav') if reader_class else None
    if reader is not None and len(reader) != frames:
        raise ValueError('Official reader length differs from output metadata')
    samples = []
    for mapping in sorted(mappings, key=lambda m: m['index']):
        source_ref = source_refs[mapping['source_episode']]
        ref = refs[mapping['episode_index']]
        original = read_episode(source_ref, fields + ['timestamp', 'frame_index', 'index', 'task_index'])
        table = read_episode(ref, fields + ['timestamp', 'frame_index', 'index', 'task_index'])
        a, b = int(mapping['source_frame']), int(mapping['frame_index'])
        if not 0 <= a < original.num_rows or not 0 <= b < table.num_rows:
            raise ValueError(f"Source map frame outside episode: {mapping}")
        if int(table['index'][b].as_py()) != mapping['index']:
            raise ValueError('Output index differs from source map')
        if int(table['frame_index'][b].as_py()) != b or int(table['episode_index'][b].as_py()) != ref.episode_index:
            raise ValueError('Output episode/frame indices differ from source map')
        if not np.isclose(table['timestamp'][b].as_py(), b / info['fps'], rtol=0, atol=1e-5):
            raise ValueError('Output timestamp differs from frame index/fps')
        if int(original['frame_index'][a].as_py()) != a:
            raise ValueError('Original frame index differs from source map')
        if 'index' in original.column_names and int(original['index'][a].as_py()) != mapping['source_index']:
            raise ValueError('Original global index differs from source map')
        if not np.isclose(original['timestamp'][a].as_py(), mapping['source_timestamp'], rtol=0, atol=1e-6):
            raise ValueError('Original timestamp differs from source map')
        expected_task = prompt_map[source_tasks[int(original['task_index'][a].as_py())]]
        if tasks[int(table['task_index'][b].as_py())] != expected_task:
            raise ValueError('Output prompt differs from the mapped original instruction')
        verified, zeroed = [], []
        for field in fields:
            expected = np.asarray(original[field][a].as_py())
            actual = np.asarray(table[field][b].as_py())
            if field == 'action' and source['output']['terminal_action'] == 'zero' and b == ref.length - 1:
                expected = np.zeros_like(expected)
                zeroed.append(field)
            if actual.shape != expected.shape or not np.array_equal(actual, expected):
                raise ValueError(f"{mapping['index']}: output {field} differs from source frame")
            if not np.isfinite(actual).all():
                raise ValueError(f"{mapping['index']}: nonfinite output {field}")
            verified.append(field)
        sample = {**mapping, 'verified_fields': verified, 'terminal_zero_fields': zeroed}
        if reader is not None:
            frame = reader[mapping['index']]
            for field in fields + ['index', 'episode_index', 'frame_index']:
                actual = frame[field].detach().cpu().numpy()
                expected = np.asarray(table[field][b].as_py(), dtype=actual.dtype)
                if not np.array_equal(actual.reshape(-1), expected.reshape(-1)):
                    raise ValueError(f"Official reader value mismatch: {field}")
            if frame['task'] != tasks[int(table['task_index'][b].as_py())]:
                raise ValueError('Official reader task differs from metadata')
            cameras = []
            for field, spec in info['features'].items():
                if spec['dtype'] not in {'image', 'video'}:
                    continue
                pixels = frame[field].detach().cpu().numpy()
                h, w, c = spec['shape']
                shapes = {(c, h, w)} | ({(h, w)} if c == 1 else set())
                if pixels.shape not in shapes or not np.isfinite(pixels).all():
                    raise ValueError(f'Official reader image shape/value mismatch: {field}')
                if c == 3 and (pixels.min() < 0 or pixels.max() > 1):
                    raise ValueError(f'Official reader RGB range mismatch: {field}')
                cameras.append(field)
            sample.update(task=frame['task'], cameras=cameras)
        samples.append(sample)
    return {'root': str(root), 'source_root': source['input'], 'status': 'passed',
            'frames': frames, 'episodes': len(refs), 'samples': samples,
            'scope': 'first_middle_last_source_values_and_official_reader' if reader else 'first_middle_last_source_values',
            'excluded_transformed_fields': sorted(modified)}


def refresh(reports, roots_file=None, reader_class=None):
    reports = Path(reports)
    path = reports / 'output_validation.json'
    previous = json_read(path).get('datasets', []) if path.exists() else []
    rows = {row['root']: row for row in previous}
    roots = sorted(set(Path(roots_file or reports / 'training_dataset_roots.txt').read_text().splitlines()))
    mode = 'official' if reader_class else 'source'
    for name in roots:
        if not name.strip():
            continue
        root = Path(name).resolve()
        key = str(root)
        signature = None
        source_root = None
        try:
            config = load_config(root.parents[1] / 'resolved_config.yaml')
            source_root = next(d['input'] for d in config['datasets'] if d['id'] == root.parent.name)
            signature = output_signature(root)
            old = rows.get(key, {})
            if old.get('signature') == signature and old.get('mode') == mode and old.get('validation_version') == VALIDATION_VERSION:
                continue
            with threadpool_limits(limits=1):
                row = validate_dataset(root, reader_class)
        except Exception as exc:
            row = {'root': key, 'source_root': source_root, 'status': 'failed', 'error': f'{type(exc).__name__}: {exc}'}
        row.update(signature=signature, mode=mode, validation_version=VALIDATION_VERSION, checked_at=time.time())
        rows[key] = row
        json_write(path, {'generated_at': time.time(), 'datasets': list(rows.values())})
        print(f"{row['status']}: {key}" + (f" — {row['error']}" if 'error' in row else ''), flush=True)
    current = [rows[str(Path(root).resolve())] for root in roots if root.strip()]
    summary = {'generated_at': time.time(), 'training_roots': len(current),
               'passed': sum(r['status'] == 'passed' for r in current),
               'failed': sum(r['status'] == 'failed' for r in current), 'mode': mode,
               'known_failed_roots': [r['root'] for r in rows.values() if r['status'] == 'failed']}
    json_write(reports / 'output_validation_summary.json', summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--roots-file', type=Path, help='默认读取 reports/training_dataset_roots.txt')
    parser.add_argument('--official-reader', action='store_true', help='同时使用已安装的官方 LeRobot reader 回读')
    parser.add_argument('--reader-path', type=Path, help='可选：官方 LeRobot 包所在目录；同时启用官方回读')
    parser.add_argument('--watch-pid', type=int, action='append', default=[])
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error('interval must be positive')
    reader_class = None
    if args.reader_path:
        sys.path.insert(0, str(args.reader_path.resolve()))
    if args.official_reader or args.reader_path:
        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset
            reader_class = LeRobotDataset
        except ImportError as exc:
            parser.error(f'需要兼容 V3 的官方 LeRobot 包；请在对应环境运行或指定 --reader-path：{exc}')
    while True:
        summary = refresh(args.reports, args.roots_file, reader_class)
        if not args.watch_pid or not any(process_live(pid) for pid in args.watch_pid):
            print(summary, flush=True)
            return 1 if summary['known_failed_roots'] else 0
        time.sleep(min(args.interval, 60))


if __name__ == '__main__':
    raise SystemExit(main())
