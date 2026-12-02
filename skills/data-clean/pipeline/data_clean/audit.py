"""Read each numerical shard once, with resumable, per-dataset audit artifacts."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .io import json_write
from .io_v3 import episode_metadata, shard_path


def array(column):
    from .io import column_numpy
    return column_numpy(column).reshape(len(column), -1)


def audit_dataset(task):
    root, destination = map(Path, task)
    key = root.name + '-' + hashlib.sha256(str(root).encode()).hexdigest()[:10]
    out = destination / key
    if (out / 'summary.json').exists():
        return json.loads((out / 'summary.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    info = json.loads((root / 'meta/info.json').read_text())
    episodes = episode_metadata(root, include_stats=False)
    cameras = [k for k, v in info['features'].items() if v['dtype'] == 'video']
    fields = [k for k, v in info['features'].items() if v['dtype'] not in {'video', 'image', 'string'} and int(np.prod(v['shape'])) <= 512 and k not in {'timestamp', 'frame_index', 'episode_index', 'index', 'task_index'}]
    by_file = {}
    for ep in episodes:
        path = shard_path(root, info['data_path'], ep['data/chunk_index'], ep['data/file_index'])
        by_file.setdefault(path, []).append(ep)
    details, lag_samples = [], []
    seen_frames, file_count = 0, 0
    for path, refs in sorted(by_file.items()):
        table = pq.read_table(path, columns=[*fields, 'index', 'episode_index', 'frame_index', 'timestamp'], use_threads=False)
        file_count += 1
        indices = array(table['index']).ravel()
        episode_ids = array(table['episode_index']).ravel()
        frame_ids = array(table['frame_index']).ravel()
        timestamps = array(table['timestamp']).ravel()
        values = {field: array(table[field]) for field in fields}
        for ep in refs:
            a, b = np.searchsorted(indices, [ep['dataset_from_index'], ep['dataset_to_index']])
            n = int(b - a)
            seen_frames += n
            if n != ep['length'] or not np.all(episode_ids[a:b] == ep['episode_index']):
                raise ValueError(f"Episode interval mismatch: {root}, {ep['episode_index']}")
            available, missing = [], []
            for camera in cameras:
                prefix = f'videos/{camera}/'
                chunk, file = ep.get(prefix + 'chunk_index'), ep.get(prefix + 'file_index')
                if chunk is None or file is None:
                    missing.append(camera)
                elif shard_path(root, info['video_path'], chunk, file, camera).is_file():
                    available.append(camera)
                else:
                    missing.append(camera)
            base = {'source_root': str(root), 'source_parquet': str(path), 'source_episode': ep['episode_index'], 'frames': n, 'cameras': len(available), 'missing_cameras': missing,
                    'timestamp_bad': int((~np.isfinite(timestamps[a:b])).sum()) + int((np.abs(np.diff(timestamps[a:b]) - 1 / info['fps']) > .001).sum()),
                    'frame_index_bad': not np.array_equal(frame_ids[a:b], np.arange(n))}
            for field, matrix in values.items():
                # Pose identity is an absent translational signal, not nonzero motion.
                dims = 3 if field.endswith('_pose') and matrix.shape[1] == 7 else matrix.shape[1]
                data = matrix[a:b, :dims]
                finite = np.isfinite(data).all(axis=1)
                good = data[finite].astype(np.float64, copy=False)
                std = good.std(axis=0).tolist() if len(good) else None
                extent = np.ptp(good, axis=0).tolist() if len(good) else None
                zero = (np.abs(good) <= 1e-8).all(axis=1)
                step = np.not_equal(data[1:], data[:-1]) if data.dtype.kind == 'b' else np.abs(np.diff(data.astype(np.float64), axis=0))
                details.append({**base, 'field': field, 'dims': dims, 'std': std, 'range': extent,
                                'nonfinite_rows': int((~finite).sum()), 'zero_rows': int(zero.sum()),
                                'max_step': float(np.nanmax(step)) if len(step) and np.isfinite(step).any() else 0.0})
                if field.startswith('actions.') and len(lag_samples) < 128:
                    state_field = field.replace('actions.', 'observation.states.', 1)
                    if state_field not in values or n < 30:
                        continue
                    state = values[state_field][a:b, :dims]
                    if not finite.all() or not np.isfinite(state).all():
                        continue
                    sd, ad = np.diff(state, axis=0), np.diff(data, axis=0)
                    active = (sd.std(axis=0) > 1e-5) & (ad.std(axis=0) > 1e-5)
                    candidates = []
                    for lag in range(-5, 6):
                        begin, end = max(0, -lag), min(len(ad), len(sd) - lag)
                        x, y = ad[begin:end, active], sd[begin+lag:end+lag, active]
                        if not active.any() or len(x) < 10:
                            continue
                        x, y = x - x.mean(axis=0), y - y.mean(axis=0)
                        norm = np.linalg.norm(x, axis=0) * np.linalg.norm(y, axis=0)
                        useful = norm > 1e-10
                        if useful.any():
                            candidates.append((float(((x*y).sum(axis=0)[useful]/norm[useful]).mean()), -abs(lag), lag))
                    best = max(candidates) if candidates else None
                    lag_samples.append({'field': field, 'episode': ep['episode_index'], 'identical': bool(np.array_equal(state, data)), 'best_lag': best[2] if best else None, 'correlation': best[0] if best else None})
        del table, values
    if seen_frames != info['total_frames']:
        raise ValueError(f'Total frames mismatch: {root}')
    pq.write_table(pa.Table.from_pylist(details), out / 'numeric.parquet', compression='zstd')
    grouped = {}
    for row in details:
        item = grouped.setdefault(row['field'], {'episodes': 0, 'all_zero': 0, 'flat': 0, 'nonfinite': 0, 'max_std': [], 'max_range': []})
        item['episodes'] += 1
        item['all_zero'] += int(row['zero_rows'] == row['frames'])
        item['flat'] += int(row['std'] is not None and max(row['std']) < 1e-5)
        item['nonfinite'] += int(row['nonfinite_rows'] > 0)
        if row['std']:
            item['max_std'].append(max(row['std']))
            item['max_range'].append(max(row['range']))
    for item in grouped.values():
        for metric in ['max_std', 'max_range']:
            samples = item.pop(metric)
            item[metric + '_quantiles'] = np.quantile(samples, [0, .01, .1, .5, .9, .99, 1]).tolist() if samples else None
    summary = {'root': str(root), 'audit_dir': str(out), 'episodes': len(episodes), 'frames': seen_frames, 'numeric_files_read': file_count,
               'cameras': cameras, 'camera_count_distribution': dict(Counter(r['cameras'] for r in details[::len(fields)])), 'fields': grouped,
               'lag_samples': lag_samples, 'elapsed_s': time.monotonic() - started}
    summary = json.loads(json.dumps(summary, default=lambda value: value.item()))
    json_write(out / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--exclude-collection', action='append', default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.inventory:
        inventory = json.loads(args.inventory.read_text())['datasets']
        roots = sorted(Path(r['root']) for r in inventory if r['collection'] not in args.exclude_collection and (Path(r['root']) == args.root or args.root in Path(r['root']).parents))
    else:
        roots = sorted(path.parent.parent for path in args.root.rglob('meta/info.json') if 'legacy_v2' not in path.parts)
    json_write(args.output / 'audit_config.json', {'root': str(args.root), 'workers': args.workers, 'datasets': len(roots)})
    results, errors = [], []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {pool.submit(audit_dataset, (str(root), str(args.output))): root for root in roots}
        for future in as_completed(pending):
            root = pending[future]
            try:
                result = future.result()
                results.append(result)
                print(json.dumps({'done': len(results), 'total': len(roots), 'root': str(root), 'episodes': result['episodes'], 'elapsed_s': round(result['elapsed_s'], 1)}), flush=True)
            except Exception as exc:
                error = {'root': str(root), 'error': str(exc)}
                errors.append(error)
                print(json.dumps(error), flush=True)
                json_write(args.output / 'errors.json', errors)
    json_write(args.output / 'summary.json', {'datasets': results, 'errors': errors})
    json_write(args.output / 'errors.json', errors)
    return bool(errors)


if __name__ == '__main__':
    raise SystemExit(main())
