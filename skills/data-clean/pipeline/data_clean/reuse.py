"""Apply source-episode rules while reusing a validated clean dataset's segments.

Numeric samples and complete video segments are retained. An explicit output FPS
retimes timestamps and compressed video packets. Selected fields are restored
from raw frames through the old source map. This stage removes
complete source episodes and segments below the configured minimum length; it
never joins gaps or reruns pixel transforms.
"""
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import tempfile
import time
import multiprocessing

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from .config import load_config
from .context import EpisodeContext
from .engine import validate_output_tables
from .filters import evaluate
from .io import (StatsAccumulator, inspect_dataset, json_write, jsonl_write,
                 numeric_stats, read_episode, replace_column)
from .io_v3 import V3Writer, episode_metadata, write_tasks
from .report import dataset_summary, write_episode_reports, write_problem_paths
from .types import EpisodeResult, RuleResult
from .timing import minimum_segment_frames, output_fps


def reuse(entry, progress=None):
    started = time.perf_counter()
    config = load_config(entry['config'])
    dataset = config['datasets'][0]
    assert dataset['id'] == 'task' and dataset['lerobot_version'] == 'v3'
    output, previous = Path(config['run']['output_dir']), Path(entry['previous_output'])
    if output.exists():
        raise ValueError(f'Output already exists: {output}')
    prior_summary = json.loads((previous / 'summary.json').read_text())
    if prior_summary['status'] != 'success':
        raise ValueError('Reuse requires a completed successful previous clean output')
    fields = entry['restore_fields']
    selected_rules = [r for r in dataset['rules'] if r['id'] in entry['episode_rules']]
    if len(selected_rules) != len(entry['episode_rules']) or any(r['on_hit'] != 'drop_episode' for r in selected_rules):
        raise ValueError('Reuse accepts only declared whole-source-episode drop rules')
    segment_ids = entry.get('segment_rules', [])
    segment_rules = [r for r in dataset['rules'] if r['id'] in segment_ids]
    if len(segment_rules) != len(segment_ids) or any(r['name'] != 'bounded_boundary_static' or r['on_hit'] != 'report' for r in segment_rules):
        raise ValueError('Segment reuse accepts only bounded static report rules covering an entire segment')
    raw_info, raw_refs, raw_tasks = inspect_dataset(dataset)
    raw_refs = {r.episode_index: r for r in raw_refs}
    prior_dataset = deepcopy(dataset)
    prior_dataset.update(input=str(previous / 'task/dataset'), rules=[], schema={}, transforms=[],
                         required_fields=[])
    prior_dataset.pop('cameras', None)
    prior_dataset['output']['drop_fields'] = []
    info, old_refs, old_tasks = inspect_dataset(prior_dataset)
    info = deepcopy(info)
    info.pop('_episodes', None)
    prior_fps = info['fps']
    minimum = minimum_segment_frames(dataset, prior_fps)
    previous_dataset = load_config(previous / 'resolved_config.yaml')['datasets'][0]
    previous_minimum = minimum_segment_frames(previous_dataset, prior_fps)
    if minimum < previous_minimum:
        raise ValueError('Reuse cannot restore segments removed by a higher previous minimum')
    for field in fields:
        info['features'][field] = deepcopy(raw_info['features'][field])
    old_rows = {r['episode_index']: r for r in episode_metadata(previous / 'task/dataset')}
    prior_reports = {r['source_episode']: r for r in
                     (json.loads(line) for line in (previous / 'task/episodes.jsonl').open())}
    if set(prior_reports) != set(raw_refs):
        raise ValueError('Previous clean report must account for every source episode')
    mapping = pq.read_table(previous / 'task/source_map.parquet')
    if mapping.num_rows != info['total_frames']:
        raise ValueError('Previous source map length differs from previous output')
    full_map = mapping.to_pandas()
    groups = {int(key): frame for key, frame in full_map.groupby('episode_index', sort=False)}
    del full_map
    excluded_segments = {}
    for ref in old_refs if segment_rules else []:
        context = EpisodeContext(ref, read_episode(ref), dataset, info)
        checks = [evaluate(context, rule) for rule in segment_rules]
        if any(c.status in {'unable', 'failed'} for c in checks):
            raise ValueError(f'Cannot judge previous output segment {ref.episode_index}')
        # A stationary boundary inside a moving segment cannot exclude that segment.
        full = [c for c in checks if any(run['start']==0 and run['stop']==ref.length
                                        for run in c.metrics.get('runs', []))]
        if full:
            old_map=groups[ref.episode_index].sort_values('frame_index')
            key=(int(old_map['source_episode'].iloc[0]), int(old_map['source_frame'].iloc[0]),
                 int(old_map['source_frame'].iloc[-1])+1)
            excluded_segments[key]={'old_output_episode':ref.episode_index,'source_episode':key[0],
                'start':key[1],'stop':key[2],'length':ref.length,
                'reason':'entire_segment_static_with_bounded_signal_jitter',
                'rules':[c.summary() for c in full]}
    # Segment rules inspect the previous table on its original time axis.
    info['fps'] = output_fps(dataset, prior_fps)
    time_scale = prior_fps / info['fps']
    for spec in info['features'].values():
        if spec['dtype'] == 'video':
            spec.setdefault('info', {})['video.fps'] = info['fps']
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.reuse-', dir=output.parent))
    directory = stage / 'task'
    root = directory / 'dataset'
    root.mkdir(parents=True)
    (stage / 'resolved_config.yaml').write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    json_write(stage / 'reuse_provenance.json', {
        'previous_output': str(previous), 'raw_source': dataset['input'],
        'episode_rules': entry['episode_rules'], 'restored_fields': fields,
        'video_policy': 'copy_compressed_packets_and_retime' if time_scale!=1 else 'copy_existing_clean_video_bytes_and_offsets',
        'previous_fps':prior_fps,'output_fps':info['fps'],
        'other_rules': 'retain_previous_clean_segments_and_reports',
        'min_segment_frames': minimum, 'previous_min_segment_frames': previous_minimum,
        'segment_rules': segment_ids, 'segment_policy': 'exclude_only_full_span_bounded_static_runs',
        'previous_summary': prior_summary, 'full_video_decode': False,
        'pixel_transforms': False})
    rules_by_episode, results, dropped = {}, {}, set()
    short_segments = []
    tables = {}
    needed = set(fields) | {'timestamp', 'frame_index', 'index'}
    if dataset.get('synchronization'):
        needed.add(dataset['synchronization']['frame_id_field'])
    for rule in selected_rules:
        for key in ['signal', 'companion_signal']:
            if rule['params'].get(key):
                needed.add(dataset['schema'][rule['params'][key]]['field'])
    rule_time = read_time = 0.
    try:
        for episode, ref in raw_refs.items():
            t = time.perf_counter()
            raw = read_episode(ref, sorted(needed))
            read_time += time.perf_counter() - t
            context = EpisodeContext(ref, raw, dataset, raw_info)
            t = time.perf_counter()
            checks = [evaluate(context, rule) for rule in selected_rules]
            if any(r.status in {'failed', 'unable'} for r in checks):
                raise ValueError(f'Cannot judge raw source episode {episode}')
            rule_time += time.perf_counter() - t
            rules_by_episode[episode] = [r.summary() for r in checks]
            if any(r.drop_episode for r in checks):
                dropped.add(episode)
            report = prior_reports[episode]
            # Each previous segment remains intact, or is removed as a whole.
            old_segments = [tuple(s) for s in report['segments']]
            short = [(a, b) for a, b in old_segments if b - a < minimum] if episode not in dropped else []
            short_segments.extend({'source_episode': episode, 'start': a, 'stop': b,
                                   'length': b-a, 'reason': 'output_segment_below_minimum'} for a, b in short)
            static = [s for (ep,a,b),s in excluded_segments.items() if ep==episode]
            segments = [] if episode in dropped else [(a, b) for a, b in old_segments
                if b-a >= minimum and (episode,a,b) not in excluded_segments]
            length_rule = RuleResult('__minimum_segment_frames', 'hit' if short else 'passed',
                'Output segment shorter than configured minimum' if short else None,
                metrics={'minimum': minimum, 'removed_segments': len(short),
                         'removed_frames': sum(b-a for a,b in short), 'ranges': short}).summary()
            results[episode] = EpisodeResult('task', episode, 'kept' if segments else 'dropped', ref.length,
                segments=segments, rules=report['rules'] + rules_by_episode[episode] + [length_rule,
                    RuleResult('__bounded_static_output_segment','hit' if static else 'passed',
                        'Entire output segment static within declared bounds' if static else None,
                        metrics={'removed_segments':len(static),'ranges':static}).summary()],
                metrics={'video_reuse': True, 'source_reads': 1,
                         'removed_frames': ref.length-sum(b-a for a,b in segments)})
            if segments:
                tables[episode] = raw
            if progress:
                progress({'phase': 'source_rules', 'completed': len(results), 'total': len(raw_refs),
                          'source_episode': episode, 'status': results[episode].status})
        writer = V3Writer(root, info)
        map_writer = pq.ParquetWriter(directory / 'source_map.parquet', mapping.schema)
        statistics = StatsAccumulator()
        episode_count = global_index = 0
        mapped_sources = set()
        copied_sources = {}
        for old_ref in old_refs:
            old_map = groups[old_ref.episode_index].sort_values('frame_index')
            sources = set(int(x) for x in old_map['source_episode'])
            if len(sources) != 1:
                raise ValueError('An old output segment spans multiple source episodes')
            source_episode = sources.pop()
            if source_episode in dropped:
                continue
            if old_ref.length < minimum:
                continue
            if (source_episode,int(old_map['source_frame'].iloc[0]),int(old_map['source_frame'].iloc[-1])+1) in excluded_segments:
                continue
            raw = tables[source_episode]
            source_frames = old_map['source_frame'].to_numpy(dtype=np.int64)
            n = len(source_frames)
            if n != old_ref.length or not np.array_equal(old_map['frame_index'], np.arange(n)):
                raise ValueError('Invalid previous segment frame indices')
            if n > 1 and not np.all(np.diff(source_frames) == 1):
                raise ValueError('Previous source map contains a discontinuous segment')
            if (int(source_frames[0]), int(source_frames[-1]) + 1) not in results[source_episode].segments:
                raise ValueError('Previous source map differs from reported clean segments')
            selected = raw.take(pa.array(source_frames))
            for key, mapped in [('index', 'source_index'), ('timestamp', 'source_timestamp')]:
                actual = selected[key].combine_chunks().to_numpy()
                if not np.allclose(actual, old_map[mapped].to_numpy(), atol=1e-6, rtol=0):
                    raise ValueError(f'Previous map differs from raw {key}')
            table = read_episode(old_ref)
            for field in fields:
                col = selected[field]
                if field in table.column_names:
                    table = table.set_column(table.column_names.index(field), field, col)
                else:
                    table = table.append_column(field, col)
            table = replace_column(table, 'episode_index', [episode_count] * n)
            table = replace_column(table, 'index', list(range(global_index, global_index + n)))
            if time_scale != 1:
                table = replace_column(table, 'timestamp', np.arange(n) / info['fps'])
            location = writer.write_data(table, episode_count, global_index)
            stats = numeric_stats(table, info['features'])
            metadata = old_rows[old_ref.episode_index]
            for camera, spec in info['features'].items():
                if spec['dtype'] != 'video':
                    continue
                video = old_ref.videos[camera]
                location.update(writer.copy_video_source(camera, video['path'], video['start']*time_scale,
                    video['stop']*time_scale,timestamp_scale=time_scale))
                stats[camera] = {k: metadata[f'stats/{camera}/{k}'] for k in ['min', 'max', 'mean', 'std', 'count']}
                copied_sources[camera, video['path']] = True
            statistics.update(stats)
            texts = [old_tasks[int(v)] for v in dict.fromkeys(table['task_index'].to_pylist())]
            writer.write_episode({'episode_index': episode_count, 'length': n, 'tasks': texts}, stats, location)
            fragment = mapping.filter(pc.equal(mapping['episode_index'], old_ref.episode_index))
            fragment = replace_column(fragment, 'episode_index', [episode_count] * n)
            fragment = replace_column(fragment, 'index', list(range(global_index, global_index + n)))
            map_writer.write_table(fragment)
            mapped_sources.add(source_episode)
            episode_count += 1
            global_index += n
            if progress:
                progress({'phase': 'reuse_segments', 'completed': episode_count, 'total': len(old_refs)})
        writer.close()
        map_writer.close()
        assert mapped_sources == {i for i, r in results.items() if r.status == 'kept'}
        info.update(total_episodes=episode_count, total_frames=global_index, total_videos=len(copied_sources),
                    total_tasks=len(old_tasks) if episode_count else 0,
                    total_chunks=(episode_count + 999) // 1000,
                    splits={'train': f'0:{episode_count}'} if episode_count else {})
        write_tasks(root, [{'task_index': i, 'task': text} for i, text in old_tasks.items()] if episode_count else [])
        json_write(root / 'meta/info.json', info)
        json_write(root / 'meta/stats.json', statistics.result())
        validate_output_tables(root, info)
        write_episode_reports(directory, list(results.values()), frame_reasons=False)
        jsonl_write(directory / 'removed_short_segments.jsonl', short_segments)
        jsonl_write(directory / 'removed_static_segments.jsonl', list(excluded_segments.values()))
        prior_reasons = previous / 'task/frame_reasons.parquet'
        if prior_reasons.exists():
            reasons = pq.read_table(prior_reasons)
            additions = pa.Table.from_pylist([
                {'source_episode': s['source_episode'], 'rule_id': '__minimum_segment_frames',
                 'kind': 'short_segment', 'start': s['start'], 'stop': s['stop']}
                for s in short_segments] + [
                {'source_episode':s['source_episode'],'rule_id':'__bounded_static_output_segment',
                 'kind':'static_segment','start':s['start'],'stop':s['stop']}
                for s in excluded_segments.values()], schema=reasons.schema)
            pq.write_table(pa.concat_tables([reasons, additions]), directory / 'frame_reasons.parquet')
        # Earlier frame reasons remain traceable through the recorded previous output.
        write_problem_paths(directory, dataset, list(raw_refs.values()), list(results.values()))
        counts = dataset_summary(list(results.values()))
        counts.update(scheduled_input_episodes=len(raw_refs), not_processed_episodes=0,
                      previous_clean_frames=mapping.num_rows, restored_fields=fields,
                      min_segment_frames=minimum, removed_short_segments=len(short_segments),
                      removed_short_frames=sum(s['length'] for s in short_segments),
                      removed_static_segments=len(excluded_segments),
                      removed_static_frames=sum(s['length'] for s in excluded_segments.values()),
                      reuse_rules_s=rule_time, reuse_read_s=read_time, source_decode_calls=0,
                      decoded_source_frames=0, video_encode_calls=0)
        summary = {'status': 'success', 'dry_run': False, 'output_dir': str(output),
                   'datasets': {'task': counts}, 'elapsed_s': time.perf_counter() - started,
                   'processing_mode': 'reuse_clean_segments_with_source_episode_rules'}
        json_write(stage / 'summary.json', summary)
        output.mkdir(exist_ok=False)
        try:
            os.rename(stage, output)
        except BaseException:
            output.rmdir()
            raise
        return {'config': entry['config'], 'status': 'success', 'summary': summary}
    except BaseException as exc:
        json_write(stage / 'task_error.json', {'error': f'{type(exc).__name__}: {exc}'})
        raise


def execute(entry):
    path = Path(entry['config'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'Configuration changed: {path}')
    with path.with_suffix('.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result_path = path.with_suffix('.result.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get('reuse_entry') != entry or not Path(result['summary']['output_dir']).is_dir():
                raise ValueError('Recorded reuse result does not match this plan or its output is missing')
            return result
        with path.with_suffix('.progress.jsonl').open('w') as handle:
            def progress(event):
                handle.write(json.dumps({**event, 'time': time.time()}) + '\n')
                handle.flush()
            result = reuse(entry, progress)
        result['reuse_entry'] = entry
        json_write(result_path, result)
        return result


def run_plan(plan_path, concurrent=8, reader_path=None):
    from .release import refresh as release_refresh
    from .validation import refresh as validate_refresh
    from .coverage import refresh as coverage_refresh
    import sys
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    directory = plan_path.parent
    reports, configs = Path(plan['reports']), Path(plan['configs'])
    if not reader_path:
        raise ValueError('Reuse plan requires an official reader')
    sys.path.insert(0, str(Path(reader_path).resolve()))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    status = {'status': 'running', 'started_at': time.time(), 'pid': os.getpid(),
              'planned_tasks': len(plan['tasks']), 'completed_tasks': 0, 'failed_tasks': 0,
              'validation_failures': [], 'active': [], 'remaining': len(plan['tasks']),
              'processing_mode': 'reuse_previous_clean_video'}
    with (directory / '.reuse.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        json_write(directory / 'runtime_status.json', status)
        existing_roots = []
        for entry in plan['tasks']:
            result_path = Path(entry['config']).with_suffix('.result.json')
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if result['summary']['datasets']['task']['retained_frames']:
                    existing_roots.append(str(Path(result['summary']['output_dir']) / 'task/dataset'))
        roots_file = directory / 'new_validation_root.txt'
        roots_file.write_text(''.join(root + '\n' for root in existing_roots))
        validate_refresh(reports, roots_file, LeRobotDataset)
        release_refresh(reports, [configs])
        execution_errors = []
        with ProcessPoolExecutor(concurrent, mp_context=multiprocessing.get_context('spawn')) as pool:
            entries = iter(plan['tasks'])
            pending = {}
            while True:
                while len(pending) < concurrent:
                    entry = next(entries, None)
                    if entry is None:
                        break
                    pending[pool.submit(execute, entry)] = entry
                status.update(active=[e['config'] for e in pending.values()], updated_at=time.time(),
                              remaining=len(plan['tasks']) - status['completed_tasks'] - status['failed_tasks'])
                json_write(directory / 'runtime_status.json', status)
                if not pending:
                    break
                done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                for future in done:
                    entry = pending.pop(future)
                    try:
                        result = future.result()
                        counts = result['summary']['datasets']['task']
                        if counts['retained_frames']:
                            roots_file = directory / 'new_validation_root.txt'
                            roots_file.write_text(str(Path(result['summary']['output_dir']) / 'task/dataset') + '\n')
                            check = validate_refresh(reports, roots_file, LeRobotDataset)
                            if check['failed']:
                                status['validation_failures'].append(entry['config'])
                        status['completed_tasks'] += 1
                        print(json.dumps({'event': 'reuse_task_completed', 'config': entry['config'],
                                          'frames': counts['retained_frames'], 'completed': status['completed_tasks']}), flush=True)
                    except Exception as exc:
                        status['failed_tasks'] += 1
                        execution_errors.append({'config': entry['config'], 'error': f'{type(exc).__name__}: {exc}'})
                        json_write(configs / 'campaign_errors.json', execution_errors)
                        with (directory / 'errors.jsonl').open('a') as handle:
                            handle.write(json.dumps({'config': entry['config'], 'error': f'{type(exc).__name__}: {exc}'}) + '\n')
                        print(json.dumps({'event': 'reuse_task_failed', 'config': entry['config'], 'error': str(exc)}), flush=True)
                if not done:
                    continue
                release_refresh(reports, [configs])
        release_refresh(reports, [configs])
        final_check = validate_refresh(reports, reader_class=LeRobotDataset)
        status['validation_failures'] = final_check['known_failed_roots']
        release_refresh(reports, [configs])
        coverage_refresh(json.loads(Path(plan['inventory']).read_text()), [configs], reports)
        status.update(status='partial_failure' if status['failed_tasks'] or status['validation_failures'] else 'completed',
                      updated_at=time.time(), finished_at=time.time())
        json_write(directory / 'runtime_status.json', status)
        print(json.dumps({'event': 'reuse_finished', **status}), flush=True)
    return status['status'] != 'completed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('entry', type=Path)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--concurrent-datasets', type=int, default=8)
    parser.add_argument('--reader-path', type=Path)
    args = parser.parse_args()
    if args.concurrent_datasets < 1:
        parser.error('--concurrent-datasets must be positive')
    if args.plan:
        return run_plan(args.entry, args.concurrent_datasets, args.reader_path)
    print(json.dumps(reuse(json.loads(args.entry.read_text())), ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
