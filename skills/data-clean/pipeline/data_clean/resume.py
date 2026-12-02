"""Resume a fixed campaign task list on one CPU node with durable progress."""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import time
import traceback

from .campaign import campaign_status, execute
from .config import load_config
from .io import json_write


def run_resume(plan_path, concurrent=16, reader_path=None):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    directory = plan_path.parent
    configs = Path(plan['configs'])
    reports = Path(plan['reports'])
    paths = []
    for entry in plan['tasks']:
        path = Path(entry['config'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Planned configuration changed: {path}')
        paths.append(path)
    with (configs / '.resume.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another resume coordinator owns this campaign') from exc
        return _run_locked(plan, paths, directory, configs, reports, concurrent, reader_path)


def _run_locked(plan, paths, directory, configs, reports, concurrent, reader_path):
    from .release import refresh as release_refresh
    from .validation import refresh as validate_refresh
    reader = None
    if reader_path:
        sys.path.insert(0, str(Path(reader_path).resolve()))
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        reader = LeRobotDataset
    elif plan.get('official_reader_required'):
        raise RuntimeError('This plan requires --reader-path')
    status = {'status': 'running', 'started_at': time.time(), 'host': platform.node(), 'pid': os.getpid(),
              'planned_tasks': len(paths), 'baseline_completed_tasks': plan['baseline_completed'],
              'concurrent_datasets': concurrent, 'completed_this_run': 0, 'reused_this_run': 0,
              'failed_this_run': 0, 'validation_failures': [], 'active': [], 'remaining': len(paths)}
    report_cache = {}
    old_errors = {}
    error_path = configs / 'campaign_errors.json'
    if error_path.exists():
        old_errors = {Path(e['config']).stem: e for e in json.loads(error_path.read_text())}
    queue = []
    for path in paths:
        result_path = path.with_suffix('.result.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
            config = load_config(path)
            output = Path(config['run']['output_dir'])
            if result['summary']['status'] != 'success' or not (output / 'summary.json').exists() or load_config(output / 'resolved_config.yaml') != config:
                raise RuntimeError(f'Existing result needs investigation: {path}')
            status['reused_this_run'] += 1
            old_errors.pop(path.stem, None)
        else:
            queue.append(path)
    def save(active):
        status['updated_at'] = time.time()
        status['active'] = [str(p) for p in active]
        status['remaining'] = len(queue)
        status['campaign'] = campaign_status(configs, reports / configs.name)
        json_write(directory / 'runtime_status.json', status)
    def publish():
        return release_refresh(reports, [Path(p) for p in plan['release_campaigns']],
                               Path(plan['audit']) if plan.get('audit') else None, report_cache)
    save([])
    publish()
    print(json.dumps({'event': 'resume_started', 'host': platform.node(), 'pid': os.getpid(),
                      'queued': len(queue), 'reused': status['reused_this_run'], 'concurrent': concurrent}), flush=True)
    with ProcessPoolExecutor(concurrent, mp_context=multiprocessing.get_context('spawn')) as pool:
        pending = {}
        while queue or pending:
            while queue and len(pending) < concurrent:
                path = queue.pop(0)
                pending[pool.submit(execute, path)] = path
            save(pending.values())
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                path = pending.pop(future)
                try:
                    result = future.result()
                    json_write(path.with_suffix('.result.json'), result)
                    if result['summary']['status'] != 'success':
                        raise RuntimeError(f"Cleaning returned {result['summary']['status']}")
                    old_errors.pop(path.stem, None)
                    status['completed_this_run'] += 1
                    root = Path(result['summary']['output_dir']) / 'task/dataset'
                    frames = result['summary']['datasets']['task']['retained_frames']
                    if frames:
                        roots_file = directory / 'new_validation_root.txt'
                        roots_file.write_text(str(root) + '\n')
                        validation = validate_refresh(reports, roots_file, reader)
                        if validation['failed']:
                            status['validation_failures'].append(str(root))
                    print(json.dumps({'event': 'task_completed', 'config': str(path), 'frames': frames,
                                      'completed': status['completed_this_run']}), flush=True)
                except Exception as exc:
                    status['failed_this_run'] += 1
                    error = {'config': str(path), 'error': f'{type(exc).__name__}: {exc}'}
                    old_errors[path.stem] = error
                    print(json.dumps({'event': 'task_failed', **error}), flush=True)
                    with (directory / 'errors.jsonl').open('a') as handle:
                        handle.write(json.dumps({**error, 'time': time.time(), 'traceback': traceback.format_exc()}) + '\n')
                json_write(error_path, list(old_errors.values()))
                publish()
                save(pending.values())
    publish()
    validate_refresh(reports, reader_class=reader)
    publish()
    from .coverage import refresh as coverage_refresh
    coverage_refresh(json.loads(Path(plan['inventory']).read_text()),
                     [Path(p) for p in plan['release_campaigns']], reports)
    status.update(status='partial_failure' if status['failed_this_run'] or status['validation_failures'] else 'completed',
                  finished_at=time.time())
    save([])
    print(json.dumps({'event': 'resume_finished', 'status': status['status'],
                      'completed': status['completed_this_run'], 'failed': status['failed_this_run'],
                      'validation_failures': len(status['validation_failures'])}), flush=True)
    return status['status'] != 'completed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--concurrent-datasets', type=int, default=16)
    parser.add_argument('--reader-path', type=Path)
    args = parser.parse_args()
    if args.concurrent_datasets < 1:
        parser.error('concurrent-datasets must be positive')
    try:
        return run_resume(args.plan, args.concurrent_datasets, args.reader_path)
    except BaseException as exc:
        json_write(args.plan.parent / 'coordinator_error.json', {
            'time': time.time(), 'host': platform.node(), 'error': f'{type(exc).__name__}: {exc}',
            'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
