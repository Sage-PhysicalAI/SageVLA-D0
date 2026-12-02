"""Assist a running campaign using its task locks and isolated validation reports.

Only the primary coordinator publishes shared release/coverage reports. Helpers
publish task results after successful validation, so the primary can reuse them
when it reaches those tasks in its original fixed queue.
"""
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import platform
import sys
import time
import traceback

from .campaign import _execute_locked
from .config import load_config
from .io import json_write
from .validation import output_signature, validate_dataset


def execute_assistance(entry, reader_path=None, validation_dir=None):
    path = Path(entry['config'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
        raise ValueError(f'Planned configuration changed: {path}')
    with path.with_suffix('.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'owned_by_another_worker', 'config': str(path)}
        result_path = path.with_suffix('.result.json')
        if result_path.exists():
            result = json.loads(result_path.read_text())
            config = load_config(path)
            output = Path(config['run']['output_dir'])
            if result['summary']['status'] != 'success' or load_config(output / 'resolved_config.yaml') != config:
                raise RuntimeError(f'Existing result needs investigation: {path}')
            return {'status': 'already_published', 'config': str(path)}
        result = _execute_locked(path)
        if result['summary']['status'] != 'success':
            raise RuntimeError(f"Cleaning returned {result['summary']['status']}")
        root = Path(result['summary']['output_dir']) / 'task/dataset'
        frames = result['summary']['datasets']['task']['retained_frames']
        row = None
        if frames:
            reader = None
            if reader_path:
                sys.path.insert(0, str(Path(reader_path).resolve()))
                from lerobot.datasets.lerobot_dataset import LeRobotDataset
                reader = LeRobotDataset
            try:
                row = validate_dataset(root, reader)
                row.update(signature=output_signature(root), mode='official' if reader else 'source',
                           validation_version=1, checked_at=time.time())
            except Exception as exc:
                row = {'root': str(root), 'status': 'failed', 'checked_at': time.time(),
                       'error': f'{type(exc).__name__}: {exc}'}
                if validation_dir:
                    json_write(Path(validation_dir) / (path.stem + '.json'), row)
                # Leave the completed output for the primary to reuse and check.
                # Withholding result prevents premature training publication.
                return {'status': 'validation_failed', 'config': str(path), 'validation': row}
            if validation_dir:
                json_write(Path(validation_dir) / (path.stem + '.json'), row)
        json_write(result_path, result)
        return {'status': 'completed', 'config': str(path), 'frames': frames,
                'execution_status': result['status'], 'validation': row}


def dispatchable(entry, primary, ordered_configs, guard_tasks=48):
    if primary['status'] != 'running':
        return False
    positions = {str(path): i for i, path in enumerate(ordered_configs)}
    active = [positions[path] for path in primary.get('active', []) if path in positions]
    if not active:
        return False
    return positions[entry['config']] > max(active) + guard_tasks


def run_assistance(plan_path, concurrent=16, reader_path=None):
    plan_path = Path(plan_path).resolve()
    plan = json.loads(plan_path.read_text())
    directory = plan_path.parent
    if plan.get('official_reader_required') and not reader_path:
        raise ValueError('This assistance plan requires the official reader')
    master = json.loads(Path(plan['primary_plan']).read_text())
    ordered = [entry['config'] for entry in master['tasks']]
    primary_status = Path(plan['primary_status'])
    queue = list(plan['tasks'])
    status = {'status': 'running', 'host': platform.node(), 'started_at': time.time(),
              'planned_tasks': len(queue), 'concurrent_datasets': concurrent, 'completed': 0,
              'already_published': 0, 'delegated_to_primary': 0, 'execution_failed': 0,
              'validation_failed': 0, 'active': [], 'remaining': len(queue)}
    with (directory / '.assist.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ProcessPoolExecutor(concurrent, mp_context=multiprocessing.get_context('spawn')) as pool:
            pending = {}
            while queue or pending:
                primary = json.loads(primary_status.read_text())
                stale = time.time() - primary.get('updated_at', 0) > 120
                if not stale:
                    while queue and len(pending) < concurrent:
                        entry = queue.pop(0)
                        if Path(entry['config']).with_suffix('.result.json').exists():
                            status['already_published'] += 1
                        elif not dispatchable(entry, primary, ordered, plan.get('guard_tasks', 48)):
                            status['delegated_to_primary'] += 1
                        else:
                            pending[pool.submit(execute_assistance, entry, reader_path, directory / 'validation')] = entry
                status.update(updated_at=time.time(), active=[e['config'] for e in pending.values()],
                              remaining=len(queue), primary_status_stale=stale)
                json_write(directory / 'runtime_status.json', status)
                if not pending:
                    if stale and queue:
                        time.sleep(10)
                        continue
                    break
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    entry = pending.pop(future)
                    try:
                        result = future.result()
                        event = result['status']
                        if event in ('owned_by_another_worker', 'already_published'):
                            status['delegated_to_primary' if event == 'owned_by_another_worker' else event] += 1
                        else:
                            status[event] += 1
                        print(json.dumps(result, ensure_ascii=False), flush=True)
                    except Exception as exc:
                        status['execution_failed'] += 1
                        error = {'config': entry['config'], 'error': f'{type(exc).__name__}: {exc}',
                                 'time': time.time(), 'traceback': traceback.format_exc()}
                        with (directory / 'errors.jsonl').open('a') as handle:
                            handle.write(json.dumps(error) + '\n')
                        print(json.dumps({'status': 'execution_failed', **error}), flush=True)
        status.update(status='partial_failure' if status['execution_failed'] or status['validation_failed'] else 'completed',
                      updated_at=time.time(), finished_at=time.time(), active=[], remaining=len(queue))
        json_write(directory / 'runtime_status.json', status)
        print(json.dumps({'event': 'assistance_finished', **status}), flush=True)
    return status['status'] != 'completed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--concurrent-datasets', type=int, default=16)
    parser.add_argument('--reader-path', type=Path)
    args = parser.parse_args()
    if args.concurrent_datasets < 1:
        parser.error('--concurrent-datasets must be positive')
    try:
        return run_assistance(args.plan, args.concurrent_datasets, args.reader_path)
    except BaseException as exc:
        json_write(args.plan.parent / 'coordinator_error.json',
                   {'time': time.time(), 'error': f'{type(exc).__name__}: {exc}', 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
