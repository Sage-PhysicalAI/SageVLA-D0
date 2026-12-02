"""Track every original dataset, including exclusions and unfinished camera groups."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
import time

import yaml

from .campaign import process_live
from .io import json_write


def refresh(inventory, campaigns, reports, cache=None):
    reports = Path(reports)
    records = {row['root']: {'source_root': row['root'], 'collection': row['collection'],
                            'input_episodes': row['episodes'], 'input_frames': row['frames']}
               for row in inventory['datasets']}
    exclusions = reports / 'source_exclusions.jsonl'
    if exclusions.exists():
        for line in exclusions.read_text().splitlines():
            row = json.loads(line)
            record = records.setdefault(row['source_root'], {'source_root': row['source_root'], 'collection': 'additional_source_release'})
            record.update(status='excluded', reason=row['reason'])
    tasks = defaultdict(list)
    cache = {} if cache is None else cache
    ready_file = reports / 'training_dataset_roots.txt'
    ready = set(ready_file.read_text().splitlines()) if ready_file.exists() else set()
    for directory in campaigns:
        errors = {}
        for filename in ['campaign_errors.json', 'watch_errors.json']:
            path = Path(directory) / filename
            if path.exists():
                errors.update({Path(row['config']).stem: row['error'] for row in json.loads(path.read_text())})
        for path in Path(directory).glob('*.yaml'):
            signature = (path.stat().st_mtime_ns, path.stat().st_size)
            cached = cache.get(str(path))
            if cached is None or cached[0] != signature:
                cached = signature, yaml.safe_load(path.read_text())
                cache[str(path)] = cached
            config = cached[1]
            source = config['datasets'][0]['input']
            if config['run'].get('dry_run'):
                continue
            item = {'config': str(path.resolve()), 'output_dir': config['run']['output_dir'], 'status': 'pending'}
            result_path = path.with_suffix('.result.json')
            if result_path.exists():
                result = json.loads(result_path.read_text())['summary']
                item.update(status=result['status'], counts=result['datasets']['task'])
            elif path.stem in errors:
                item.update(status='execution_failed', error=errors[path.stem])
            elif path.with_suffix('.progress.jsonl').exists():
                item['status'] = 'in_progress'
            item['training_ready'] = str(Path(item['output_dir']) / 'task/dataset') in ready
            tasks[source].append(item)
    status_counts = Counter()
    collections = defaultdict(Counter)
    for root, record in records.items():
        items = tasks.get(root, [])
        record['tasks'] = items
        if record.get('status') != 'excluded':
            states = [item['status'] for item in items]
            if not items:
                record['status'] = 'awaiting_audit_or_config'
            elif any(state not in {'success', 'pending', 'in_progress'} for state in states):
                record['status'] = 'execution_failed'
            elif any(state != 'success' for state in states):
                record['status'] = 'in_progress' if 'in_progress' in states else 'pending'
            elif any(item['training_ready'] for item in items):
                record['status'] = 'training_ready'
            else:
                record['status'] = 'empty_or_withdrawn'
        status_counts[record['status']] += 1
        collections[record['collection']][record['status']] += 1
    rows = sorted(records.values(), key=lambda row: row['source_root'])
    path = reports / 'source_coverage.jsonl'
    temporary = path.with_name('.' + path.name + '.new')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))
    temporary.replace(path)
    path = reports / 'source_coverage.csv'
    temporary = path.with_name('.' + path.name + '.new')
    with temporary.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['source_root', 'collection', 'status', 'input_episodes', 'input_frames', 'planned_tasks', 'ready_tasks', 'reason'])
        for row in rows:
            writer.writerow([row['source_root'], row['collection'], row['status'], row.get('input_episodes'), row.get('input_frames'),
                             len(row['tasks']), sum(item['training_ready'] for item in row['tasks']), row.get('reason', '')])
    temporary.replace(path)
    summary = {'generated_at': time.time(), 'source_roots': len(rows), 'status_counts': dict(status_counts),
               'collections': {name: dict(counts) for name, counts in collections.items()}}
    json_write(reports / 'source_coverage_summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, action='append', required=True)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--watch-pid', type=int, action='append', default=[])
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    inventory = json.loads(args.inventory.read_text())
    cache = {}
    while True:
        summary = refresh(inventory, args.campaign, args.reports, cache)
        print(json.dumps(summary['status_counts']), flush=True)
        if not any(process_live(pid) for pid in args.watch_pid):
            return
        time.sleep(60)


if __name__ == '__main__':
    main()
