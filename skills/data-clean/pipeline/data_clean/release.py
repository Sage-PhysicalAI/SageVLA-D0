"""Refresh the authoritative training roots and original review addresses."""
from pathlib import Path
import argparse
import json
import time

from .campaign import campaign_status, process_live
from .io import json_write
from .profiles import SEMANTIC_REVIEW_REASONS


def refresh(output, campaigns, audit=None, report_cache=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    statuses, training, reports, roots = {}, set(), set(), set()
    parquet_paths, video_paths, csv_reports = set(), set(), set()
    override_path = output / 'release_overrides.json'
    overrides = json.loads(override_path.read_text()) if override_path.exists() else {}
    validation_path = output / 'output_validation.json'
    validation_rows = json.loads(validation_path.read_text()).get('datasets', []) if validation_path.exists() else []
    validation_failures = {row['root']: row for row in validation_rows if row.get('status') == 'failed'}
    exclusions_path = output / 'source_exclusions.jsonl'
    excluded_sources = {row['source_root'] for line in exclusions_path.read_text().splitlines()
                        if line.strip() for row in [json.loads(line)]} if exclusions_path.exists() else set()
    excluded_outputs = set()
    for row in validation_failures.values():
        if row.get('source_root'):
            roots.add(row['source_root'])
    pending_replacements = []
    for original, replacement in overrides.items():
        summary_path = Path(replacement['replacement']).parents[1] / 'summary.json'
        if not summary_path.exists() or json.loads(summary_path.read_text()).get('status') != 'success':
            pending_replacements.append({'original': original, **replacement})
        if replacement.get('source_root'):
            roots.add(replacement['source_root'])
    audit_errors = []
    if audit:
        terminal = Path(audit) / 'summary.json'
        errors_path = Path(audit) / 'errors.json'
        if terminal.exists():
            audit_errors = json.loads(terminal.read_text()).get('errors', [])
        elif errors_path.exists():
            audit_errors = json.loads(errors_path.read_text())
        roots.update(error['root'] for error in audit_errors if error.get('root'))
    semantic_notes = []
    previous = output / 'problem_original_paths.txt'
    if previous.exists():
        roots.update(previous.read_text().splitlines())
    for configs in campaigns:
        configs = Path(configs)
        status = campaign_status(configs, output / configs.name)
        statuses[configs.name] = status
        policy_path = configs / 'field_policy.json'
        if policy_path.exists():
            semantic_notes.extend(row for row in json.loads(policy_path.read_text())
                                  if row.get('reason') in SEMANTIC_REVIEW_REASONS)
        results = [json.loads(path.read_text()) for path in configs.glob('*.result.json')]
        for result in results:
            summary = result['summary']
            if summary['dry_run']:
                continue
            root = Path(summary['output_dir'])
            source_root = load_source_config(result['config']) if excluded_sources else None
            if source_root in excluded_sources:
                excluded_outputs.add(str(root / 'task/dataset'))
                continue
            counts = summary['datasets']['task']
            if summary['status'] == 'success' and counts['retained_frames'] > 0 and str(root / 'task/dataset') not in overrides and str(root / 'task/dataset') not in validation_failures:
                training.add(str(root / 'task/dataset'))
            report = root / 'task/problem_episodes.jsonl'
            if report.exists():
                reports.add(str(report))
                csv_report = report.with_suffix('.csv')
                if csv_report.exists():
                    csv_reports.add(str(csv_report))
                stat = report.stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                cached = report_cache.get(str(report)) if report_cache is not None else None
                if cached and cached[0] == signature:
                    addresses = cached[1]
                else:
                    addresses = {'roots': set(), 'parquet': set(), 'videos': set()}
                    with report.open() as handle:
                        for line in handle:
                            row = json.loads(line)
                            addresses['roots'].add(row['source_root'])
                            if row.get('source_parquet'):
                                addresses['parquet'].add(row['source_parquet'])
                            addresses['videos'].update(value['path'] for value in row.get('source_videos', {}).values() if value.get('path'))
                    if report_cache is not None:
                        report_cache[str(report)] = (signature, addresses)
                roots.update(addresses['roots'])
                parquet_paths.update(addresses['parquet'])
                video_paths.update(addresses['videos'])
    coverage_path = output / 'profile_coverage.json'
    if coverage_path.exists():
        for row in json.loads(coverage_path.read_text()).get('datasets', []):
            semantic_notes.extend({'root': row['source_root'], **note} for note in row.get('notes', [])
                                  if note.get('reason') in SEMANTIC_REVIEW_REASONS)
            if row.get('status') == 'unresolved':
                roots.add(row['source_root'])
    if semantic_notes:
        semantic_notes = list({json.dumps(row, sort_keys=True): row for row in semantic_notes}.values())
        path = output / 'dataset_semantics_review.jsonl'
        temporary = output / '.dataset_semantics_review.jsonl.new'
        temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in semantic_notes))
        temporary.replace(path)
    for filename in ['source_exclusions.jsonl', 'timestamp_alignment_review.jsonl',
                     'blank_prompt_review.jsonl', 'color_review.jsonl', 'dataset_semantics_review.jsonl', 'source_metadata_review.jsonl']:
        path = output / filename
        if path.exists():
            with path.open() as handle:
                for line in handle:
                    row = json.loads(line)
                    root = row.get('source_root') or row.get('root')
                    if root:
                        roots.add(root)
    for filename, values in [('training_dataset_roots.txt', training),
                             ('completed_problem_episode_lists.txt', reports),
                             ('completed_problem_csv_lists.txt', csv_reports),
                             ('problem_original_parquet_paths.txt', parquet_paths),
                             ('problem_original_video_paths.txt', video_paths),
                             ('problem_original_paths.txt', roots)]:
        path = output / filename
        temporary = output / ('.' + filename + '.new')
        temporary.write_text('\n'.join(sorted(values)) + ('\n' if values else ''))
        temporary.replace(path)
    validation_failures = {root: row for root, row in validation_failures.items()
                           if row.get('source_root') not in excluded_sources and root not in excluded_outputs}
    unfinished = bool(pending_replacements) or any(s['pending_datasets'] for s in statuses.values()) or (audit is not None and not (Path(audit) / 'summary.json').exists())
    failures = bool(audit_errors) or bool(validation_failures) or any(s['failed_datasets'] or s['totals_of_published_tasks']['failed_episodes'] for s in statuses.values())
    status = {'generated_at': time.time(), 'overall_status': 'running' if unfinished else 'partial_failure' if failures else 'finished',
              'campaigns': statuses, 'training_roots': len(training), 'problem_roots': len(roots), 'pending_replacements': pending_replacements,
              'output_validation_failures': [{'root': root, 'error': row['error']} for root, row in validation_failures.items()]}
    if audit:
        status['other_audit_completed_datasets'] = len(list(Path(audit).glob('*/summary.json')))
        status['audit_errors'] = audit_errors
    json_write(output / 'cleaning_progress.json', status)
    return status


def load_source_config(path):
    """Read the source without validating a historical output configuration."""
    import yaml
    path = Path(path)
    if not path.exists():
        return None
    config = yaml.safe_load(path.read_text())
    datasets = config.get('datasets', [])
    return datasets[0].get('input') if datasets else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--campaign', type=Path, action='append', required=True)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--watch-pid', type=int, action='append', default=[])
    parser.add_argument('--interval', type=float, default=30)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error('interval must be positive')
    report_cache = {}
    while True:
        status = refresh(args.output, args.campaign, args.audit, report_cache)
        if not args.watch_pid or not any(process_live(pid) for pid in args.watch_pid):
            print(json.dumps({key: status[key] for key in ['overall_status', 'training_roots', 'problem_roots']}), flush=True)
            return
        time.sleep(min(args.interval, 60))


if __name__ == '__main__':
    main()
