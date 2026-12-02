from argparse import Namespace
from pathlib import Path
import json

import pytest

from data_clean.campaign import campaign_status, execute, plan_configs, watch_campaign, write_config
from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.io import json_write
from data_clean.release import refresh
from data_clean.coverage import refresh as coverage_refresh


def test_watch_processes_audited_dataset_and_stops(tmp_path):
    demo = load_config(create_demo(tmp_path / 'demo', video=False))
    raw = Path(demo['datasets'][0]['input'])
    audit = tmp_path / 'audit'
    json_write(audit / 'audit_config.json', {'root': str(raw.parent)})
    json_write(audit / 'demo/summary.json', {'root': str(raw), 'cameras': [], 'fields': {}})
    json_write(audit / 'summary.json', {'datasets': [{'root': str(raw)}], 'errors': []})
    configs, output = tmp_path / 'configs', tmp_path / 'clean'
    args = Namespace(configs=configs, audit=audit, output=output, workers=1,
                     concurrent_datasets=1, color_policy=None, camera_policy=None,
                     wait_for_pid=None, poll_seconds=.01)
    assert watch_campaign(args) is False
    summary = json.loads((configs / 'watch_summary.json').read_text())
    assert summary['status'] == 'success'
    results = list(configs.glob('*.result.json'))
    assert len(results) == 1
    result = json.loads(results[0].read_text())
    assert result['summary']['datasets']['task']['failed_episodes'] == 0
    assert Path(result['summary']['output_dir']).is_dir()
    assert plan_configs(audit, output, configs, workers=1) == 1
    path = next(configs.glob('*.yaml'))
    original = path.read_text()
    modified = load_config(path)
    modified['datasets'][0]['output']['min_segment_frames'] += 1
    with pytest.raises(ValueError, match='Existing configuration differs'):
        write_config(path, modified)
    assert path.read_text() == original
    release = tmp_path / 'release'
    status = refresh(release, [configs])
    assert status['overall_status'] == 'finished'
    assert status['training_roots'] == 1
    assert (release / 'training_dataset_roots.txt').read_text().strip() == str(Path(result['summary']['output_dir']) / 'task/dataset')
    original_root = str(Path(result['summary']['output_dir']) / 'task/dataset')
    json_write(release / 'output_validation.json', {'datasets': [{'root': original_root, 'source_root': str(raw), 'status': 'failed', 'error': 'action mismatch'}]})
    status = refresh(release, [configs])
    assert status['training_roots'] == 0 and status['overall_status'] == 'partial_failure'
    assert status['output_validation_failures'][0]['error'] == 'action mismatch'
    assert str(raw) in (release / 'problem_original_paths.txt').read_text().splitlines()
    json_write(release / 'output_validation.json', {'datasets': [{'root': original_root, 'status': 'passed'}]})
    assert refresh(release, [configs])['training_roots'] == 1
    json_write(release / 'release_overrides.json', {original_root: {'replacement': str(tmp_path / 'replacement/task/dataset'), 'source_root': str(raw)}})
    status = refresh(release, [configs])
    assert status['training_roots'] == 0 and status['overall_status'] == 'running'
    assert status['pending_replacements'][0]['original'] == original_root
    inventory = {'datasets': [{'root': str(raw), 'collection': 'test', 'episodes': 3, 'frames': 120}]}
    coverage = coverage_refresh(inventory, [configs], release)
    assert coverage['status_counts'] == {'empty_or_withdrawn': 1}
    (release / 'training_dataset_roots.txt').write_text(original_root + '\n')
    assert coverage_refresh(inventory, [configs], release)['status_counts'] == {'training_ready': 1}


def test_release_reports_audit_and_execution_failures(tmp_path):
    configs, output, audit = tmp_path / 'configs', tmp_path / 'release', tmp_path / 'audit'
    configs.mkdir()
    path = configs / 'broken.yaml'
    path.write_text('version: 1\n')
    json_write(audit / 'summary.json', {'datasets': [], 'errors': []})
    assert refresh(output, [configs], audit)['overall_status'] == 'running'
    error = {'config': str(path), 'error': 'Source metadata is incomplete'}
    json_write(configs / 'campaign_errors.json', [error])
    status = refresh(output, [configs], audit)
    assert status['overall_status'] == 'partial_failure'
    assert status['campaigns']['configs']['failed_datasets'] == 1
    assert status['campaigns']['configs']['pending_datasets'] == 0
    assert status['training_roots'] == 0
    # A completed rerun supersedes the earlier error record.
    counts = dict.fromkeys(['input_episodes', 'kept_episodes', 'dropped_episodes', 'failed_episodes', 'input_frames', 'retained_frames'], 0)
    json_write(path.with_suffix('.result.json'), {'config': str(path), 'summary': {'status': 'success', 'dry_run': False, 'output_dir': str(tmp_path / 'empty'), 'datasets': {'task': counts}}})
    assert refresh(output, [configs], audit)['overall_status'] == 'finished'
    report_dir = tmp_path / 'empty/task'
    report_dir.mkdir(parents=True)
    row = {'source_root': '/raw/review', 'source_parquet': '/raw/review/data/file-000.parquet',
           'source_videos': {'front': {'path': '/raw/review/videos/front/file-000.mp4'}}}
    (report_dir / 'problem_episodes.jsonl').write_text(json.dumps(row) + '\n')
    cache = {}
    for _ in range(2):
        refresh(output, [configs], audit, cache)
        assert (output / 'problem_original_parquet_paths.txt').read_text().strip() == row['source_parquet']
        assert (output / 'problem_original_video_paths.txt').read_text().strip() == row['source_videos']['front']['path']
    json_write(audit / 'summary.json', {'datasets': [], 'errors': [{'root': '/raw/incomplete', 'error': 'Missing episodes'}]})
    status = refresh(output, [configs], audit)
    assert status['overall_status'] == 'partial_failure'
    assert status['audit_errors'][0]['root'] == '/raw/incomplete'
    assert '/raw/incomplete' in (output / 'problem_original_paths.txt').read_text().splitlines()


def test_campaign_status_keeps_last_complete_progress_record(tmp_path):
    (tmp_path / 'ongoing.yaml').write_text('version: 1\n')
    record = {'phase': 'episodes', 'completed': 42, 'total': 100}
    (tmp_path / 'ongoing.progress.jsonl').write_bytes((json.dumps(record) + '\n' + '{"completed":').encode())
    status = campaign_status(tmp_path)
    assert status['pending_datasets'] == 1
    assert status['processed_episodes_in_running_tasks'] == 42


def test_release_does_not_reintroduce_user_excluded_source(tmp_path):
    configs, reports = tmp_path / 'configs', tmp_path / 'reports'
    configs.mkdir()
    path = configs / 'ark.yaml'
    source = '/raw/RoboMIND2/Ark/ark/task'
    path.write_text('version: 1\ndatasets:\n  - input: ' + source + '\n')
    counts = dict.fromkeys(['input_episodes', 'kept_episodes', 'dropped_episodes',
                           'failed_episodes', 'input_frames', 'retained_frames'], 1)
    counts['failed_episodes'] = 0
    output = tmp_path / 'removed_ark'
    json_write(path.with_suffix('.result.json'), {'config': str(path), 'summary': {
        'status': 'success', 'dry_run': False, 'output_dir': str(output), 'datasets': {'task': counts}}})
    assert refresh(reports, [configs])['training_roots'] == 1
    json_write(reports / 'output_validation.json', {'datasets': [{
        'root': str(output / 'task/dataset'), 'source_root': source,
        'status': 'failed', 'error': 'historical failure'}]})
    (reports / 'source_exclusions.jsonl').write_text(json.dumps({
        'source_root': source, 'reason': 'User excluded dirty Ark data'}) + '\n')
    for _ in range(2):
        status = refresh(reports, [configs])
        assert status['training_roots'] == 0
        assert status['output_validation_failures'] == []
        assert (reports / 'training_dataset_roots.txt').read_text() == ''
        assert source in (reports / 'problem_original_paths.txt').read_text().splitlines()


def test_campaign_planning_skips_user_excluded_source(tmp_path):
    audit, output, configs = tmp_path / 'audit', tmp_path / 'clean', tmp_path / 'configs'
    source = '/raw/RoboMIND2/Ark/ark/task'
    json_write(audit / 'task/summary.json', {'root': source})
    reports = output / '_reports'
    reports.mkdir(parents=True)
    (reports / 'source_exclusions.jsonl').write_text(json.dumps({
        'source_root': source, 'reason': 'User excluded dirty Ark data'}) + '\n')
    # No source metadata is needed: exclusions take effect before data/config generation.
    assert plan_configs(audit, output, configs) == 0
    assert not list(configs.glob('*.yaml'))


def test_campaign_duplicate_task_does_not_truncate_log(tmp_path):
    import fcntl
    config = tmp_path / 'task.yaml'
    config.write_text('version: 1\n')
    log = config.with_suffix('.progress.jsonl')
    log.write_text('{"phase":"episodes","completed":42}\n')
    with config.with_suffix('.run.lock').open('a') as active:
        fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match='already running'):
            execute(config)
    assert log.read_text() == '{"phase":"episodes","completed":42}\n'
    assert not list(tmp_path.glob('.*.tmp-*'))
