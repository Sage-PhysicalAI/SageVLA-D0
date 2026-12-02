from pathlib import Path
import hashlib
import json

import pytest
import yaml

from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.io import json_write
from data_clean.resume import run_resume


def prepare(tmp_path):
    config = load_config(create_demo(tmp_path / 'demo', video=False))
    config['datasets'][0]['id'] = 'task'
    configs = tmp_path / 'configs'
    configs.mkdir()
    path = configs / 'task.yaml'
    path.write_text(yaml.safe_dump(config))
    inventory = tmp_path / 'inventory.json'
    json_write(inventory, {'datasets': [{'root': config['datasets'][0]['input'], 'collection': 'test', 'episodes': 3, 'frames': 120}]})
    run_dir = tmp_path / 'resume'
    run_dir.mkdir()
    plan = {'configs': str(configs), 'reports': str(tmp_path / 'reports'), 'baseline_completed': 0,
            'release_campaigns': [str(configs)], 'inventory': str(inventory),
            'tasks': [{'config': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}]}
    plan_path = run_dir / 'plan.json'
    json_write(plan_path, plan)
    return plan_path, path, config


def test_resume_publishes_validates_and_reuses_finished_tasks(tmp_path):
    plan, config_path, config = prepare(tmp_path)
    assert run_resume(plan, concurrent=1) is False
    status = json.loads((plan.parent / 'runtime_status.json').read_text())
    assert status['status'] == 'completed' and status['completed_this_run'] == 1
    assert status['campaign']['completed_datasets'] == 1
    reports = tmp_path / 'reports'
    root = str(Path(config['run']['output_dir']) / 'task/dataset')
    assert (reports / 'training_dataset_roots.txt').read_text().strip() == root
    validation = json.loads((reports / 'output_validation.json').read_text())['datasets']
    assert validation[0]['status'] == 'passed'
    result_before = config_path.with_suffix('.result.json').stat().st_mtime_ns
    assert run_resume(plan, concurrent=1) is False
    assert config_path.with_suffix('.result.json').stat().st_mtime_ns == result_before
    status = json.loads((plan.parent / 'runtime_status.json').read_text())
    assert status['reused_this_run'] == 1 and status['completed_this_run'] == 0


def test_resume_rejects_changed_configs_before_processing(tmp_path):
    plan, config_path, _ = prepare(tmp_path)
    config_path.write_text(config_path.read_text() + '\n# changed\n')
    with pytest.raises(ValueError, match='Planned configuration changed'):
        run_resume(plan, concurrent=1)
    assert not config_path.with_suffix('.result.json').exists()


def test_resume_retains_prior_errors_and_reports_failed_task(tmp_path):
    plan, config_path, config = prepare(tmp_path)
    # Existing directory blocks output publication; never overwrite it.
    root = Path(config['run']['output_dir'])
    root.mkdir()
    (root / 'keep.txt').write_text('keep')
    json_write(config_path.parent / 'campaign_errors.json', [{'config': str(config_path), 'error': 'old error'}])
    assert run_resume(plan, concurrent=1) is True
    assert (root / 'keep.txt').read_text() == 'keep'
    status = json.loads((plan.parent / 'runtime_status.json').read_text())
    assert status['status'] == 'partial_failure' and status['failed_this_run'] == 1
    errors = json.loads((config_path.parent / 'campaign_errors.json').read_text())
    assert len(errors) == 1 and 'Output already exists' in errors[0]['error']
