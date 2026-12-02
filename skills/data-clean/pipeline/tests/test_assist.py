import fcntl
import hashlib
from pathlib import Path

import yaml

from data_clean.assist import dispatchable, execute_assistance
from data_clean.config import load_config
from data_clean.demo import create_demo


def prepare(tmp_path):
    config = load_config(create_demo(tmp_path / 'demo', video=False))
    config['datasets'][0]['id'] = 'task'
    path = tmp_path / 'task.yaml'
    path.write_text(yaml.safe_dump(config))
    return {'config': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}, config


def test_helper_checks_before_publishing_and_reuses_result(tmp_path):
    entry, config = prepare(tmp_path)
    result = execute_assistance(entry, validation_dir=tmp_path / 'validation')
    assert result['status'] == 'completed'
    assert result['validation']['status'] == 'passed'
    assert Path(entry['config']).with_suffix('.result.json').exists()
    assert execute_assistance(entry)['status'] == 'already_published'


def test_helper_withholds_result_when_reader_check_fails(tmp_path, monkeypatch):
    entry, config = prepare(tmp_path)
    def fail(*args):
        raise ValueError('Unreadable video')
    monkeypatch.setattr('data_clean.assist.validate_dataset', fail)
    result = execute_assistance(entry, validation_dir=tmp_path / 'validation')
    assert result['status'] == 'validation_failed'
    assert not Path(entry['config']).with_suffix('.result.json').exists()
    assert (Path(config['run']['output_dir']) / 'summary.json').exists()
    assert (tmp_path / 'validation/task.json').exists()


def test_helper_respects_primary_task_lock(tmp_path):
    entry, _ = prepare(tmp_path)
    with Path(entry['config']).with_suffix('.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert execute_assistance(entry)['status'] == 'owned_by_another_worker'


def test_helper_dispatches_only_far_ahead_of_primary():
    ordered = [str(i) for i in range(100)]
    primary = {'status': 'running', 'active': ['0', '15']}
    assert dispatchable({'config': '64'}, primary, ordered)
    assert not dispatchable({'config': '63'}, primary, ordered)
    assert not dispatchable({'config': '15'}, primary, ordered)
    assert not dispatchable({'config': '99'}, {'status': 'completed'}, ordered)
