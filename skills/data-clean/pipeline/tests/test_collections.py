from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
import yaml

from data_clean.collections import scan_manifests
from data_clean.cli import select_datasets
from data_clean.config import ConfigError, load_config
from data_clean.demo import create_demo
from data_clean.engine import run


@pytest.fixture
def folder_config(tmp_path):
    demo = load_config(create_demo(tmp_path / 'demo', video=False))
    folder = tmp_path / 'collection'
    folder.mkdir()
    shutil.copytree(demo['datasets'][0]['input'], folder / 'robot/task_a')
    shutil.copytree(demo['datasets'][0]['input'], folder / 'robot/task_b')
    template = deepcopy(demo['datasets'][0])
    template.pop('id')
    template.pop('input')
    config = {'version': 1, 'run': {'output_dir': 'output'}, 'defaults': template,
              'datasets': [{'id': 'Agilex', 'input': 'collection', 'manifest': 'manifests/Agilex.txt',
                            'rule_overrides': {'trim': {'params': {'keep_frames': 1}}}}]}
    path = tmp_path / 'clean.yaml'
    path.write_text(yaml.safe_dump(config))
    return path, config, folder


def test_scan_cached_roots_and_group_overrides(folder_config, monkeypatch):
    path, _, folder = folder_config
    with pytest.raises(ConfigError, match='Run data-clean scan'):
        load_config(path)
    assert scan_manifests(path) == {'Agilex': 2}
    manifest = path.parent / 'manifests/Agilex.txt'
    assert manifest.read_text().splitlines()[1:] == ['robot/task_a', 'robot/task_b']
    # Runtime must not rediscover a third root or traverse any directory tree.
    shutil.copytree(folder / 'robot/task_a', folder / 'robot/task_c')
    monkeypatch.setattr('data_clean.collections.os.walk', lambda *a, **kw: pytest.fail('runtime discovery'))
    first = load_config(path)
    assert len(first['datasets']) == 2
    assert {d['group_id'] for d in first['datasets']} == {'Agilex'}
    assert len({d['id'] for d in first['datasets']}) == 2
    for dataset in first['datasets']:
        assert next(r for r in dataset['rules'] if r['id'] == 'trim')['params']['keep_frames'] == 1
    first['datasets'][0]['rules'][0]['on_hit'] = 'report'
    assert first['datasets'][1]['rules'][0]['on_hit'] == 'drop_episode'
    assert load_config(load_config(path)) == load_config(path)


@pytest.mark.parametrize('text,reason', [
    ('', 'Empty manifest'),
    ('robot/task_a\nrobot/task_a\n', 'duplicate LeRobot root'),
    ('../demo/raw\n', 'relative and inside'),
    ('robot/missing\n', 'missing meta/info.json'),
])
def test_invalid_manifest_fails_early(folder_config, text, reason):
    path, _, _ = folder_config
    scan_manifests(path)
    (path.parent / 'manifests/Agilex.txt').write_text(text)
    with pytest.raises(ConfigError, match=reason):
        load_config(path)


def test_policy_is_per_root_and_preserves_companion_guards(folder_config):
    path, config, folder = folder_config
    defaults = config['defaults']
    defaults['optional_fields'] = ['optional_eef']
    defaults['field_policy'] = 'fields.json'
    defaults['schema']['eef'] = {'field': 'optional_eef', 'dims': [0]}
    defaults['rules'].append({'id': 'eef_zero', 'name': 'signal_health', 'params': {'signal': 'eef', 'check': 'zero'}})
    next(r for r in defaults['rules'] if r['id'] == 'trim')['params']['guard_signals'] = ['eef', 'gripper']
    for name in ['task_a', 'task_b']:
        info_path = folder / 'robot' / name / 'meta/info.json'
        info = json.loads(info_path.read_text())
        info['features']['optional_eef'] = {'dtype': 'float32', 'shape': [1]}
        info_path.write_text(json.dumps(info))
    (path.parent / 'fields.json').write_text(json.dumps([{'root': str(folder / 'robot/task_a'), 'field': 'optional_eef'}]))
    path.write_text(yaml.safe_dump(config))
    scan_manifests(path)
    a, b = load_config(path)['datasets']
    assert 'eef' not in a['schema'] and 'eef' in b['schema']
    assert not any(r['id'] == 'eef_zero' for r in a['rules'])
    assert 'optional_eef' in a['output']['drop_fields'] and 'optional_eef' not in b['output']['drop_fields']
    assert next(r for r in a['rules'] if r['id'] == 'trim')['params']['guard_signals'] == ['gripper']
    assert next(r for r in b['rules'] if r['id'] == 'trim')['params']['guard_signals'] == ['eef', 'gripper']


def test_group_run_exports_both_tasks_and_replayable_config(folder_config):
    path, _, _ = folder_config
    scan_manifests(path)
    result = run(path)
    assert result['status'] == 'success'
    assert len(result['datasets']) == 2
    output = Path(result['output_dir'])
    index = json.loads((output / 'group_index.json').read_text())
    assert set(index) == {'Agilex'}
    assert {row['relative_input'] for row in index['Agilex']} == {'robot/task_a', 'robot/task_b'}
    assert all((output / row['output'] / 'meta/info.json').is_file() for row in index['Agilex'])
    assert load_config(output / 'resolved_config.yaml') == load_config(path)
    assert all(stats['source_reads'] == 3 and stats['failed_episodes'] == 0 for stats in result['datasets'].values())


def test_unknown_group_rule_or_param_is_rejected(folder_config):
    path, config, _ = folder_config
    scan_manifests(path)
    for override in [{'typo_rule': {'params': {}}}, {'trim': {'params': {'typo_threshold': 1}}}]:
        config['datasets'][0]['rule_overrides'] = override
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ConfigError, match='unknown parameters'):
            load_config(path)


def test_manifest_cannot_be_written_into_any_source(folder_config):
    path, config, _ = folder_config
    config['datasets'][0]['manifest'] = 'collection/roots.txt'
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match='read-only source'):
        scan_manifests(path)
    assert not (path.parent / 'collection/roots.txt').exists()


def test_cli_selects_a_whole_folder_or_one_manifest_root(folder_config):
    path, _, _ = folder_config
    scan_manifests(path)
    config = load_config(path)
    assert len(select_datasets(deepcopy(config), ['Agilex'])['datasets']) == 2
    assert len(select_datasets(deepcopy(config), [config['datasets'][0]['id']])['datasets']) == 1
    with pytest.raises(ConfigError, match='Unknown dataset ids'):
        select_datasets(config, ['typo'])


def test_auto_cameras_does_not_discard_shared_rule_thresholds(folder_config):
    path, config, _ = folder_config
    config['defaults']['cameras'] = 'auto'
    config['defaults']['rules'].append({'id': 'camera_count', 'name': 'camera_count',
                                       'params': {'min_count': 'auto', 'required': 'auto'}})
    config['datasets'][0]['rule_overrides']['camera_count'] = {'params': {'min_count': 2}}
    path.write_text(yaml.safe_dump(config))
    scan_manifests(path)
    for ds in load_config(path)['datasets']:
        params = next(r['params'] for r in ds['rules'] if r['id'] == 'camera_count')
        assert params == {'min_count': 2, 'required': []}


def test_group_temp_and_output_must_be_outside_source_folder(folder_config):
    path, config, _ = folder_config
    scan_manifests(path)
    for update, reason in [({'temp_dir': 'collection/temp'}, 'read-only source folder'),
                           ({'output_dir': 'collection/clean'}, 'independent')]:
        changed = deepcopy(config)
        changed['run'].update(update)
        path.write_text(yaml.safe_dump(changed))
        with pytest.raises(ConfigError, match=reason):
            load_config(path)
