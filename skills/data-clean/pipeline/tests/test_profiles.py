import json
import pytest

from data_clean.profiles import generic_config


@pytest.mark.parametrize('collection,minimum', [('Dexora',20),('GR00T-X-Embodiment-Sim',50)])
def test_requested_collection_minimum_applies_at_all_source_rates(tmp_path,collection,minimum):
    root=tmp_path/collection/'task'
    (root/'meta').mkdir(parents=True)
    (root/'meta/info.json').write_text(json.dumps({'fps':10,'features':{
        'observation.allegro_joint_position':{'dtype':'float32','shape':[16]}}}))
    config,_=generic_config({'root':str(root)},tmp_path/'clean')
    assert config['datasets'][0]['output']['min_segment_frames']==minimum


def test_modality_velocity_and_effort_are_excluded_from_position_rules(tmp_path):
    root = tmp_path / 'robot'
    (root / 'meta').mkdir(parents=True)
    (root / 'meta/info.json').write_text(json.dumps({'fps': 30, 'features': {
        'observation.state': {'dtype': 'float32', 'shape': [7]}}}))
    (root / 'meta/modality.json').write_text(json.dumps({'state': {
        'joint_qpos': {'start': 0, 'end': 2},
        'joint_qvel': {'start': 2, 'end': 4},
        'joint_qeffort': {'start': 4, 'end': 6},
        'gripper_qvel': {'start': 6, 'end': 7}}}))
    config, _ = generic_config({'root': str(root)}, tmp_path / 'output')
    dataset = config['datasets'][0]
    for rule in dataset['rules']:
        assert rule['params'].get('signal') not in {'joint_qvel', 'joint_qeffort', 'gripper_qvel'}
    trim = next(rule for rule in dataset['rules'] if rule['name'] == 'boundary_static')
    assert trim['params']['signal'] == 'joint_qpos'
    assert trim['params']['guard_signals'] == []
    assert dataset['output']['drop_fields'] == []


def test_separate_state_fields_never_pair_with_themselves(tmp_path):
    root = tmp_path / 'bridge'
    (root / 'meta').mkdir(parents=True)
    features = {name: {'dtype': 'float32', 'shape': [size]} for name, size in
                [('state.ee_pos', 3), ('state.gripper', 1),
                 ('action.delta_ee_pos', 3), ('action.gripper', 1)]}
    (root / 'meta/info.json').write_text(json.dumps({'features': features, 'fps': 5}))
    (root / 'meta/modality.json').write_text(json.dumps({
        'state': {'ee_pos': {'start': 0, 'end': 3}, 'gripper': {'start': 0, 'end': 1}},
        'action': {'delta_ee_pos': {'start': 0, 'end': 3}, 'gripper': {'start': 0, 'end': 1}}}))
    config, notes = generic_config({'root': str(root)}, tmp_path / 'output')
    dataset = config['datasets'][0]
    assert dataset['schema']['ee_pos']['field'] == 'state.ee_pos'
    assert dataset['schema']['gripper_action']['field'] == 'action.gripper'
    assert not any(rule['name'] == 'alignment' for rule in dataset['rules'])
    assert not any(rule['id'].startswith('frozen_') for rule in dataset['rules'])
    assert 'gripper_action' in next(rule for rule in dataset['rules'] if rule['name'] == 'boundary_static')['params']['guard_signals']
    assert any(note['reason'] == 'action_pairing_unresolved' for note in notes)


@pytest.mark.parametrize('collection', ['other', 'HRDexDB__HRDexDB'])
def test_human_mano_is_observation_only_and_object_motion_guards_trimming(tmp_path, collection):
    root = tmp_path / collection / 'human'
    (root / 'meta').mkdir(parents=True)
    (root / 'meta/info.json').write_text(json.dumps({'fps': 30, 'features': {
        'observation.hand_mano': {'dtype': 'float32', 'shape': [220]},
        'observation.object_pose': {'dtype': 'float32', 'shape': [16]}}}))
    config, notes = generic_config({'root': str(root)}, tmp_path / 'clean')
    dataset = config['datasets'][0]
    assert dataset['required_fields'] == ['observation.hand_mano']
    assert not any(rule['name'] in {'alignment', 'spike', 'signal_health'} for rule in dataset['rules'])
    trim = next(rule for rule in dataset['rules'] if rule['name'] == 'boundary_static')
    assert trim['params']['guard_signals'] == ['recorded_object_pose']
    assert {note['reason'] for note in notes} == {'unnamed_state_layout', 'action_field_missing'}
    assert dataset['output']['min_segment_frames'] == (100 if collection=='HRDexDB__HRDexDB' else 7)


def test_declared_future_measured_action_uses_documented_separate_layout(tmp_path):
    root = tmp_path / 'tdex'
    (root / 'meta').mkdir(parents=True)
    info = {'fps': 30, 'action_definition': 'action[t]=measured state[t+1]; terminal frame removed',
            'features': {field: {'dtype': 'float32', 'shape': [size]} for field, size in [
                ('observation.kinova_joint_position', 6), ('observation.allegro_joint_position', 16),
                ('observation.kinova_eef_position', 3), ('action_joint_joint', 22), ('action_eef_joint', 23)]}}
    path = root / 'meta/info.json'
    path.write_text(json.dumps(info))
    config, _ = generic_config({'root': str(root)}, tmp_path / 'clean')
    ds = config['datasets'][0]
    alignment = [rule for rule in ds['rules'] if rule['name'] == 'alignment']
    assert len(alignment) == 3
    allegro = next(rule for rule in alignment if 'allegro' in rule['id'])
    action = ds['schema'][allegro['params']['action_signal']]
    assert action['field'] == 'action_joint_joint' and action['dims'] == list(range(6, 22))
    info.pop('action_definition')
    path.write_text(json.dumps(info))
    config, notes = generic_config({'root': str(root)}, tmp_path / 'clean')
    assert not any(rule['name'] == 'alignment' for rule in config['datasets'][0]['rules'])
    assert any(note['reason'] == 'action_pairing_unresolved' for note in notes)
