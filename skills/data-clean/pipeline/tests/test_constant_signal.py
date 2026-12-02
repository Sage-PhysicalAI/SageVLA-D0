from pathlib import Path
import json

import numpy as np
import pyarrow as pa
import pytest

from data_clean.campaign import dataset_config
from data_clean.config import ConfigError, load_config
from data_clean.context import EpisodeContext
from data_clean.filters import evaluate
from data_clean.types import EpisodeRef


def check(twist, position, timestamps=None, **params):
    n = len(twist)
    cfg = load_config({'version': 1, 'run': {'output_dir': '/tmp/constant-check-output'},
        'datasets': [{'id': 'mobile', 'input': '/tmp/constant-check-source',
            'schema': {'twist': {'field': 'action', 'dims': [0, 1]},
                       'position': {'field': 'observation.state', 'dims': [0, 1]}},
            'rules': [{'id': 'base', 'name': 'constant_nonzero_signal',
                       'params': {'signal': 'twist', 'companion_signal': 'position',
                                  'min_duration_s': 1., **params}}]}]})
    ds = cfg['datasets'][0]
    table = pa.table({'action': np.asarray(twist).tolist(),
                      'observation.state': np.asarray(position).tolist(),
                      'timestamp': np.arange(n)/10 if timestamps is None else timestamps})
    ctx = EpisodeContext(EpisodeRef('mobile', 0, Path('unused'), n), table, ds, {'fps': 10})
    return evaluate(ctx, ds['rules'][0])


def test_frozen_nonzero_with_motion_reports_without_deleting():
    t = np.arange(50)/10
    result = check(np.tile([.3, -1.9], (50, 1)), np.c_[np.cos(t), np.sin(t)])
    assert result.status == 'hit'
    assert result.metrics['runs'][0]['start'] == 0
    assert result.metrics['runs'][0]['stop'] == 50
    assert not result.drop_episode and result.invalid is None


def test_stationary_zero_velocity_and_short_or_varying_commands_pass():
    t = np.arange(50)/10
    moving = np.c_[t, t]
    assert check(np.zeros((50, 2)), moving).status == 'passed'
    assert check(np.tile([.3, -1.9], (50, 1)), np.zeros((50, 2))).status == 'passed'
    assert check(np.c_[t, t], moving).status == 'passed'
    twist = np.zeros((50, 2)); twist[10:15] = [.3, -1.9]
    assert check(twist, moving).status == 'passed'


def test_plateaus_do_not_cross_time_gaps_or_nonfinite_rows():
    twist = np.tile([.3, -1.9], (15, 1)); position = np.c_[np.arange(15), np.arange(15)]
    timestamps = np.arange(15)/10; timestamps[7:] += 10
    assert check(twist, position, timestamps).status == 'passed'
    twist[7] = np.nan
    assert check(twist, position).status == 'passed'
    timestamps = np.arange(15)/10; timestamps[5] = timestamps[4]
    assert check(twist, position, timestamps).status == 'unable'


@pytest.mark.parametrize('params', [{'min_duration_s': 0}, {'min_companion_range': 0},
                                   {'companion_signal': None}])
def test_invalid_constant_rule_parameters(params):
    with pytest.raises(ConfigError):
        check(np.ones((20, 2)), np.ones((20, 2)), **params)


@pytest.mark.parametrize('collection', ['other', 'RoboMIND2'])
def test_mobile_generator_retains_constant_chassis_columns(tmp_path, collection):
    root = tmp_path/collection/'agilex_mobile'/'stationary_task'; (root/'meta').mkdir(parents=True)
    fields = {}
    for prefix in ['actions.', 'observation.states.']:
        for side in ['left', 'right']:
            fields[prefix+'arm_'+side+'_position'] = {'shape': [6]}
            fields[prefix+'end_effector_'+side+'_pose'] = {'shape': [7]}
            fields[prefix+'end_effector_'+side+'_position'] = {'shape': [1]}
        fields[prefix+'chassis_pose'] = {'shape': [7]}
        fields[prefix+'chassis_twist'] = {'shape': [6]}
    (root/'meta/info.json').write_text(json.dumps({'features': fields, 'fps': 30}))
    audit = {'root': str(root), 'cameras': [],
             'fields': {f: {'episodes': 5, 'all_zero': 5, 'flat': 5} for f in fields}}
    cfg, notes = dataset_config(audit, tmp_path/'out', numeric_only=True)
    ds = cfg['datasets'][0]
    assert not any('chassis' in f for f in ds['output']['drop_fields'])
    assert len([r for r in ds['rules'] if r['name']=='constant_nonzero_signal']) == 2
    expected = 'drop_episode' if collection == 'RoboMIND2' else 'report'
    assert all(r['on_hit']==expected for r in ds['rules'] if r['name']=='constant_nonzero_signal')
    if collection == 'RoboMIND2':
        assert ds['output']['min_segment_frames'] == 200
        assert len([r for r in ds['rules'] if r['name']=='zero_episode_signal']) == 2
        assert all(len(ds['schema'][r['params']['signal']]['dims'])==7
                   for r in ds['rules'] if r['id'].startswith('base_zero_full_pose_'))
