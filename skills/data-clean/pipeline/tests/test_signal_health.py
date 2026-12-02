from pathlib import Path

import numpy as np
import pyarrow as pa

from data_clean.config import load_config
from data_clean.context import EpisodeContext
from data_clean.filters import evaluate
from data_clean.transforms import transform_image
from data_clean.types import EpisodeRef


def context(state, action):
    n = len(state)
    config = load_config({'version': 1, 'run': {'output_dir': '/tmp/signal-health-output'}, 'datasets': [{'id': 'test', 'input': '/tmp/signal-health-source', 'schema': {
        'joint': {'field': 'observation.state', 'dims': [0, 1]}, 'action': {'field': 'action', 'dims': [0, 1]}}, 'rules': [{'id': 'health', 'name': 'signal_health', 'params': {'signal': 'joint', 'check': 'flat_with_companion_motion', 'companion_signal': 'action'}}]}]})
    ds = config['datasets'][0]
    table = pa.table({'observation.state': np.asarray(state).tolist(), 'action': np.asarray(action).tolist(), 'timestamp': np.arange(n)/10})
    ctx = EpisodeContext(EpisodeRef('test', 0, Path('unused'), n), table, ds, {'fps': 10, 'features': {}})
    return ctx, ds['rules'][0]


def test_frozen_arm_requires_companion_motion():
    state = np.full((40, 2), .5)
    ctx, rule = context(state, state)
    assert not evaluate(ctx, rule).drop_episode
    ctx, rule = context(state, np.column_stack([np.linspace(0, 1, 40)]*2))
    assert evaluate(ctx, rule).drop_episode


def test_zero_run_all_dimensions_and_duration():
    state = np.full((40, 2), .5)
    state[12:15] = 0
    ctx, rule = context(state, state)
    rule['params'].update(check='zero', min_zero_duration_s=.2)
    rule['on_hit'] = 'drop_invalid_frames'
    result = evaluate(ctx, rule)
    assert np.flatnonzero(result.invalid).tolist() == [12, 13, 14]
    state[12:15, 1] = .5
    ctx, _ = context(state, state)
    assert evaluate(ctx, rule).status == 'passed'


def test_color_repair_changes_encoded_colors_not_convention():
    original = np.full((8, 8, 3), [230, 20, 10], dtype=np.uint8)
    repaired, convention, _ = transform_image(original, 'front', [{'name': 'swap_red_blue', 'params': {'cameras': 'all'}}], 'RGB')
    assert convention == 'RGB'
    assert repaired[0, 0].tolist() == [10, 20, 230]
    converted, convention, _ = transform_image(original, 'front', [{'name': 'color_space', 'params': {'cameras': 'all', 'target': 'BGR'}}], 'RGB')
    assert convention == 'BGR'
    assert np.array_equal(converted[..., ::-1], original)
