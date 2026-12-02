from pathlib import Path
import numpy as np
import pyarrow as pa
import pytest

from data_clean.config import ConfigError, load_config
from data_clean.context import EpisodeContext
from data_clean.filters import evaluate
from data_clean.types import EpisodeRef


def check(state, action=None, time=None):
    n = len(state)
    cfg = load_config({'version': 1, 'run': {'output_dir': '/tmp/robust-test-output'},
        'datasets': [{'id': 'task', 'input': '/tmp/robust-test-source',
        'schema': {name: {'field': name, 'dims': [0]} for name in ['state', 'action']},
        'rules': [{'id': 'edge', 'name': 'robust_boundary_static', 'params': {
            'signals': {'state': {'max_span': 2, 'max_noise': 4},
                        'action': {'max_span': 0, 'max_noise': 0}}},
            'on_hit': 'drop_redundant_frames'}]}]})
    ds = cfg['datasets'][0]
    table = pa.table({'state': state, 'action': np.zeros(n) if action is None else action,
                      'timestamp': np.arange(n)/30 if time is None else time})
    context = EpisodeContext(EpisodeRef('task', 0, Path('unused'), n), table, ds, {'fps': 30})
    return evaluate(context, ds['rules'][0])


def test_quantized_boundary_noise_trim_keeps_motion_and_original_values():
    noise = np.tile([0, 1, 0, -1], 15)
    state = np.r_[noise, np.arange(20)*3, noise+60].astype(float)
    result = check(state)
    assert result.redundant[:50].all() and result.redundant[-50:].all()
    assert not result.redundant[65:75].any()
    assert np.array_equal(state[:60], noise)


def test_slow_drift_accumulates_span_and_action_motion_stops_trim():
    assert check(np.arange(100)*.2).status == 'passed'
    assert check(np.zeros(100), action=np.arange(100)).status == 'passed'


def test_nonfinite_values_and_time_gap_stop_extension():
    state = np.zeros(100); state[10] = np.nan; state[89] = np.nan
    assert check(state).status == 'passed'
    time = np.arange(100)/30; time[10:] += 2; time[90:] += 2
    assert check(np.zeros(100), time=time).status == 'passed'


@pytest.mark.parametrize('params', [{'signals': {}}, {'signals': {'unknown': {'max_span': 1, 'max_noise': 2}}},
    {'signals': {'state': {'max_span': 1, 'max_noise': -1}}}, {'median_window': 8},
    {'median_window': '9'}, {'keep_frames': '5'}, {'keep_frames': 1}])
def test_invalid_boundary_parameters_rejected(params):
    cfg = {'version': 1, 'run': {'output_dir': '/tmp/test-output'}, 'datasets': [{
        'id': 'task', 'input': '/tmp/test-source', 'schema': {'state': {'field': 'state', 'dims': [0]}},
        'rules': [{'id': 'edge', 'name': 'robust_boundary_static', 'params': {
            'signals': {'state': {'max_span': 1, 'max_noise': 2}}, **params}}]}]}
    with pytest.raises(ConfigError):
        load_config(cfg)


def test_final_segment_boundaries_are_checked_without_repeated_drift_trimming():
    from data_clean.filters.motion import trim_exposed_boundaries
    from data_clean.types import RuleResult
    # An invalid interior interval exposes the noisy tail as a new boundary.
    state = np.r_[np.arange(30)*3, np.tile([90, 91, 90, 89], 10), np.arange(20)*3+120]
    n = len(state)
    ds = load_config({'version': 1, 'run': {'output_dir': '/tmp/edge-output'},
        'datasets': [{'id': 'task', 'input': '/tmp/edge-input',
            'schema': {'state': {'field': 'state', 'dims': [0]}},
            'rules': [{'id': 'edge', 'name': 'robust_boundary_static', 'params': {
                'signals': {'state': {'max_span': 2, 'max_noise': 4}}},
                'on_hit': 'drop_redundant_frames'}]}]})['datasets'][0]
    table = pa.table({'state': state, 'timestamp': np.arange(n)/30})
    c = EpisodeContext(EpisodeRef('task', 0, Path('unused'), n), table, ds, {'fps': 30})
    invalid = np.zeros(n, bool); invalid[65:70] = True
    results = [RuleResult('edge', metrics={'runs': []}), RuleResult('bad', invalid=invalid)]
    segments = trim_exposed_boundaries(c, ds['rules'], results, [(0, 65), (70, n)], 1)
    assert segments == [(0, 35), (70, n)]
    # Cumulative span bounds limit deletion to one pass even for very slow drift.
    slow = pa.table({'state': np.arange(100)*.05, 'timestamp': np.arange(100)/30})
    c = EpisodeContext(EpisodeRef('task', 0, Path('unused'), 100), slow, ds, {'fps': 30})
    result = RuleResult('edge', metrics={'runs': []})
    segments = trim_exposed_boundaries(c, ds['rules'], [result], [(0, 100)], 1)
    assert segments == [(36, 64)]
