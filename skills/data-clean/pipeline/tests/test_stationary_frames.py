import numpy as np
import pyarrow as pa

from data_clean.context import EpisodeContext
from data_clean.filters.motion import evaluate
from data_clean.types import EpisodeRef


def test_stationary_runs_respect_action_motion_time_gaps_and_anchor():
    state = np.r_[np.full(20, 1.), np.full(20, 2.), np.full(20, 3.)]
    action = state.copy()
    action[25:30] += np.arange(5)*.01
    time = np.arange(60)/30
    time[45:] += 1
    table = pa.table({'state': state, 'action': action, 'timestamp': time,
                      'torque': np.arange(60), 'source_frame_id': np.arange(60)})
    dataset = {'schema': {s: {'field': s, 'dims': [0], 'representation': 'linear'} for s in ['state','action']}}
    context = EpisodeContext(EpisodeRef('task', 0, None, 60), table, dataset, {'fps':30})
    rule = {'id':'static', 'name':'stationary_frames', 'params':
            {'signal':'state','guard_signals':['action'],'max_abs_step':0,
             'guard_max_abs_step':0,'min_duration_s':.5,'keep_frames':7},
            'on_hit':'drop_redundant_frames','on_unable':'report'}
    result = evaluate(context, rule)
    # The beginning is compressed; action motion prevents the middle run.
    assert np.flatnonzero(result.redundant).tolist() == list(range(7,20)) + list(range(52,60))
    assert result.metrics['runs'][1]['start'] == 45


def test_bounded_boundary_static_trims_quantized_jitter_but_keeps_slow_drift():
    def check(hand):
        table = pa.table({'hand':hand,'arm':np.zeros(len(hand)),
                          'timestamp':np.arange(len(hand))/30})
        schema={s:{'field':s,'dims':[0],'representation':'linear'} for s in ['hand','arm']}
        context=EpisodeContext(EpisodeRef('task',0,None,len(hand)),table,{'schema':schema},{'fps':30})
        rule={'id':'jitter','name':'bounded_boundary_static','on_hit':'drop_redundant_frames',
              'on_unable':'report','params':{'signal':'hand','guard_signals':['arm'],
                'max_abs_step':.0016,'max_span':.0016,'guard_max_abs_step':.0005,
                'guard_max_span':.0005,'min_duration_s':.5,'keep_frames':1}}
        return evaluate(context,rule)
    jitter=np.tile([0.,.00153589],15)
    hand=np.r_[jitter, np.linspace(.02,.49,20), jitter+.5]
    result=check(hand)
    assert np.flatnonzero(result.redundant).tolist()==list(range(29))+list(range(51,80))
    # Each step is under tolerance, but the total motion is clearly above it.
    assert check(np.arange(80)*.001).status=='passed'


def test_other_deletions_expose_stationary_segment_boundary():
    from data_clean.filters.motion import trim_exposed_boundaries
    from data_clean.types import RuleResult
    hand=np.r_[np.linspace(0.,1.,30), np.tile([1.,1.00153589],15), np.linspace(1.02,2.,20)]
    table=pa.table({'hand':hand,'arm':np.zeros(len(hand)), 'timestamp':np.arange(len(hand))/30})
    schema={s:{'field':s,'dims':[0],'representation':'linear'} for s in ['hand','arm']}
    ds={'schema':schema,'output':{'min_segment_frames':7}}
    c=EpisodeContext(EpisodeRef('task',0,None,len(hand)),table,ds,{'fps':30})
    rule={'id':'jitter','name':'bounded_boundary_static','on_hit':'drop_redundant_frames','on_unable':'report',
          'params':{'signal':'hand','guard_signals':['arm'],'max_abs_step':.0016,'max_span':.0016,
                    'guard_max_abs_step':.0005,'guard_max_span':.0005,'min_duration_s':.5,'keep_frames':1}}
    boundary=evaluate(c,rule)
    assert boundary.status=='passed'
    invalid=np.zeros(len(hand),bool);invalid[55:60]=True
    segments=trim_exposed_boundaries(c,[rule],[boundary,RuleResult('bad',invalid=invalid)],[(0,55),(60,80)],7)
    assert segments==[(0,30),(60,80)]
