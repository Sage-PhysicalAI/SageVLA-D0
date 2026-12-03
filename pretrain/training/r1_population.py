"""Explicit new normalization contract; original projection/population unchanged."""
from lerobot.datasets.pretraining_layout import asset_name, identifier
import os
import json
from pathlib import Path
VERSION=identifier("r1pro-training-window-moments")
STATS=Path(os.environ["D0_TRAIN_DATA_ROOT"]) / asset_name("normalization/r1pro")

def build(module):
    result=json.loads((STATS/'RESULT.json').read_text())
    assert result['passed'] and result['version']==VERSION
    assert result['tasks']==50 and result['windows']==110542686 and result['train_only']
    assert result['schema_complete'] and result['all_counts_independently_checked']
    records={r['name']:r for r in result['records']}
    assert set(records)==set(module.NAMES) and len(records)==50
    c=module.Candidate.__new__(module.Candidate)
    c.refs=json.loads((module.OLD/'split.json').read_text())['records']
    c.byid={(r['name'],r['episode_index']):r for r in c.refs}
    c.stats={}
    for name in module.NAMES:
        st=json.loads((STATS/name/'stats.json').read_text())
        assert st['version']==VERSION and st['train_only'] and not st['held_fitted']
        assert not st['clipping'] and not st['std_floor'] and st['epsilon_unchanged']==1e-6
        assert st['stats_group']=='groot_sim/'+name+'/arms-bounded-default-eef-gripper'
        c.stats[name]=st
    c.reader={n:module.CompleteNativeReader(module.C/n/'task/dataset',max_table_bytes=512*2**20,max_episode_rows=10000) for n in module.NAMES}
    c.runtime=None
    original_metadata=module.metadata
    def metadata(w,name):
        m=original_metadata(w,name)
        m['normalization'].update(version=VERSION,stats_ref=str(STATS/name/'stats.json'),moments_ref=str(STATS/name/'stats.json'))
        return module.validate(m)
    module.metadata=metadata
    return c
