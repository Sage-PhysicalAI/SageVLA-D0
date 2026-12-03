"""Metadata-only, immutable trajectory population audit; never reads training payloads."""
from lerobot.datasets.pretraining_layout import asset_name, identifier
import os
import argparse
import collections
import json
from pathlib import Path
import stat
import time

B = Path(os.environ["D0_TRAIN_ADAPTER_ROOT"])
GR = ('panda_gripper','panda_hand','arm_profiles','single_panda_eef','gr1_arms','r1pro_default')
NEW = ('HRrobot','RoboMIND2_extension','ManuFacet_gripper')
EXPECTED_CONFIG = dict(trajectory_max_length=1536,tokenize_state=True,
    truncation=identifier("protected-prefix-fast-tail-1536"),continuous_action_horizon=50,
    state_dim=98,action_dim=98,complete_state_and_condition_prefix_required=True,
    trailing_FAST_truncation_allowed=True,synthetic_EOS=False)

def read(path, limit=128*2**20):
    p=Path(path);s=p.lstat()
    assert stat.S_ISREG(s.st_mode) and s.st_size<=limit,(str(p),s.st_size)
    return json.loads(p.read_text())

def validate_manifest(m):
    assert m['revision']==identifier('disjoint-source-manifest') and m['configuration']==EXPECTED_CONFIG
    assert m['supported_scope_handoff_ready'] and not m['new_input_joint_model_verified']
    assert not m['inherit_historical_entries'] and len(m['entries'])==17
    assert any(x['source']=='Feelsight' and not x['candidate_enabled'] for x in m['source_exclusions'])
    routes={}
    for e in m['entries']:
        name=e.get('group',e['source']);assert name not in routes
        assert str(Path(e['adapter'])).startswith(str(B)+'/')
        assert not e['formal_training_enabled']
        routes[name]=e
        if name in GR+NEW:
            assert e['data_ready'] and e['config']==EXPECTED_CONFIG
            roots=root_filter(e);assert len(roots)==len(set(roots))==e['roots']
            assert set(roots)==set(e['root_names'])
    allgr=[n for g in GR for n in routes[g]['route_root_filter']]
    assert len(allgr)==len(set(allgr))==108
    assert len(routes['RoboMIND2_extension']['route_root_filter'])==56
    assert routes['ManuFacet_gripper']['route_root_filter']==['manufacet_gripper']
    assert not set(routes['RoboMIND2_extension']['route_root_filter']) & {'manufacet_gripper'}
    return routes

def root_filter(entry):
    if entry.get('candidate_root_filter_required'):
        return entry['route_root_filter']
    return entry.get('route_root_filter',entry['root_names'])

def windows(r):
    if 'valid_start_runs' in r:
        runs=r['valid_start_runs'];last=-1;total=0
        for a,b in runs:
            assert type(a) is int and type(b) is int and 0<=a<b and a>=last
            total+=b-a;last=b
        for k in ('valid_windows','valid_starts','eligible_windows'):
            if k in r:assert r[k]==total,(k,r[k],total)
        return total
    for k in ('valid_windows','valid_starts','eligible_windows'):
        if k in r:
            n=r[k];assert type(n) is int and n>=0;return n
    raise ValueError('missing original-window population')

def main(manifest,output):
    dest=Path(output);dest.mkdir(parents=True,exist_ok=False)
    (dest/'INTENT.json').write_text(json.dumps(dict(timestamp=time.time(),kind='trajectory-population-metadata',source_rows=0)))
    m=read(manifest,256*1024);routes=validate_manifest(m)
    legacy=read(B/asset_name("robomind/inputs.json"),4*2**20)
    oldroots={r['record']['root'] for r in legacy['roots']}
    assert len(oldroots)==411 and sum(r['record']['train_windows'] for r in legacy['roots'])==57411074
    profiles=read(B/asset_name("extensions/profiles.json"),2**20)
    extroots={profiles[n]['root'] for n in routes['RoboMIND2_extension']['route_root_filter']}
    overlap=oldroots & extroots
    replacement_names=('static_53','static_75','static_90')
    assert len(extroots)==56 and overlap=={profiles[n]['root'] for n in replacement_names},sorted(overlap)
    removed=sum(r['record']['train_windows'] for r in legacy['roots'] if r['record']['root'] in overlap)
    cache={};records=[]
    for name in GR+NEW:
        e=routes[name];p=e['split_reference']
        if p not in cache:cache[p]=read(p)
        split=cache[p];rows=split.get('records',split.get('episodes'))
        assert isinstance(rows,list),(name,list(split))
        allowed=set(root_filter(e));chosen=[r for r in rows if r['name'] in allowed]
        assert {r['name'] for r in chosen}==allowed,name
        ids=[(r['name'],r['episode_index']) for r in chosen];assert len(ids)==len(set(ids))
        counts=collections.Counter();pername={n:collections.Counter() for n in sorted(allowed)}
        for r in chosen:
            assert r['split'] in ('train','held','holdout','test','val'),r['split']
            n=windows(r);counts[r['split']]+=n;pername[r['name']][r['split']]+=n
        assert counts['train']>0 and all(v['train']>0 for v in pername.values())
        records.append(dict(route=name,adapter=e['adapter'],split_reference=p,roots=len(allowed),
            episodes=len(chosen),counts=dict(counts),per_name={k:dict(v) for k,v in pername.items()},
            route_root_filter=root_filter(e),source_rows=0))
    result=dict(passed=True,timestamp=time.time(),revision=m["revision"],logical_entries=17,
        gr_routes=6,gr_roots=108,legacy_robo_roots=411,legacy_robo_retained_roots=408,extension_robo_roots=56,
        overlap_replaced_by_extension=3,legacy_excluded_roots=sorted(overlap),
        legacy_excluded_windows=removed,legacy_robo_train_windows=57411074-removed,
        effective_legacy_extension_overlap=0,source_rows=0,payload_read=False,no_hash=True,
        GPU_verified=False,formal_training_enabled=False,records=records)
    (dest/'RESULT.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**{k:v for k,v in result.items() if k!='records'},'routes':[
        {k:r[k] for k in ('route','roots','episodes','counts')} for r in records]}),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--manifest',required=True);a.add_argument('--output',required=True)
    v=a.parse_args();main(v.manifest,v.output)
