"""Dataset routing and cumulative training-window counts for trajectory sampling."""
from lerobot.datasets.pretraining_layout import asset_name
from bisect import bisect_right
import importlib.util
import json
import os
from pathlib import Path
import sys

from audit_manifest import GR, NEW, read, root_filter, validate_manifest, windows

ROOT=Path(__file__).resolve().parent
TRAJECTORY_SAMPLING=ROOT.parent/'trajectory_sampling'
_ROUTE=None

def locate(cdf,ordinal):
    if type(ordinal) is not int or not cdf or not 0<=ordinal<cdf[-1]:
        raise ValueError('train ordinal outside exact population')
    i=bisect_right(cdf,ordinal)
    return i,ordinal-(cdf[i-1] if i else 0)

def start_for(ref,offset):
    if 'valid_start_runs' not in ref:return offset
    for a,b in ref['valid_start_runs']:
        if offset<b-a:return a+offset
        offset-=b-a
    raise ValueError('original start runs exhausted')

class SourceAdapter:
    def __init__(self,name):
        global _ROUTE
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU service only')
        if _ROUTE not in (None,name):raise ValueError('fresh process per schema route required')
        _ROUTE=name;self.name=name;self.delegate=None;self.candidate=None
        manifest_dir = Path(os.environ["D0_TRAIN_MANIFEST_DIR"])
        manifest=read(manifest_dir/asset_name("sources.json"),256*1024)
        routes=validate_manifest(manifest)
        audit=read(manifest_dir/asset_name("population.json"),256*1024)
        assert audit['passed'] and audit['effective_legacy_extension_overlap']==0
        self.audit={r['route']:r for r in audit['records']}
        if name not in GR+NEW:
            sys.path.insert(0,str(TRAJECTORY_SAMPLING))
            spec=importlib.util.spec_from_file_location('trajectory_source_adapter',TRAJECTORY_SAMPLING/'source_adapter.py')
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            self.delegate=module.SourceAdapter(name)
            if name=='RoboMIND2':
                excluded=set(audit['legacy_excluded_roots'])
                assert {r['record']['root'] for r in self.delegate.refs}&excluded==excluded
                self.delegate.refs=[r for r in self.delegate.refs if r['record']['root'] not in excluded]
                self.delegate.cdf=module.cdf(self.delegate.refs,lambda r:r['record']['train_windows'])
                assert len(self.delegate.refs)==408
                assert self.delegate.cdf[-1]==audit['legacy_robo_train_windows']
            self.refs=self.delegate.refs;self.cdf=self.delegate.cdf
            return
        entry=routes[name];path=Path(entry['adapter']);assert path.is_file()
        sys.path.insert(0,str(path.parent))
        spec=importlib.util.spec_from_file_location('trajectory_route_'+name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        if name=='r1pro_default':
            from r1_population import build
            self.candidate=build(module)
            from r1pro_clock import bind
            bind(self.candidate)
        else:
            self.candidate=module.Candidate(candidate_only=True)
        allowed=set(root_filter(entry))
        self.refs=[r for r in self.candidate.refs if r['name'] in allowed and r['split']=='train']
        assert {r['name'] for r in self.refs}==allowed
        ids=[(r['name'],r['episode_index']) for r in self.refs];assert len(ids)==len(set(ids))
        self.cdf=[]
        for r in self.refs:self.cdf.append((self.cdf[-1] if self.cdf else 0)+windows(r))
        assert self.cdf[-1]==self.audit[name]['counts']['train']

    def read(self,ordinal,*,profile=None,draw_ordinal=0):
        if self.delegate is not None:
            return self.delegate.read(ordinal,profile=profile,draw_ordinal=draw_ordinal)
        assert profile is None
        i,offset=locate(self.cdf,ordinal);ref=self.refs[i];start=start_for(ref,offset)
        out,_=self.candidate.read(ref['name'],ref['episode_index'],start,'train')
        sequence=out['trajectory_sequence_audit'];state=out['state_text_audit']
        assert sequence['protected_prefix_complete'] and not sequence['synthetic_eos']
        assert sequence['kept_tokens']<=1536 and state['full_state_visible']
        assert state['state_dimensions']==98
        assert tuple(out['action'].shape)==tuple(out['action_mask'].shape)==(50,98)
        normalization={}
        if self.name=='r1pro_default':
            from r1_population import VERSION
            assert out['prepared98_normalized']==VERSION
            normalization=dict(normalization_version=VERSION,strict_pts_bound=True)
        return out,dict(source=self.name,ordinal=ordinal,split='train',
            detail=dict(name=ref['name'],episode=ref['episode_index'],start=start),
            **normalization,
            semantic_evidence_level=out.get('semantic_evidence_level'),
            rotation_window_validity=out.get('rotation_window_validity'))

    def close(self):
        if self.delegate is not None:self.delegate.close()
        if self.candidate is not None:self.candidate.close()
        self.delegate=self.candidate=None
