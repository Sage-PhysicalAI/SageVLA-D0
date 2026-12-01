"""Regression checks for fresh adaptation failures observed on the real model."""

from dataclasses import replace
from contextlib import nullcontext
import sys
import types

import torch

from vla_inference.adapters.internvla_a15.readaptation import OperatorChanges, StructuralChanges, schedule_proof
from vla_inference.ops.contracts import OperatorCase
from vla_inference.ops.recipes.revo2.dispatch import NORM
from vla_inference.ops.recipes.revo2.fresh_dispatch import supports_rms


def test_new_vlm_lengths_do_not_authorize_ae_or_arbitrary_layout():
    case=OperatorCase('rmsnorm','vlm',(1,360,2048),'bfloat16',
        device='cuda:0',layout='last-dim-contiguous',strides=(737280,2048,1),
        architecture='sm120',compiler='triton3.3.1',numerics=NORM)
    assert supports_rms(case)
    assert not supports_rms(replace(case,component='ae'))
    assert not supports_rms(replace(case,shape=(1,361,2048)))
    assert not supports_rms(replace(case,strides=(737280,2048,2)))
    assert not supports_rms(replace(case,architecture='sm80'))


def test_native_float32_while_schedule_has_ten_steps():
    proof=schedule_proof()
    assert proof['passed'] and proof['steps']==10
    assert proof['times'][0]==1.0
    assert 0.09<proof['times'][-1]<0.11


def test_cache_container_copy_keeps_ae_forward_binding_when_vlm_installed():
    class Expert:
        layers=[]
        def forward(self,*args,**kwargs):
            kwargs['past_key_values'].key_cache[0]='suffix'
            return 'ae'
    class Language:
        def forward(self,*args,**kwargs):
            return 'vlm'
        def _update_linear_attn_mask(self,*args):
            return None
    expert=Expert()
    language=Language()
    model=types.SimpleNamespace(qwen3_5_with_expert=types.SimpleNamespace(
        action_expert=expert,qwen3_5=types.SimpleNamespace(language_model=language)))
    graphs=types.SimpleNamespace(model=model)
    changes=StructuralChanges(graphs,['cache_containers','vlm_graph'])
    cache=types.SimpleNamespace(key_cache=['prefix'],value_cache=[None],conv_states=[None],recurrent_states=[None])
    changes.enable()
    try:
        assert expert.forward(past_key_values=cache,use_cache=False,
                              inputs_embeds=torch.empty(1,100,1024))=='ae'
        assert cache.key_cache==['prefix']
    finally:
        changes.disable()
    assert expert.forward.__self__ is expert


def test_nested_native_autotuner_plan_roundtrip(monkeypatch):
    import triton
    from vla_inference.validation.autotune import native_plans,restore_native_plans
    @triton.jit
    def kernel(X,D:triton.language.constexpr,BT:triton.language.constexpr):
        pass
    config=triton.Config({'BT':8},num_warps=4)
    tuned=triton.autotune(configs=[config],key=['D'],do_bench=lambda *args,**kwargs:None)(kernel)
    wrapped=triton.heuristics({'FLAG':lambda args:True})(tuned)
    tuned.cache[(128,'torch.bfloat16')]=config
    module=types.ModuleType('fla.fresh_roundtrip_test')
    module.kernel=wrapped
    monkeypatch.setitem(sys.modules,module.__name__,module)
    records=[r for r in native_plans() if r['module']==module.__name__]
    assert records[0]['attribute']=='kernel.fn'
    tuned.cache.clear()
    restore_native_plans(records)
    assert tuned.cache[(128,'torch.bfloat16')] is config


def test_dual_mlp_installs_without_vision_feature(monkeypatch):
    from vla_inference.ops.recipes.revo2 import dispatch
    calls=[]
    def run(name,component,x,*args):
        calls.append((name,component))
        return x*2
    monkeypatch.setattr(dispatch,'run',run)
    class Qwen3_5MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj=torch.nn.Linear(2,2,bias=False)
            self.up_proj=torch.nn.Linear(2,2,bias=False)
            self.down_proj=torch.nn.Identity()
        def forward(self,x):
            return x
    mlp=Qwen3_5MLP()
    model=types.SimpleNamespace(qwen3_5_with_expert=types.SimpleNamespace(
        action_expert=torch.nn.Sequential(mlp),qwen3_5=types.SimpleNamespace(language_model=torch.nn.Identity())))
    changes=OperatorChanges(model,['dual_mlp'])
    x=torch.ones(1,2)
    changes.enable()
    try:
        assert torch.equal(mlp(x),x*2)
        assert calls==[('dual_mlp','ae')]
    finally:
        changes.disable()
    assert torch.equal(mlp(x),x)


def test_native_suspend_restores_bindings_without_allocating_new_state(monkeypatch):
    from vla_inference.adapters.internvla_a15 import deployment
    target=types.SimpleNamespace(forward=lambda:'native',flag='native')
    class Graph:
        def __init__(self,model,**kw):
            self.model=model
            self.pool={}
        def enable(self):
            pass
        def disable(self):
            pass
    class Structure:
        def __init__(self,graph,features):
            self.features=set(features)
            self.originals=[]
            self.storage=[]
            self.installs=0
        def enable(self):
            self.installs+=1
            self.storage.append(object())
            self.originals.append((target,'forward',target.forward))
            target.forward=lambda:'structure'
        def disable(self):
            for obj,name,value in reversed(self.originals):
                setattr(obj,name,value)
            self.originals.clear()
    class Operators:
        def __init__(self,model,features):
            self.originals=[]
            self.attributes=[]
            self.storage=[]
            self.packed={}
            self.installs=0
        def enable(self):
            self.installs+=1
            self.storage.append(object())
            self.originals.append((target,target.forward))
            self.attributes.append((target,'flag',target.flag))
            target.forward=lambda:'operator'
            target.flag='operator'
        def disable(self):
            for obj,value in reversed(self.originals):
                obj.forward=value
            for obj,name,value in reversed(self.attributes):
                setattr(obj,name,value)
            self.originals.clear()
            self.attributes.clear()
    monkeypatch.setattr(deployment,'NativeLoopGraphs',Graph)
    monkeypatch.setattr(deployment,'StructuralChanges',Structure)
    monkeypatch.setattr(deployment,'OperatorChanges',Operators)
    cfg=deployment.Deployment(types.SimpleNamespace(),structures=['structure'])
    cfg.enable()
    for _ in range(4):
        with cfg.graph.suspend_extra():
            assert target.forward()=='native' and target.flag=='native'
        assert target.forward()=='operator' and target.flag=='operator'
        cfg.disable()
        assert target.forward()=='native'
        cfg.enable()
    assert cfg.structure.installs==cfg.operators.installs==1
    assert len(cfg.structure.storage)==len(cfg.operators.storage)==1
    cfg.disable()
    cfg.clear()
    assert cfg._parked is None and not cfg.structure.storage and not cfg.operators.storage


def test_capacity_fallback_happens_before_prefix_allocation():
    from vla_inference.adapters.internvla_a15.readaptation import NativeLoopGraphs
    from vla_inference.runtime.stateful_graph import GraphPool,GraphRevision,SerialGraphLease
    graph=object.__new__(NativeLoopGraphs)
    graph.model=types.SimpleNamespace(config=types.SimpleNamespace(block_action_attend_fast_tokens=False))
    graph.contract_fields=()
    graph.contract=()
    graph.lease=SerialGraphLease()
    graph.pool=GraphPool(GraphRevision('test','test'),1)
    graph.pool[('already captured',)]=None
    graph.native_path=nullcontext
    graph.native=lambda *args,**kw:'native'
    graph.last_trajectory=[torch.ones(1)]
    graph.last_cache_integrity=('previous request',)
    def forbidden(*args,**kw):
        raise AssertionError('prefix should not run for an over-capacity shape')
    graph.prefix=forbidden
    assert graph.sample(None,None,torch.ones(1,361,dtype=torch.int64),None,torch.zeros(1,32))=='native'
    assert graph.pool.fallbacks=={'shape capacity':1}
    assert graph.last_trajectory==[]
    assert graph.last_cache_integrity is None
