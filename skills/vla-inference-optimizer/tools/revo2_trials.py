"""Fresh Graph/structure/operator experiments, no prior deployment inputs."""

import argparse
import ast
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

from _revo2_cli import add_model_arguments, parse_model_arguments, directory, model_arguments


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(p)
    p.add_argument('--output',type=directory,required=True)
    p.add_argument('--samples',type=int,default=50)
    p.add_argument('--warmups',type=int,default=10)
    p.add_argument('--port',type=int,default=18851)
    p.add_argument('--candidates',action='store_true')
    p.add_argument('--capture-attempt',choices=('vision','vlm','loop'))
    p.add_argument('--refine',action='store_true')
    p.add_argument('--only-short',action='store_true')
    p.add_argument('--only-feature',choices=('dual_mlp',))
    p.add_argument('--operator-probes',action='store_true')
    return parse_model_arguments(p, argv)


_CLI_ARGS = parse_args() if __name__ == '__main__' else None

import numpy as np
import torch

from revo2_readapt import (
    ROOT, Events, describe, fixtures, load_policy, load_service_module,
    measure, numerics, prepared, save, service_measure, stats, profiler_evidence,
)
from vla_inference.adapters.internvla_a15.readaptation import (
    NativeLoopGraphs, compile_method, map_tensors, schedule_proof,
    StructuralChanges, OperatorChanges,
)
from vla_inference.runtime.stateful_graph import capture_callable


def native_trajectory(model,batch,policy):
    result = []
    class Trace(ast.NodeTransformer):
        def visit_While(self,node):
            node.body.insert(-1,ast.parse('_trajectory.append(x_t.clone())').body[0])
            return node
    method = compile_method(model,'sample_actions',Trace().visit,{'_trajectory':result})
    original = model.sample_actions
    model.sample_actions = method
    try:
        with torch.inference_mode():
            output = policy.predict_action_chunk(batch).cpu().numpy()
            states = [x.cpu().numpy() for x in result]
        return output,states
    finally:
        model.sample_actions = original


def attempt(name,fn):
    try:
        graph,outputs,cost = capture_callable(fn,device='cuda:0',warmups=2)
        graph.replay()
        torch.cuda.synchronize()
        return dict(name=name,passed=True,cost=cost)
    except Exception as exc:
        return dict(name=name,passed=False,error=repr(exc),traceback=traceback.format_exc())


@torch.inference_mode()
def b_attempts(model,batch,policy,selected=None):
    captured = {}
    q = model.qwen3_5_with_expert
    patches = []
    for key,obj in (('vision',q.qwen3_5.visual),('vlm',q.qwen3_5.language_model)):
        original = obj.forward
        def wrap(*args,_fn=original,_key=key,**kw):
            captured[_key] = (args,kw)
            return _fn(*args,**kw)
        patches.append((obj,original))
        obj.forward = wrap
    try:
        with torch.inference_mode():
            policy.predict_action_chunk(batch)
    finally:
        for obj,fn in patches:
            obj.forward = fn
    records = []
    for key,obj in (('vision',q.qwen3_5.visual),('vlm',q.qwen3_5.language_model)):
        if selected and selected!=key:
            continue
        args,kw = captured[key]
        records.append(attempt('unchanged_full_'+key,lambda:obj.forward(*args,**kw)))
    if selected and selected!='loop':
        return records
    helper=NativeLoopGraphs(model)
    values=helper.prefix(*[batch[k] for k in ('observation.pixel_values','observation.image_grid_thw',
        'observation.input_ids','observation.attention_mask','observation.state')],force=batch.get('observation.force'))
    def only_loop(tree):
        fn=tree.body[0]
        index=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='dt' for t in n.targets))
        fn.body=ast.parse('(prefix_pad_masks,past_key_values,prefix_position_ids,noise,lang_tokens,fast_token_mask,state,force,num_steps)=_prefix_values\nbsize=state.shape[0]\ndevice=state.device\ndtype=state.dtype').body+fn.body[index:]
        return tree
    raw_loop=compile_method(model,'sample_actions',only_loop,{'_prefix_values':values})
    records.append(attempt('unchanged_full_native_loop',lambda:raw_loop(None,None,None,None,None)))
    return records


def profile(adapter,batch,samples,structures=(),operators=()):
    model = adapter.policy.model
    q = model.qwen3_5_with_expert
    events = Events()
    # Install features before placing timers around the actual selected boundary.
    graph = NativeLoopGraphs(model,trace=False)
    graph.request_events=events
    graph.enable()
    structure=StructuralChanges(graph,structures)
    structure.enable()
    operator=OperatorChanges(model,operators)
    operator.enable()
    originals = []
    for obj,key in ((q.qwen3_5.visual,'vision'),(q.qwen3_5.language_model,'vlm'),(q.action_expert,'ae_forward')):
        fn = obj.forward
        def wrap(*args,_fn=fn,_key=key,**kw):
            with events.span(_key):
                return _fn(*args,**kw)
        originals.append((obj,fn))
        obj.forward = wrap
    # Diagnostic graphs own timing nodes, separate from acceptance graphs.
    base_loop = graph.loop
    def loop(values):
        events.pairs.clear()
        with events.span('ae_loop_device'):
            value = base_loop(values)
        graph.event_pairs = list(events.pairs)
        return value
    graph.loop = loop
    try:
        with torch.inference_mode():
            adapter.policy.predict_action_chunk(batch)
            events.flush()
            events.values.clear()
            for _ in range(samples):
                adapter.policy.predict_action_chunk(batch)
                events.pairs.extend(graph.event_pairs)
                events.flush()
        return {k:stats(v) for k,v in events.values.items()}
    finally:
        for obj,fn in originals:
            obj.forward = fn
        operator.disable()
        structure.disable()
        graph.disable()
        graph.pool.clear()


from vla_inference.adapters.internvla_a15.deployment import Deployment


class Configuration(Deployment):
    def __init__(self,model,structures=(),operators=(),trace=False):
        super().__init__(model,structures=structures,operators=operators,trace=trace)


def candidate_trials(args,adapter,wire,obs,batches,gold,trajectories):
    out=args.output
    retained_c=[]
    retained_d=[]
    candidates=[]
    only_feature=getattr(args,'only_feature',None)
    label=('_verified_'+only_feature if only_feature else '_short' if getattr(args,'only_short',False) else '_refined' if getattr(args,'refine',False) else '')
    if label:
        previous=json.loads((out/'selection.json').read_text())
        retained_c[:]=previous['structures']
        if getattr(args,'only_short',False) or only_feature:
            retained_d[:]=previous['operators']
        save(out/'selection_initial.json',previous)
    def checkpoint(name,structures,operators):
        cfg=Configuration(adapter.policy.model,structures,operators)
        try:
            with cfg.active():
                timing=measure(adapter,batches[0],args.samples,args.warmups)
                service,responses=service_measure(wire,adapter,[obs[0]],args.samples,args.warmups,args.port)
            parts=profile(adapter,batches[0],args.samples,structures,operators)
            with cfg.active():
                prof=profiler_evidence(adapter,batches[0],out,name)
            result=dict(model=timing,partitions=parts,service=service,capture_costs=cfg.graph.costs+cfg.structure.costs,
                        structures=structures,operators=operators,profile=prof)
            save(out/f'{name}{label}_measurements.json',result)
            return result
        finally:
            cfg.clear()
    c_features=(['vlm_graph','vision_graph'] if label else ['cache_containers','learnable_projection','vlm_graph','vision_graph','skip_ae_state','gdn_constant'])
    d_features=['rms_ae','rms_vlm','rms_vlm_expanded','dual_mlp','qknorm_rope_ae','vision_rope','dual_ab','split_l2','short_gdn']
    if adapter.spec.force_dim:
        d_features.append('force_down16')
    stages=(('d',[only_feature or 'short_gdn']),) if getattr(args,'only_short',False) or only_feature else (('c',c_features),('d',d_features))
    for stage,features in stages:
        checkpoint('before_'+stage,retained_c,retained_d)
        for feature in features:
            cs=([feature] if stage=='c' else list(retained_c))
            ds=([feature] if stage=='d' else [])
            record=dict(id=feature,stage=stage,structures=cs,operators=ds,status='running')
            print('CANDIDATE',feature,flush=True)
            cfg=Configuration(adapter.policy.model,cs,ds,trace=True)
            try:
                checks=[]
                from vla_inference.ops.recipes.revo2.dispatch import selection_audit
                audit={}
                with cfg.active(),torch.inference_mode(),selection_audit(audit):
                    for i,batch in enumerate(batches):
                        cfg.clear()
                        value=adapter.policy.predict_action_chunk(batch).cpu().numpy()
                        states=[x.cpu().numpy() for x in cfg.graph.last_trajectory]
                        checks.append(dict(fixture=i,output=numerics(gold[i],value),steps=len(states),
                            trajectory=[numerics(a,b) for a,b in zip(trajectories[i],states)]))
                record['numerics']=checks
                record['dispatch_audit']=audit
                record['fallbacks']=dict(cfg.graph.pool.fallbacks)
                if stage=='d' and feature=='dual_mlp' and not any(':dual_mlp:' in key for key in audit):
                    raise RuntimeError('Requested dual MLP candidate did not dispatch')
                if record['fallbacks']:
                    record.update(status='rejected',reason='candidate coverage failure: native fallback on validation inputs')
                elif any(not x['output']['passed'] or x['steps']!=10 or not all(v['passed'] for v in x['trajectory']) for x in checks):
                    record.update(status='rejected',reason='bitwise native trajectory/output failure')
                else:
                    cfg.clear()
                    cfg.graph.trace=False
                    control=Configuration(adapter.policy.model,[] if stage=='c' else retained_c,[])
                    repeats=[]
                    try:
                        for repeat in range(2):
                            order=[('baseline',control),('candidate',cfg)] if repeat==0 else [('candidate',cfg),('baseline',control)]
                            row={}
                            for key,item in order:
                                with item.active():
                                    row[key]=measure(adapter,batches[0],args.samples,args.warmups)
                            row['gain_fraction']=1-row['candidate']['wall']['p50']/row['baseline']['wall']['p50']
                            repeats.append(row)
                    finally:
                        control.clear()
                    record['independent_repeats']=repeats
                    if all(r['gain_fraction']>=.01 for r in repeats):
                        if stage=='c':
                            integrated_c=retained_c+[feature]
                            integrated_d=[]
                        else:
                            integrated_c=list(retained_c)
                            integrated_d=retained_d+[feature]
                        # Independent wins are provisional until incremental comparison.
                        current=Configuration(adapter.policy.model,retained_c,retained_d)
                        combined=Configuration(adapter.policy.model,integrated_c,integrated_d)
                        incremental=[]
                        try:
                            for _ in range(2):
                                with current.active():
                                    before=measure(adapter,batches[0],args.samples,args.warmups)
                                with combined.active():
                                    after=measure(adapter,batches[0],args.samples,args.warmups)
                                incremental.append(dict(baseline=before,candidate=after,
                                    gain_fraction=1-after['wall']['p50']/before['wall']['p50']))
                        finally:
                            current.clear()
                            combined.clear()
                        record['incremental_repeats']=incremental
                        if all(r['gain_fraction']>=.01 for r in incremental):
                            retained_c[:]=integrated_c
                            retained_d[:]=integrated_d
                            record.update(status='retained',reason='independent and incremental model medians pass declared 1% in both repeats; service pending')
                        else:
                            record.update(status='rejected',reason='incremental stable benefit criterion not met')
                    else:
                        record.update(status='rejected',reason='independent stable model benefit criterion not met')
            except Exception:
                record.update(status='rejected',reason='candidate runtime/contract failure',error=traceback.format_exc())
            finally:
                cfg.clear()
            candidates.append(record)
            save(out/f'candidate_trials{label}.json',candidates)
            save(out/'selection.json',dict(structures=retained_c,operators=retained_d,provisional=True))
            print('DECISION',feature,record['status'],record['reason'],flush=True)
        checkpoint(stage,retained_c,retained_d)
    checkpoint('e',retained_c,retained_d)


def main(context=None):
    args = context[0] if context is not None else (_CLI_ARGS or parse_args())
    torch.set_num_threads(4)
    out=args.output
    if context is None:
        wire=load_service_module(args.target)
        started=time.perf_counter()
        adapter=load_policy(wire,args.model,source=args.source,
                              checkpoint=args.checkpoint,vlm_path=args.vlm_path)
        print('LOADED',time.perf_counter()-started,flush=True)
        obs,noise=fixtures(wire,out)
    else:
        _,wire,adapter,obs,noise,_,_=context
    model=adapter.policy.model
    from vla_inference.validation.autotune import restore_native_plans
    if context is None:
        restore_native_plans(json.loads((out/'native_plans.json').read_text()))
    model.sample_noise=lambda shape,device:noise.clone()
    batches=[prepared(adapter,wire,x) for x in obs]
    if getattr(args,'capture_attempt',None):
        destination=out/f'b_isolated_attempt_{args.capture_attempt}.json'
        if destination.exists():
            prior=destination.with_name(destination.stem+'_prior01.json')
            index=1
            while prior.exists():
                index+=1
                prior=destination.with_name(destination.stem+f'_prior{index:02d}.json')
            import shutil
            shutil.copy2(destination,prior)
        save(destination,b_attempts(model,batches[0],adapter.policy,selected=args.capture_attempt))
        return
    gold=[np.load(out/f'gold{i}.npy') for i in range(len(obs))]
    trajectories=[]
    for i,batch in enumerate(batches):
        output,states=native_trajectory(model,batch,adapter.policy)
        check=numerics(gold[i],output)
        if not check['passed']:
            from vla_inference.validation.autotune import native_plans
            with torch.inference_mode():
                original=adapter.policy.predict_action_chunk(batch).cpu().numpy()
            np.save(out/f'fresh_native_original{i}.npy',original)
            np.save(out/f'fresh_native_traced{i}.npy',output)
            save(out/'fresh_native_failure.json',dict(fixture=i,check=check,
                original_vs_trace=numerics(original,output),original_vs_gold=numerics(gold[i],original),plans=native_plans()))
            raise RuntimeError('Fresh native does not reproduce baseline; inspect autotune plans')
        trajectories.append(states)
        np.savez(out/f'native_trajectory{i}.npz',**{f'step{j}':v for j,v in enumerate(states)})
    if getattr(args,'operator_probes',False):
        from revo2_operator_probe import probes
        probes(adapter,batches[0],out,args.samples,args.warmups)
    # Failed CUDA capture can poison Torch2.7's allocator. Probe only in an
    # isolated --capture-attempt process; never run a failed probe before timing.
    graph=NativeLoopGraphs(model,trace=True)
    save(out/'schedule.json',schedule_proof())
    graph.enable()
    checks=[]
    try:
        for i in (0,1,0,2,3,0):
            with torch.inference_mode():
                output=adapter.policy.predict_action_chunk(batches[i]).cpu().numpy()
                states=[x.cpu().numpy() for x in graph.last_trajectory]
            item=dict(fixture=i,output=numerics(gold[i],output),
                      trajectory=[numerics(a,b) for a,b in zip(trajectories[i],states)],steps=len(states))
            checks.append(item)
            save(out/'b_numerics.json',checks)
            print('GRAPH_NUMERICS',i,item['output'],len(states),flush=True)
            if len(states)!=10 or not item['output']['passed'] or not all(x['passed'] for x in item['trajectory']):
                raise RuntimeError('Graph numerical failure')
        graph.disable()
        # Own outputs survive later replay; native rollback is independently runnable.
        graph.trace=False
        graph.pool.clear()
        graph.enable()
        with torch.inference_mode():
            retained=adapter.policy.predict_action_chunk(batches[0])
            saved=retained.clone()
            adapter.policy.predict_action_chunk(batches[2])
            ownership=numerics(saved.cpu().numpy(),retained.cpu().numpy())
        graph.disable()
        with torch.inference_mode():
            fallback=numerics(gold[0],adapter.policy.predict_action_chunk(batches[0]).cpu().numpy())
        save(out/'b_lifecycle.json',dict(ownership=ownership,native_switch=fallback))
        graph.enable()
        timing=measure(adapter,batches[0],args.samples,args.warmups)
        service,responses=service_measure(wire,adapter,[obs[0]],args.samples,args.warmups,args.port)
        expected=wire.decode_action_prediction(gold[0][0],adapter.action_stats,
            wire.validate_observation(obs[0],adapter.spec),adapter.spec)
        service_checks=[numerics(expected[0],r['actions']) for r in responses]
        if expected[1] is not None:
            service_checks += [numerics(expected[1],r['predicted_force']) for r in responses]
        save(out/'b_service_numerics.json',service_checks)
        capture_costs=list(graph.costs)
        graph.disable()
        partitions=profile(adapter,batches[0],args.samples)
        save(out/'b_measurements.json',dict(model=timing,service=service,partitions=partitions,
            capture_costs=capture_costs,graph_scope=dict(ae='all10 native denoise_step plus Euler; copies, masks and conditioning retained',
                vision='native: raw full capture attempt in b_capture_attempts.json',
                vlm='native: raw full capture attempt in b_capture_attempts.json')))
        print('B_TIMING',timing['wall']['p50'],service['timing']['p50'],flush=True)
    except BaseException:
        save(out/'b_error.json',dict(error=traceback.format_exc(),costs=graph.costs))
        raise
    finally:
        graph.disable()
        graph.pool.clear()
    if args.candidates:
        candidate_trials(args,adapter,wire,obs,batches,gold,trajectories)


if __name__=='__main__':
    main()
