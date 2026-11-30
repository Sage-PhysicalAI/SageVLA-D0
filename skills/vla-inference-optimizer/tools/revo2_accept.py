"""Fresh-process acceptance of explicitly selected readaptation candidates."""

import argparse
import copy
import json
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import time

from _revo2_cli import add_model_arguments, parse_model_arguments, directory, model_arguments


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(p)
    p.add_argument('--output',type=directory,required=True)
    p.add_argument('--part',choices=('all','validate','timing','process-service','witness','shapes'),default='all')
    p.add_argument('--samples',type=int,default=50)
    p.add_argument('--warmups',type=int,default=10)
    p.add_argument('--port',type=int,default=18851)
    return parse_model_arguments(p, argv)


_CLI_ARGS = parse_args() if __name__ == '__main__' else None

import numpy as np
import torch

from revo2_readapt import (
    ROOT, Events, digest, fixtures, freeze, load_policy,
    load_service_module, measure, native_inventory, numerics, partition_events, prepared, save,
    service_measure, stats,
)
from revo2_trials import native_trajectory, profile
from vla_inference.adapters.internvla_a15.deployment import Deployment
from vla_inference.adapters.internvla_a15.readaptation import map_tensors, refresh
from vla_inference.validation.autotune import restore_native_plans


def require(check):
    if check.get('passed') is not True:
        raise RuntimeError(f'Acceptance failed: {check}')
    return check


def cache_equal(pair):
    tensors = []
    for tree in pair:
        row = []
        map_tensors(tree, lambda x: row.append(x) or x)
        tensors.append(row)
    checks = [numerics(a.float().cpu().numpy(), b.float().cpu().numpy())
              for a,b in zip(*tensors)]
    return dict(passed=len(tensors[0]) == len(tensors[1]) and bool(checks)
                and all(x['passed'] for x in checks), tensors=len(checks), checks=checks)


def expected_response(wire, adapter, obs, gold):
    action,force = wire.decode_action_prediction(gold[0],adapter.action_stats,
        wire.validate_observation(obs,adapter.spec),adapter.spec)
    result = dict(actions=action)
    if force is not None:
        result['predicted_force'] = force
    return result


def response_check(expected, actual):
    checks = {k:numerics(v,actual[k]) for k,v in expected.items()}
    return dict(passed=expected.keys()==actual.keys() and all(x['passed'] for x in checks.values()),
                outputs=checks)


def validate(args,wire,adapter,obs,batches,gold):
    out = args.output/'acceptance'
    out.mkdir(exist_ok=True)
    model = adapter.policy.model
    selection = json.loads((args.output/'selection.json').read_text())
    config = dict(model=args.model,capacity=4,structures=selection['structures'],operators=selection['operators'])
    save(out/'config.json',config)
    if args.part!='witness':
        from revo2_frontend_inventory import observe
        observe(adapter,wire,obs,gold,out)
        directories=[]
        for i,batch in enumerate(batches):
            directory=args.output/f'inventory{i}_reviewed'
            directory.mkdir(exist_ok=True)
            native_inventory(adapter,batch,directory)
            directories.append(directory)
        from a15_inventory import build
        build(directories[0],directories[1:],args.output/'operators_reviewed.yaml')
    # This process generates its own native traces and requires frozen gold identity.
    trajectory = []
    native_checks = []
    for i,batch in enumerate(batches):
        value,states = native_trajectory(model,batch,adapter.policy)
        native_checks.append(require(numerics(gold[i],value)))
        trajectory.append(states)
    changed = copy.deepcopy(obs[0])
    for key in ('ego','scene','hand_right'):
        changed[key] = np.roll(changed[key],7,axis=1).copy()
    changed['wrench_tcp_history'] = (-changed['wrench_tcp_history']+.125).astype(np.float32)
    changed_batch = prepared(adapter,wire,changed)
    changed_gold,changed_steps = native_trajectory(model,changed_batch,adapter.policy)
    if batches[0]['observation.input_ids'].shape != changed_batch['observation.input_ids'].shape:
        raise RuntimeError('Changed-input fixture must reuse the same Graph shape')
    (out/'changed.msgpack').write_bytes(wire.packb(changed))
    np.save(out/'changed_gold.npy',changed_gold)
    expected = [expected_response(wire,adapter,x,g) for x,g in zip(obs,gold)]
    (out/'expected.msgpack').write_bytes(wire.packb(expected))
    cfg = Deployment(model,structures=config['structures'],operators=config['operators'],trace=True)
    checks = []
    try:
        with cfg.active(),torch.inference_mode():
            for i in (0,1,2,3,0):
                started=time.perf_counter()
                value = adapter.policy.predict_action_chunk(batches[i]).cpu().numpy()
                request_ms=(time.perf_counter()-started)*1000
                row = dict(fixture=i,output=require(numerics(gold[i],value)),
                    trajectory=[require(numerics(a,b.cpu().numpy()))
                                for a,b in zip(trajectory[i],cfg.graph.last_trajectory)],
                    cache=require(cache_equal(cfg.graph.last_cache_integrity)),
                    request_with_capture_wall_ms=request_ms)
                if len(cfg.graph.last_trajectory)!=10:
                    raise RuntimeError('Incomplete ten-step trajectory')
                checks.append(row)
            mutable = map_tensors(batches[0],lambda x:x.clone())
            addresses = {k:v.data_ptr() for k,v in mutable.items() if isinstance(v,torch.Tensor)}
            ownership = adapter.policy.predict_action_chunk(mutable)
            retained = ownership.clone()
            replay_before = cfg.graph.replays
            for batch,reference,states in ((changed_batch,changed_gold,changed_steps),
                                          (batches[0],gold[0],trajectory[0])):
                refresh(mutable,batch)
                value = adapter.policy.predict_action_chunk(mutable)
                checks.append(dict(same_address=True,output=require(numerics(reference,value.cpu().numpy())),
                    trajectory=[require(numerics(a,b.cpu().numpy())) for a,b in zip(states,cfg.graph.last_trajectory)],
                    cache=require(cache_equal(cfg.graph.last_cache_integrity))))
            require(numerics(retained.cpu().numpy(),ownership.cpu().numpy()))
            assert addresses=={k:v.data_ptr() for k,v in mutable.items() if isinstance(v,torch.Tensor)}
            assert cfg.graph.replays==replay_before+2
            runtime = dict(ae_graphs=len(cfg.graph.pool),ae_replays=cfg.graph.replays,
                partition_replays=cfg.structure.replays,capture_costs=cfg.graph.costs+cfg.structure.costs,
                fallbacks=cfg.graph.pool.fallbacks,output_ownership=True,in_place_input_update=True)
        with torch.inference_mode():
            require(numerics(gold[0],adapter.policy.predict_action_chunk(batches[0]).cpu().numpy()))
        cfg.invalidate('acceptance-revision-2')
        assert len(cfg.graph.pool)==0 and not cfg.structure.storage and not cfg.operators.packed
        with cfg.active(),torch.inference_mode():
            require(numerics(gold[0],adapter.policy.predict_action_chunk(batches[0]).cpu().numpy()))
            try:
                with cfg.graph.lease:
                    adapter.policy.predict_action_chunk(batches[0])
            except RuntimeError as exc:
                assert 'serial non-reentrant' in str(exc)
            else:
                raise RuntimeError('Reentrant Graph use was not rejected')
        runtime.update(native_switch=True,revision_recapture=True,reentrant_rejected=True)
    finally:
        cfg.clear()
    # Deliberately exceed capacity; fallback must suspend every selected optimization.
    limited = Deployment(model,structures=config['structures'],operators=config['operators'],capacity=1)
    try:
        with limited.active(),torch.inference_mode():
            for i in (0,1,0):
                require(numerics(gold[i],adapter.policy.predict_action_chunk(batches[i]).cpu().numpy()))
        assert limited.graph.pool.fallbacks.get('shape capacity')==1
        runtime['capacity_fallback'] = limited.graph.pool.fallbacks
    finally:
        limited.clear()
    call = [batches[0][k] for k in ('observation.pixel_values','observation.image_grid_thw',
            'observation.input_ids','observation.attention_mask','observation.state')]
    kw = dict(force=batches[0].get('observation.force'),num_steps=9)
    with torch.inference_mode():
        native9 = model.sample_actions(*call,**kw).cpu().numpy()
    fallback = Deployment(model,structures=config['structures'],operators=config['operators'])
    try:
        with fallback.active(),torch.inference_mode():
            require(numerics(gold[0],adapter.policy.predict_action_chunk(batches[0]).cpu().numpy()))
            owned=(len(fallback.structure.storage),len(fallback.operators.storage),len(fallback.operators.packed),len(fallback.graph.pool))
            for _ in range(3):
                require(numerics(native9,model.sample_actions(*call,**kw).cpu().numpy()))
                previous = model.config.num_inference_steps
                try:
                    model.config.num_inference_steps = 9
                    require(numerics(native9,model.sample_actions(*call,force=kw['force']).cpu().numpy()))
                finally:
                    model.config.num_inference_steps = previous
                require(numerics(gold[0],adapter.policy.predict_action_chunk(batches[0]).cpu().numpy()))
            assert owned==(len(fallback.structure.storage),len(fallback.operators.storage),len(fallback.operators.packed),len(fallback.graph.pool))
            runtime['repeated_fallback_storage_stable']=True
        runtime['step_config_fallback'] = fallback.graph.pool.fallbacks
    finally:
        fallback.clear()
    # Physical outputs and force are tested through the real handler on loopback.
    service_observations=list(obs)
    zero_force=copy.deepcopy(obs[0])
    zero_force['wrench_tcp_history']=np.zeros((10,6),np.float32)
    rotated=copy.deepcopy(obs[0])
    rotated['eef_pose'][3:]=np.array([.8,0,.6,0],np.float32)
    rotated['prompt']='Align the tool with the fixture before inserting it into the hole with care'
    extra=[]
    for observation in (zero_force,rotated):
        batch=prepared(adapter,wire,observation)
        with torch.inference_mode():
            native_value=adapter.policy.predict_action_chunk(batch).cpu().numpy()
        expected.append(expected_response(wire,adapter,observation,native_value))
        service_observations.append(observation)
        extra.append(dict(prefix_length=batch['observation.input_ids'].shape[1],
            pose=observation['eef_pose'].tolist(),zero_force=bool(np.count_nonzero(observation['wrench_tcp_history'])==0)))
    (out/'expected.msgpack').write_bytes(wire.packb(expected))
    (out/'service_fixtures.msgpack').write_bytes(wire.packb(service_observations))
    service_cfg = Deployment(model,structures=config['structures'],operators=config['operators'])
    try:
        with service_cfg.active():
            diagnostic,responses = service_measure(wire,adapter,service_observations,12,6,args.port,instrument=True)
        service_checks = [require(response_check(expected[i%len(expected)],value)) for i,value in enumerate(responses)]
    finally:
        service_cfg.clear()
    result = dict(passed=True,native_fresh_process=native_checks,combined_checks=checks,
        lifecycle=runtime,service_checks=service_checks,extra_heldout=extra,diagnostic_service=diagnostic,
        criteria=str(args.output.parent/'criteria.json'),config=config)
    save(out/'numerics.json',result)
    freeze(adapter,out,args=args,fixture_root=args.output)
    print('ACCEPT_NUMERICS',args.model,'passed',flush=True)


def native_parts(adapter,batch,samples):
    events = Events()
    with partition_events(adapter,events),torch.inference_mode():
        for _ in range(samples):
            adapter.policy.predict_action_chunk(batch)
            events.flush()
    return {k:stats(v) for k,v in events.values.items()}


def benchmark(args,wire,adapter,obs,batches):
    out = args.output/'acceptance'
    config = json.loads((out/'config.json').read_text())
    cs,ds = config['structures'],config['operators']
    plans = {'a':None,'b':([],[]),'c':(cs,[]),'d':(cs,ds),'e':(cs,ds)}
    for i,feature in enumerate(cs):
        plans['c_independent_'+feature] = ([feature],[])
        plans['c_incremental_'+feature] = (cs[:i+1],[])
        plans['c_remove_'+feature] = ([v for v in cs if v!=feature],ds)
    for i,feature in enumerate(ds):
        plans['d_independent_'+feature] = (cs,[feature])
        plans['d_incremental_'+feature] = (cs,ds[:i+1])
        plans['d_remove_'+feature] = (cs,[v for v in ds if v!=feature])
    records = {}
    for repeat in range(2):
        names = list(plans) if repeat==0 else list(reversed(plans))
        for name in names:
            features = plans[name]
            cfg = Deployment(adapter.policy.model,structures=features[0],operators=features[1]) if features else None
            try:
                if cfg:
                    cfg.enable()
                timing = measure(adapter,batches[0],args.samples,args.warmups)
                service,_ = service_measure(wire,adapter,[obs[0]],args.samples,args.warmups,args.port,instrument=False)
                runtime = dict(ae_graphs=len(cfg.graph.pool),ae_replays=cfg.graph.replays,
                    partition_replays=dict(cfg.structure.replays),fallbacks=dict(cfg.graph.pool.fallbacks),
                    initialization=cfg.graph.costs+cfg.structure.costs+cfg.operators.costs) if cfg else {}
                if runtime.get('fallbacks'):
                    raise RuntimeError(f'Unexpected fallback in timing: {runtime}')
            finally:
                if cfg:
                    cfg.disable()
                    cfg.clear()
            # Timing-node graphs are deliberately separate from primary measurements.
            parts = profile(adapter,batches[0],args.samples,*features) if features else native_parts(adapter,batches[0],args.samples)
            records.setdefault(name,[]).append(dict(repeat=repeat,model=timing,service=service,
                partitions=parts,runtime=runtime,structures=features[0] if features else [],
                operators=features[1] if features else []))
            save(out/'ablations.json',records)
            print('ACCEPT_TIMING',args.model,repeat,name,timing['wall']['p50'],service['timing']['p50'],flush=True)
    final = records['e']
    release = dict(passed=all(after['service']['timing']['p50'] <= before['service']['timing']['p50']*1.02
        for before,after in zip(records['a'],final)),model_gain=[1-a['model']['wall']['p50']/b['model']['wall']['p50']
        for b,a in zip(records['a'],final)],service_gain=[1-a['service']['timing']['p50']/b['service']['timing']['p50']
        for b,a in zip(records['a'],final)],order='forward then reverse configurations; 2 repeats, no concurrent GPU work')
    save(out/'release.json',release)
    require(release)


def service_command(args, backend, config_path=None):
    cmd = [sys.executable, str(ROOT/'tools/revo2_serve.py'), *model_arguments(args),
           '--backend', backend, '--native-plans', str(args.output/'native_plans.json'),
           '--validation-noise', str(args.output/'noise.npy'), '--port', str(args.port)]
    if config_path is not None:
        cmd += ['--config', str(config_path)]
    return cmd


def process_service(args):
    from websockets.sync.client import connect
    wire = load_service_module(args.target)
    out = args.output/'acceptance'
    expected = wire.unpackb((out/'expected.msgpack').read_bytes())
    observations = (wire.unpackb((out/'service_fixtures.msgpack').read_bytes()) if (out/'service_fixtures.msgpack').exists()
        else [wire.unpackb((args.output/f'fixture{i}.msgpack').read_bytes()) for i in range(4)])
    records = {}
    for label,backend in (('native','native'),('graph_only','graph'),('graph','graph')):
        config_path = None
        if backend=='graph':
            config_path=out/'config.json'
            if label=='graph_only':
                config_path=out/'graph_only.json'
                save(config_path,dict(model=args.model,structures=[],operators=[],capacity=4))
        cmd = service_command(args, backend, config_path)
        with (out/f'{label}_server.log').open('w') as log:
            process = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            try:
                started = time.monotonic()
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f'Server exited: {out/label}_server.log')
                    try:
                        with socket.create_connection(('127.0.0.1',args.port),timeout=1):
                            break
                    except OSError:
                        if time.monotonic()-started>240:
                            raise RuntimeError('Service process startup timeout')
                        time.sleep(.5)
                ready_seconds=time.monotonic()-started
                checks = []
                with connect(f'ws://127.0.0.1:{args.port}',compression=None,max_size=None) as client:
                    metadata = wire.unpackb(client.recv())
                    assert metadata['acceleration']==backend
                    for i in (*range(len(observations)),0):
                        client.send(wire.packb(observations[i]))
                        checks.append(require(response_check(expected[i],wire.unpackb(client.recv()))))
                with connect(f'ws://127.0.0.1:{args.port}',compression=None,max_size=None) as client:
                    client.recv()
                    client.send(wire.packb({}))
                    invalid = client.recv()
                    assert isinstance(invalid,str) and 'Error' in invalid
                with connect(f'ws://127.0.0.1:{args.port}',compression=None,max_size=None) as client:
                    client.recv()
                    client.send(wire.packb(observations[0]))
                    checks.append(require(response_check(expected[0],wire.unpackb(client.recv()))))
                records[label] = dict(passed=True,command=cmd,metadata=metadata,checks=checks,
                    invalid_then_valid=True,startup_seconds=ready_seconds,
                    total_validation_seconds=time.monotonic()-started,pid=process.pid)
            finally:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        save(out/'process_service.json',records)
        print('PROCESS_SERVICE',args.model,label,'passed',flush=True)


def witness(args,wire,adapter,obs,batches):
    out=args.output/'acceptance'
    config=json.loads((out/'config.json').read_text())
    records={}
    for repeat in range(2):
        for name in (('a','e') if repeat==0 else ('e','a')):
            features=(config['structures'],config['operators']) if name=='e' else None
            cfg=Deployment(adapter.policy.model,structures=features[0],operators=features[1]) if features else None
            try:
                if cfg:
                    cfg.enable()
                timing=measure(adapter,batches[0],args.samples,args.warmups)
                service,_=service_measure(wire,adapter,[obs[0]],args.samples,args.warmups,args.port,instrument=False)
                runtime=dict(ae_graphs=len(cfg.graph.pool),ae_replays=cfg.graph.replays,
                    partition_replays=dict(cfg.structure.replays),fallbacks=dict(cfg.graph.pool.fallbacks),
                    initialization=cfg.graph.costs+cfg.structure.costs+cfg.operators.costs) if cfg else {}
                if runtime.get('fallbacks'):
                    raise RuntimeError('Unexpected witness fallback')
            finally:
                if cfg:
                    cfg.disable()
                    cfg.clear()
            parts=profile(adapter,batches[0],args.samples,*features) if features else native_parts(adapter,batches[0],args.samples)
            records.setdefault(name,[]).append(dict(repeat=repeat,model=timing,service=service,partitions=parts,
                runtime=runtime,structures=features[0] if features else [],operators=features[1] if features else []))
            save(out/'witness_measurements.json',records)
            print('WITNESS',args.model,repeat,name,timing['wall']['p50'],service['timing']['p50'],flush=True)
    release=dict(passed=all(e['service']['timing']['p50']<=a['service']['timing']['p50']*1.02
        for a,e in zip(records['a'],records['e'])),source='acceptance/provenance.json',
        note='Fresh-process final-code witness after fallback-binding lifetime fix; native/accelerated tensor computation and selected operators are unchanged from full ablations')
    save(out/'witness_release.json',release)
    require(release)


def shape_benchmark(args,wire,adapter,obs,batches,gold):
    out=args.output/'acceptance'
    config=json.loads((out/'config.json').read_text())
    records={str(i):dict(prefix_length=batch['observation.input_ids'].shape[1],a=[],e=[])
             for i,batch in enumerate(batches)}
    for repeat in range(2):
        for i in (range(len(batches)) if repeat==0 else reversed(range(len(batches)))):
            for name in (('a','e') if repeat==0 else ('e','a')):
                features=(config['structures'],config['operators']) if name=='e' else None
                cfg=Deployment(adapter.policy.model,structures=features[0],operators=features[1]) if features else None
                try:
                    if cfg:
                        cfg.enable()
                    with torch.inference_mode():
                        check=require(numerics(gold[i],adapter.policy.predict_action_chunk(batches[i]).cpu().numpy()))
                    timing=measure(adapter,batches[i],args.samples,args.warmups)
                    service,responses=service_measure(wire,adapter,[obs[i]],args.samples,args.warmups,args.port,instrument=False)
                    expected=expected_response(wire,adapter,obs[i],gold[i])
                    service_checks=[require(response_check(expected,response)) for response in responses]
                    runtime=dict(ae_graphs=len(cfg.graph.pool),ae_replays=cfg.graph.replays,
                        partition_replays=dict(cfg.structure.replays),fallbacks=dict(cfg.graph.pool.fallbacks),
                        initialization=cfg.graph.costs+cfg.structure.costs+cfg.operators.costs) if cfg else {}
                    if runtime.get('fallbacks'):
                        raise RuntimeError('Unexpected supported-shape fallback')
                finally:
                    if cfg:
                        cfg.disable()
                        cfg.clear()
                parts=profile(adapter,batches[i],args.samples,*features) if features else native_parts(adapter,batches[i],args.samples)
                records[str(i)][name].append(dict(repeat=repeat,numerics=check,model=timing,service=service,
                    service_checks=service_checks,partitions=parts,runtime=runtime,
                    structures=features[0] if features else [],operators=features[1] if features else []))
                save(out/'shape_measurements.json',records)
                print('SHAPE_TIMING',args.model,i,repeat,name,timing['wall']['p50'],service['timing']['p50'],flush=True)
    release=dict(passed=all(len(row['a'])==len(row['e'])==2 and
        all(e['model']['wall']['p50']<=a['model']['wall']['p50']*.99 and
            e['service']['timing']['p50']<=a['service']['timing']['p50']*1.02
            for a,e in zip(row['a'],row['e'])) for row in records.values()),
        criteria='All four observed shape families: two opposite-order repeats, model gain>=1%, service regression<=2%, exact all32 and physical service outputs',
        samples=args.samples,warmups=args.warmups)
    freeze(adapter,out/'shape_run',args=args,fixture_root=args.output)
    save(out/'shape_release.json',release)
    require(release)


def main():
    args = _CLI_ARGS or parse_args()
    args.output = args.output.resolve()
    if args.part=='witness':
        for name in ('provenance','numerics','config','fresh_startup'):
            source=args.output/'acceptance'/(name+'.json')
            destination=source.with_name('ablation_'+source.name)
            if source.exists() and not destination.exists():
                shutil.copy2(source,destination)
    if args.part=='process-service':
        process_service(args)
        return
    torch.set_num_threads(4)
    wire = load_service_module(args.target)
    started=time.perf_counter()
    adapter = load_policy(wire,args.model,source=args.source,
                              checkpoint=args.checkpoint,vlm_path=args.vlm_path)
    load_seconds=time.perf_counter()-started
    restore_native_plans(json.loads((args.output/'native_plans.json').read_text()))
    obs,noise = fixtures(wire,args.output)
    adapter.policy.model.sample_noise = lambda shape,device:noise.clone()
    batches = [prepared(adapter,wire,x) for x in obs]
    gold = [np.load(args.output/f'gold{i}.npy') for i in range(4)]
    (args.output/'acceptance').mkdir(exist_ok=True)
    startup=dict(load_seconds_excluding_script_imports=load_seconds,
        first_prepared_native=measure(adapter,batches[0],1,0),
        note='Fresh process with retained on-disk Triton cache and restored natural native plans. First request includes initialization/compilation where any occurs; compiler-only time is not inferred.')
    save(args.output/'acceptance'/('shape_fresh_startup.json' if args.part=='shapes' else 'fresh_startup.json'),startup)
    if args.part in ('all','validate','witness'):
        validate(args,wire,adapter,obs,batches,gold)
    if args.part in ('all','timing'):
        benchmark(args,wire,adapter,obs,batches)
    if args.part=='witness':
        witness(args,wire,adapter,obs,batches)
    if args.part=='shapes':
        shape_benchmark(args,wire,adapter,obs,batches,gold)


if __name__=='__main__':
    main()
