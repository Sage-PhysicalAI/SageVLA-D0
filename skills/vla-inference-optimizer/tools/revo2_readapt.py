"""Fresh Revo2 evidence, using only the native target and active toolkit.

No archived experiments, adapters, fixtures, or tuning plans are consulted.
"""

import argparse
import asyncio
from collections import defaultdict
import contextlib
import dataclasses
import inspect
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import threading
import time

from _revo2_cli import (
    ROOT, add_model_arguments, parse_model_arguments, output_path, digest, save, stats,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(p)
    p.add_argument('--output', type=output_path, required=True)
    p.add_argument('--samples', type=int, default=50)
    p.add_argument('--warmups', type=int, default=10)
    p.add_argument('--port', type=int, default=18851)
    p.add_argument('--inventory', action='store_true')
    p.add_argument('--trials', action='store_true')
    return parse_model_arguments(p, argv)


# Parse before loading the GPU stack so --help and configuration errors work
# in an environment without the model's dependencies.
_CLI_ARGS = parse_args() if __name__ == '__main__' else None

import numpy as np
import torch
import yaml

from vla_inference.adapters.internvla_a15.native import load_policy, load_service_module


def command(*args, cwd=None):
    p = subprocess.run(args, cwd=cwd, text=True, capture_output=True)
    return dict(command=list(args), code=p.returncode, stdout=p.stdout, stderr=p.stderr)


def describe(x):
    if isinstance(x, torch.Tensor):
        return dict(shape=list(x.shape), dtype=str(x.dtype), device=str(x.device),
                    strides=list(x.stride()), contiguous=x.is_contiguous(),
                    layout='contiguous' if x.is_contiguous() else 'strided')
    if isinstance(x, (tuple, list)):
        return [describe(v) for v in x]
    if isinstance(x, dict):
        return {str(k): describe(v) for k, v in x.items()}
    if hasattr(x, 'key_cache'):
        return {k: describe(getattr(x, k)) for k in
                ('key_cache', 'value_cache', 'conv_states', 'recurrent_states')}
    return dict(kind='non_tensor', description=repr(x)[:180])


def fixtures(wire, out):
    result = []
    rng = np.random.default_rng(251025)
    for index, prompt in enumerate(('Insert the stick into the round hole',
                                    'Insert the stick carefully into the round hole',
                                    'Insert the stick into the round hole',
                                    'Move the stick towards the hole and align it carefully')):
        shape = (360, 640, 3) if index != 3 else (240, 320, 3)
        obs = {k: rng.integers(0, 256, shape, dtype=np.uint8)
               for k in ('ego', 'scene', 'hand_right')}
        obs.update(eef_pose=np.array([.4 + index * .01, -.1, .3, 1, 0, 0, 0], np.float32),
                   hand_state=np.array([400, 350, 500, 450, 500, 480], np.float32) + index * 3,
                   wrench_tcp_history=rng.normal(0, .2, (10, 6)).astype(np.float32), prompt=prompt)
        path = out / f'fixture{index}.msgpack'
        if path.exists():
            obs = wire.unpackb(path.read_bytes())
        else:
            path.write_bytes(wire.packb(obs))
        result.append(obs)
    noise_path = out / 'noise.npy'
    if not noise_path.exists():
        np.save(noise_path, rng.standard_normal((1, 50, 32), dtype=np.float32))
    return result, torch.from_numpy(np.load(noise_path)).cuda()


def prepared(adapter, wire, obs):
    captured = {}
    original = adapter.policy.predict_action_chunk
    def take(batch):
        captured.update(batch)
        return torch.zeros((1, 50, 32), device=adapter.device)
    adapter.policy.predict_action_chunk = take
    try:
        adapter.predict(wire.validate_observation(obs, adapter.spec))
    finally:
        adapter.policy.predict_action_chunk = original
    return captured


class Events:
    def __init__(self):
        self.values = defaultdict(list)
        self.pairs = []

    @contextlib.contextmanager
    def span(self, name):
        from vla_inference.validation.graph_events import record_external
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        record_external(a)
        try:
            yield
        finally:
            record_external(b)
            self.pairs.append((name, a, b))

    def flush(self):
        torch.cuda.synchronize()
        for name, a, b in self.pairs:
            self.values[name].append(a.elapsed_time(b))
        self.pairs.clear()


@contextlib.contextmanager
def partition_events(adapter, events):
    model = adapter.policy.model
    q = model.qwen3_5_with_expert
    patches = []
    for obj, attr, key in ((q.qwen3_5.visual, 'forward', 'vision'),
                           (q.qwen3_5.language_model, 'forward', 'vlm'),
                           (q.action_expert, 'forward', 'ae_forward')):
        original = getattr(obj, attr)
        def wrap(*args, _fn=original, _key=key, **kwargs):
            with events.span(_key):
                return _fn(*args, **kwargs)
        patches.append((obj, attr, original))
        setattr(obj, attr, wrap)
    # This is a diagnostic copy of the native function with only timing calls.
    import ast
    import textwrap
    original = model.sample_actions
    tree = ast.parse(textwrap.dedent(inspect.getsource(type(model).sample_actions)))
    fn = tree.body[0]
    fn.decorator_list = []
    start = next(i for i, node in enumerate(fn.body) if isinstance(node, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'dt' for t in node.targets))
    span = ast.With(items=[ast.withitem(context_expr=ast.Call(
        func=ast.Attribute(value=ast.Name(id='_events', ctx=ast.Load()), attr='span', ctx=ast.Load()),
        args=[ast.Constant(value='ae_denoise')], keywords=[]))], body=fn.body[start:])
    fn.body[start:] = [span]
    env = dict(inspect.getmodule(type(model)).__dict__, _events=events)
    exec(compile(ast.fix_missing_locations(tree), '<native timing only>', 'exec'), env)
    import types
    model.sample_actions = types.MethodType(env[fn.name], model)
    try:
        yield
    finally:
        model.sample_actions = original
        for obj, attr, original in reversed(patches):
            setattr(obj, attr, original)


def native_inventory(adapter, batch, out):
    import ast
    import inspect
    from torch.utils._python_dispatch import TorchDispatchMode
    modules, functional, handles = {}, {}, []
    stack = []
    phase=['model_control']
    def before(name):
        def hook(mod, args, kwargs):
            stack.append(name)
            if name not in modules:
                fn = inspect.unwrap(type(mod).forward)
                try:
                    location, line = inspect.getsourcefile(fn), inspect.getsourcelines(fn)[1]
                except (OSError, TypeError):
                    location, line = '<builtin>', 0
                item = dict(source=location, line=line, inputs=describe(args), kwargs=describe(kwargs),
                            repeats=0, **{'class':type(mod).__name__})
                if isinstance(mod, torch.nn.Linear):
                    x = args[0]
                    item['gemm'] = dict(M=x.numel() // x.shape[-1], N=mod.out_features,
                                        K=mod.in_features, bias=mod.bias is not None,
                                        weight='[N,K], transposed for X @ W.T')
                modules[name] = item
            modules[name]['repeats'] += 1
        return hook
    def after(name):
        def hook(mod, args, kwargs, output):
            modules[name]['outputs'] = describe(output)
            stack.pop()
        return hook
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            def shape_tree(value):
                if isinstance(value,torch.Tensor):
                    return (tuple(value.shape),tuple(value.stride()),str(value.dtype))
                if isinstance(value,(list,tuple)):
                    return tuple(shape_tree(x) for x in value)
                if isinstance(value,dict):
                    return tuple((k,shape_tree(v)) for k,v in value.items())
                return type(value).__name__
            key = f'{stack[-1] if stack else "model"}/{func}/{shape_tree(args)}/{shape_tree(result)}'
            component = ('ae' if 'action_expert' in key else 'vision' if '.visual' in key
                         else 'vlm' if 'qwen3_5' in key else phase[0])
            if key not in functional:
                functional[key] = dict(id=key, component=component,
                    source=f'{stack[-1] if stack else "sample_actions"} via TorchDispatch',
                    semantics=str(func), inputs={'args':describe(args), 'kwargs':describe(kwargs or {})},
                    outputs={'result':describe(result)}, repeats=0,
                    cache={'role':'see request-local cache contract in architecture.md'})
            functional[key]['repeats'] += 1
            return result
    for name, module in adapter.policy.named_modules():
        if not name:
            continue
        handles.extend((module.register_forward_pre_hook(before(name), with_kwargs=True),
                        module.register_forward_hook(after(name), with_kwargs=True)))
    model=adapter.policy.model
    original_sample=model.sample_actions
    from vla_inference.adapters.internvla_a15.readaptation import compile_method
    def tag(tree):
        body=[]
        for node in tree.body[0].body:
            if isinstance(node,ast.Assign):
                text=ast.unparse(node)
                if '= self.embed_prefix(' in text:
                    body.extend(ast.parse("_inventory_phase[0]='vlm'").body)
                if any(isinstance(t,ast.Name) and t.id=='dt' for t in node.targets):
                    body.extend(ast.parse("_inventory_phase[0]='ae'").body)
            body.append(node)
        tree.body[0].body=body
        return tree
    model.sample_actions=compile_method(model,'sample_actions',tag,{'_inventory_phase':phase})
    patches=[]
    for component,root in (('vlm',model.qwen3_5_with_expert.qwen3_5.language_model),
                           ('ae',model.qwen3_5_with_expert.action_expert)):
        for index,layer in enumerate(root.layers):
            if not hasattr(layer,'linear_attn'):
                continue
            gdn=layer.linear_attn
            for name in ('chunk_gated_delta_rule','causal_conv1d_fn'):
                fn=getattr(gdn,name)
                source_fn=inspect.unwrap(fn)
                source=f'{inspect.getsourcefile(source_fn)}:{inspect.getsourcelines(source_fn)[1]}'
                def wrapper(*args,_fn=fn,_name=name,_component=component,_index=index,_source=source,**kw):
                    value=_fn(*args,**kw)
                    key=f'{_component}.layer{_index}.{_name}'
                    if key not in functional:
                        functional[key]=dict(id=key,component=_component,source=_source,
                            semantics=_name,inputs={'args':describe(args),'kwargs':describe(kw)},
                            outputs={'result':describe(value)},repeats=0,
                            cache={'role':'native FLA/causal-conv operator boundary; prefix request cache and per-step AE copies'})
                    functional[key]['repeats']+=1
                    return value
                patches.append((gdn,name,fn))
                setattr(gdn,name,wrapper)
    try:
        with torch.inference_mode(), Observe():
            adapter.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
    finally:
        model.sample_actions=original_sample
        for obj,name,fn in reversed(patches):
            setattr(obj,name,fn)
        for h in handles:
            h.remove()
    save(out / 'modules.json', modules)
    from a15_inventory import flatten
    for item in functional.values():
        item['inputs']=flatten(item['inputs'])
        item['outputs']=flatten(item['outputs'],'out')
    (out / 'operators.yaml').write_text(yaml.safe_dump({'operators':list(functional.values())}, sort_keys=False))


def freeze(adapter, out, *, args, fixture_root=None):
    fixture_root = Path(fixture_root) if fixture_root else out
    checkpoint = adapter.spec.checkpoint_path
    files = {}
    for path in sorted(checkpoint.iterdir()):
        if path.is_file():
            files[str(path)] = digest(path)
    imported = {}
    for name, module in tuple(sys.modules.items()):
        path = getattr(module, '__file__', None)
        if path and Path(path).is_file() and path.endswith('.py'):
            imported[name] = dict(path=str(Path(path).resolve()), sha256=digest(path))
    for entry in imported.values():
        path=Path(entry['path'])
        destination=out/'source_snapshot'/path.relative_to('/')
        if destination.exists() and digest(destination)!=entry['sha256']:
            destination=out/'source_snapshot_versions'/entry['sha256']/path.relative_to('/')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            shutil.copy2(path,destination)
        entry['snapshot']=str(destination.relative_to(out))
    working_files = {}
    for repository in (ROOT, args.target, args.source):
        listing = command('git','ls-files','-z','--cached','--others','--exclude-standard',cwd=repository)
        working_files[str(repository)] = {
            str(p):digest(p) for name in listing['stdout'].split('\0') if name
            for p in [repository/name] if p.is_file() and 'vla-inference-history' not in p.parts
        }
    save(out / 'provenance.json', dict(checkpoint=files, imported_modules=imported,
        source_root=str(args.source), target=str(args.target), python=sys.executable,
        requested_resources={name: str(getattr(args, name)) for name in
                             ('target', 'source', 'checkpoint', 'vlm_path')},
        environment={k:os.environ[k] for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','TRITON_CACHE_DIR') if k in os.environ},
        git={str(p):{'head':command('git','rev-parse','HEAD',cwd=p),
                      'status':command('git','status','--short',cwd=p),
                      'diff':command('git','diff','--binary',cwd=p)}
             for p in (ROOT,args.target,args.target/'EmbodiedDeployment',args.source)},
        platform=platform.platform(), packages=command(sys.executable,'-m','pip','freeze'),
        gpu=command('nvidia-smi'), config=dataclasses.asdict(adapter.policy.config),
        working_files=working_files,
        external_source_revision=command('git','rev-parse','HEAD',cwd=args.source),
        fixtures={p.name:digest(p) for p in fixture_root.glob('fixture*')}, noise=digest(fixture_root/'noise.npy')))


def numerics(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return dict(passed=a.shape == b.shape and np.isfinite(a).all().item() and np.isfinite(b).all().item()
                and np.array_equal(a,b), shape=list(a.shape), max_abs=float(np.max(np.abs(a-b))), atol=0, rtol=0)


def profiler_evidence(adapter,batch,out,name):
    from torch.profiler import ProfilerActivity, profile, record_function
    with torch.inference_mode(), profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],
                                        record_shapes=True) as prof:
        with record_function('complete_prepared_model'):
            adapter.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out/f'{name}_trace.json'))
    raw=json.loads((out/f'{name}_trace.json').read_text())
    intervals=sorted((e['ts'],e['ts']+e['dur']) for e in raw['traceEvents']
                     if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0)
    union=[]
    for a,b in intervals:
        if union and a<=union[-1][1]:
            union[-1][1]=max(union[-1][1],b)
        else:
            union.append([a,b])
    data=dict(kernel_count=sum(e.get('cat')=='kernel' for e in raw['traceEvents']),
              device_activity_union_ms=sum(b-a for a,b in union)/1000,
              device_envelope_ms=(union[-1][1]-union[0][0])/1000 if union else None,
              activity_sum_ms=sum(b-a for a,b in intervals)/1000,
              overlapping_ms=(sum(b-a for a,b in intervals)-sum(b-a for a,b in union))/1000,
              critical_path='serial prepared-input model; event partitions are nested and not added to service wall',
              trace=str(out/f'{name}_trace.json'),
              kernels=sorted((dict(name=e.key,cuda_us=e.device_time_total,cpu_us=e.cpu_time_total,count=e.count)
                              for e in prof.key_averages()),key=lambda x:x['cuda_us'],reverse=True)[:60])
    save(out/f'{name}_profile.json',data)
    return data


def measure(adapter, batch, samples, warmups):
    with torch.inference_mode():
        for _ in range(warmups):
            adapter.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
        wall, device = [], []
        for _ in range(samples):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t = time.perf_counter()
            a.record()
            adapter.policy.predict_action_chunk(batch)
            b.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter()-t)*1000)
            device.append(a.elapsed_time(b))
    return dict(wall=stats(wall), cuda_event=stats(device))


def service_measure(wire, adapter, observations, samples, warmups, port,*,instrument=True):
    from websockets.sync.client import connect
    import websockets.asyncio.server
    ready = threading.Event()
    state = {}
    server_rows=[]
    active={}
    predict=adapter.predict
    policy_call=adapter.policy.predict_action_chunk
    sample_to_batch=wire._sample_to_batch
    decode=wire.decode_action_prediction
    def to_batch(*args,**kw):
        value=sample_to_batch(*args,**kw)
        active['preprocess_wall_ms']=(time.perf_counter()-active['start'])*1000
        return value
    def policy(*args,**kw):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        t=time.perf_counter()
        a.record()
        value=policy_call(*args,**kw)
        b.record()
        active['model_dispatch_wall_ms']=(time.perf_counter()-t)*1000
        active['model_return']=time.perf_counter()
        active['events']=(a,b)
        return value
    def prediction(*args,**kw):
        active.clear()
        active['start']=time.perf_counter()
        value=predict(*args,**kw)
        now=time.perf_counter()
        active['predict_wall_ms']=(now-active['start'])*1000
        active['result_copy_and_wait_wall_ms']=(now-active['model_return'])*1000
        a,b=active.pop('events')
        active['model_cuda_span_ms']=a.elapsed_time(b)
        return value
    def decoding(*args,**kw):
        t=time.perf_counter()
        value=decode(*args,**kw)
        active['decode_wall_ms']=(time.perf_counter()-t)*1000
        server_rows.append({k:v for k,v in active.items() if k.endswith('_ms')})
        return value
    if instrument:
        adapter.predict=prediction
        adapter.policy.predict_action_chunk=policy
        wire._sample_to_batch=to_batch
        wire.decode_action_prediction=decoding
    async def serve():
        async with websockets.asyncio.server.serve(wire.PolicyServer(adapter).handler,
                '127.0.0.1', port, compression=None, max_size=None):
            state['loop'] = asyncio.get_running_loop()
            state['stop'] = asyncio.Event()
            ready.set()
            await state['stop'].wait()
    def run():
        try:
            asyncio.run(serve())
        except BaseException as exc:
            state['error'] = repr(exc)
            ready.set()
    thread = threading.Thread(target=run)
    thread.start()
    if not ready.wait(30):
        raise RuntimeError('local service startup timeout')
    if 'error' in state:
        raise RuntimeError(state['error'])
    values, responses = [], []
    try:
        with connect(f'ws://127.0.0.1:{port}', compression=None, max_size=None) as client:
            metadata = wire.unpackb(client.recv())
            for index in range(warmups + samples):
                obs = observations[index % len(observations)]
                t = time.perf_counter()
                client.send(wire.packb(obs))
                payload = client.recv()
                if isinstance(payload, str):
                    raise RuntimeError(payload)
                result = wire.unpackb(payload)
                elapsed = (time.perf_counter()-t)*1000
                if index >= warmups:
                    values.append(elapsed)
                    responses.append(result)
    finally:
        state['loop'].call_soon_threadsafe(state['stop'].set)
        thread.join(30)
        adapter.predict=predict
        adapter.policy.predict_action_chunk=policy_call
        wire._sample_to_batch=sample_to_batch
        wire.decode_action_prediction=decode
    measured=server_rows[warmups:]
    breakdown={key:stats([row[key] for row in measured]) for key in measured[0]} if measured else {}
    overhead=[wall-row['predict_wall_ms']-row['decode_wall_ms'] for wall,row in zip(values,measured)]
    return dict(timing=stats(values), metadata=metadata,
                server_breakdown=breakdown,serialization_transport_validation_queue_wall_ms=stats(overhead),
                overlap_policy='CPU dispatch is asynchronous. Result-copy/wait contains GPU completion wait; do not add it to GPU spans. Preprocess wall includes native H2D preparation. Client overhead is paired service wall minus server predict and decode wall.',
                boundary='local client before msgpack encode/send through real PolicyServer.handler to decode; TCP loopback, no compression, serial, no hardware'), responses


def main():
    args = _CLI_ARGS or parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    wire = load_service_module(args.target)
    started = time.perf_counter()
    adapter = load_policy(wire, args.model, source=args.source,
                          checkpoint=args.checkpoint, vlm_path=args.vlm_path)
    load_seconds = time.perf_counter()-started
    obs, noise = fixtures(wire,args.output)
    adapter.policy.model.sample_noise = lambda shape,device: noise.clone()
    batches = [prepared(adapter,wire,x) for x in obs]
    save(args.output/'inputs.json', [describe(x) for x in batches])
    freeze(adapter,args.output,args=args)
    gold, checks = [], []
    for i,batch in enumerate(batches):
        with torch.inference_mode():
            result = adapter.policy.predict_action_chunk(batch).cpu().numpy()
            repeat = adapter.policy.predict_action_chunk(batch).cpu().numpy()
        gold.append(result)
        np.save(args.output/f'gold{i}.npy', result)
        checks.append(numerics(result,repeat))
    save(args.output/'native_numerics.json',checks)
    from vla_inference.validation.autotune import native_plans
    save(args.output/'native_plans.json',native_plans())
    print('NATIVE_NUMERICS', checks, flush=True)
    if not all(x['passed'] for x in checks):
        raise RuntimeError('Native not repeatable under frozen conditions')
    if args.inventory:
        for i,batch in enumerate(batches):
            directory = args.output/f'inventory{i}'
            directory.mkdir(exist_ok=True)
            native_inventory(adapter,batch,directory)
    timing = measure(adapter,batches[0],args.samples,args.warmups)
    events = Events()
    with partition_events(adapter,events):
        # The diagnostic wrapper uses native noise injected through sample_noise.
        model = adapter.policy.model
        old = model.sample_noise
        model.sample_noise = lambda shape,device: noise.clone()
        try:
            with torch.inference_mode():
                for _ in range(args.samples):
                    adapter.policy.predict_action_chunk(batches[0])
                    events.flush()
        finally:
            model.sample_noise = old
    service, responses = service_measure(wire,adapter,[obs[0]],args.samples,args.warmups,args.port)
    np.savez(args.output/'service_native.npz', **{f'{i}_{k}':v for i,r in enumerate(responses) for k,v in r.items()})
    save(args.output/'a_measurements.json',dict(model=timing, partitions={k:stats(v) for k,v in events.values.items()},
        service=service, initialization_seconds=load_seconds,warmups=args.warmups,
        profiling_boundary='separate event-instrumented native run; VLM excludes vision; AE forward includes deepcopy; loop spans dt through final Euler; forward has 10 actual samples per request'))
    profiler_evidence(adapter,batches[0],args.output,'a')
    print('NATIVE_TIMING',timing['wall']['p50'], service['timing']['p50'],flush=True)
    if args.trials:
        from revo2_trials import main as trials
        args.candidates=True
        trials((args,wire,adapter,obs,noise,batches,gold))


if __name__ == '__main__':
    main()
