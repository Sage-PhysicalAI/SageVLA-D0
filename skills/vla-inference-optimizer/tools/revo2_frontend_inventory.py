"""Observe preprocessing, postprocessing and serialization at native call sites."""

import dataclasses
import inspect

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
import yaml

from a15_inventory import flatten, lookup, patterns
from revo2_readapt import describe, prepared


def schema(value):
    if isinstance(value,np.ndarray):
        return dict(shape=list(value.shape),dtype=str(value.dtype),device='cpu',
                    strides=[x//value.itemsize for x in value.strides],
                    layout='contiguous' if value.flags.c_contiguous else 'strided')
    if isinstance(value,torch.Tensor):
        return describe(value)
    if dataclasses.is_dataclass(value):
        return {f.name:schema(getattr(value,f.name)) for f in dataclasses.fields(value)}
    if isinstance(value,dict):
        return {k:schema(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [schema(x) for x in value]
    if isinstance(value,bytes):
        return dict(kind='non_tensor',description=f'binary msgpack payload, {len(value)} bytes')
    return dict(kind='non_tensor',description=repr(value)[:200])


def observe(adapter,wire,observations,gold,out):
    rows = {}
    phase = ['preprocess','InternVLAPolicyAdapter.predict']
    current = [0]

    def record(name,source,args,kw,value,*,snapshot=None):
        ins = flatten(snapshot if snapshot is not None else schema(dict(args=args,kwargs=kw)))
        outs = flatten(schema(value),'out')
        key = (current[0],phase[0],name,repr(ins),repr(outs))
        if key not in rows:
            rows[key] = dict(id=f'frontend/fixture{current[0]}/{len(rows)}/{name}',
                component=phase[0],source=source,semantics=name,inputs=ins,outputs=outs,
                repeats=0,cache=dict(role='no cross-request cache; values rebuilt for every observation'),
                dynamic_scope='Observed CPU image sizes360x640/240x320; prefix358/359/360/362; native outside observed families')
        rows[key]['repeats'] += 1

    def wrap(fn,name=None,component=None):
        native = getattr(fn,'__func__',fn)
        if not inspect.isfunction(native):
            native = type(fn).__call__
        source = f'{inspect.getsourcefile(native)}:{inspect.getsourcelines(native)[1]}'
        def run(*args,**kw):
            previous = list(phase)
            phase[:] = [component or phase[0],source]
            inputs = schema(dict(args=args,kwargs=kw))
            try:
                value = fn(*args,**kw)
                # Transform dictionaries mutate in place; preserve the entry schema.
                record(name or native.__qualname__,source,(),{},value,snapshot=inputs)
                return value
            finally:
                phase[:] = previous
        return run

    class Dispatch(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result = func(*args,**(kwargs or {}))
            record(str(func),phase[1],args,kwargs or {},result)
            return result

    patched = []
    names = ('validate_observation','_as_hwc_uint8','_as_pose','_as_vector','_as_force_history',
        'build_model_state','_image_to_chw_float','quantize_force_history','_sample_to_batch',
        'decode_action_prediction','_decode_eef_delta','_rotations_from_wxyz',
        '_rotations_to_wxyz','_rotation_from_wxyz','packb','unpackb')
    original_transform = adapter.input_transform
    transforms = [wrap(t,type(t).__name__,'preprocess') for t in original_transform.transforms]
    def transform(data):
        for fn in transforms:
            data = fn(data)
        return data
    adapter.input_transform = transform
    try:
        for name in names:
            fn = getattr(wire,name)
            component = ('serialization' if name in ('packb','unpackb') else
                         'postprocess' if name in ('decode_action_prediction','_decode_eef_delta') else None)
            patched.append((name,fn))
            setattr(wire,name,wrap(fn,name,component))
        for i,obs in enumerate(observations):
            current[0] = i
            with Dispatch():
                incoming = wire.unpackb(wire.packb(obs))
                prepared(adapter,wire,incoming)
                validated = wire.validate_observation(incoming,adapter.spec)
                phase[:] = ['postprocess','decode_action_prediction']
                action,force = wire.decode_action_prediction(gold[i][0],adapter.action_stats,validated,adapter.spec)
                payload = dict(actions=action)
                if force is not None:
                    payload['predicted_force'] = force
                wire.unpackb(wire.packb(payload))
            phase[:] = ['preprocess','InternVLAPolicyAdapter.predict']
    finally:
        adapter.input_transform = original_transform
        for name,fn in reversed(patched):
            setattr(wire,name,fn)
    for row in rows.values():
        query = patterns(row['semantics'])
        row['reviews'] = {}
        for stage in ('c','d'):
            matched = {x['id']:x for p in query for x in lookup(p,row['component'],stage)}
            row['reviews'][stage] = dict(experience_search=dict(patterns=query,matched=list(matched),
                component=row['component'],stage=stage,variants={k:v['variants'] for k,v in matched.items()}),
                decision='deferred',reason='Native CPU preprocessing/geometry/serialization retained; boundary profile is smaller than captured AE cost. No numerically accepted CPU replacement measured in this search.')
    (out/'frontend_operators.yaml').write_text(yaml.safe_dump(dict(operators=list(rows.values())),sort_keys=False))
    return len(rows)
