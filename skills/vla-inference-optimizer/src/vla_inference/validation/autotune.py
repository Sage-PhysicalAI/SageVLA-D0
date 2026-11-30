"""Record natural native autotune selections for paired numerical experiments."""

import importlib
import sys


def native_plans():
    from triton.runtime.autotuner import Autotuner
    seen=set()
    result=[]
    for name,module in tuple(sys.modules.items()):
        if not name.startswith(('fla.','transformers.')) or module is None:
            continue
        for attr,value in tuple(vars(module).items()):
            for _ in range(6):
                if isinstance(value,Autotuner) and id(value) not in seen and value.cache:
                    seen.add(id(value))
                    entries=[]
                    for key,config in value.cache.items():
                        entries.append(dict(key=list(key),kwargs=config.kwargs,
                            num_warps=config.num_warps,num_stages=config.num_stages,
                            num_ctas=config.num_ctas,maxnreg=config.maxnreg))
                    result.append(dict(module=name,attribute=attr,entries=entries))
                if not type(value).__module__.startswith(('triton.','fla.')) or not hasattr(value,'fn'):
                    break
                value=value.fn
                attr += '.fn'
    return result


def restore_native_plans(records):
    from triton import Config
    for record in records:
        tuner=importlib.import_module(record['module'])
        for attr in record['attribute'].split('.'):
            tuner=getattr(tuner,attr)
        for entry in record['entries']:
            options={k:entry[k] for k in ('num_warps','num_stages','num_ctas','maxnreg')}
            config=next((c for c in tuner.configs if c.kwargs==entry['kwargs']
                         and all(getattr(c,k)==v for k,v in options.items())),None)
            if config is None:
                raise ValueError('Frozen native autotune configuration no longer exists')
            tuner.cache[tuple(entry['key'])]=config
