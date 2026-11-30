"""Fresh shape variants, requiring their own target experiment acceptance."""

from importlib import import_module

from vla_inference.ops.contracts import OperatorCase
from vla_inference.ops.dispatch import Implementation, Registry
from .dispatch import NORM, ELEMENTWISE, _validate_arguments, record_variant

_registry=Registry()


def supports_rms(case):
    return (case.component=='vlm' and case.shape[0]==1 and len(case.shape) in (3,4)
            and case.shape[1] in (358,359,360,362) and case.shape[-1] in (256,2048)
            and case.dtype=='bfloat16' and case.device.startswith('cuda')
            and case.strides[-1]==1 and all(x>0 for x in case.strides)
            and case.architecture=='sm120' and case.compiler=='triton3.3.1' and case.numerics==NORM)


def supports_vision(case):
    return (case.component=='vision' and case.shape==(768,16,64) and case.dtype=='bfloat16'
            and case.device.startswith('cuda') and case.architecture=='sm120'
            and case.compiler=='triton3.3.1' and case.numerics==ELEMENTWISE)


_registry.register(Implementation('fresh_prefix_rms','triton','rmsnorm',supports_rms,
    lambda *a,**kw:import_module(__package__+'.triton.exact').exact_rms(*a,**kw)))
_registry.register(Implementation('fresh_vision_rotary','triton','vision_rotary',supports_vision,
    lambda *a,**kw:import_module(__package__+'.triton.rotary').vision_rotary(*a,**kw)))


def run(name,component,x,*args,**kw):
    import torch
    import triton
    if torch.__version__!='2.7.1+cu128':
        raise ValueError('fresh variants require inspected Torch numerics')
    norm=name=='fresh_prefix_rms'
    case=OperatorCase('rmsnorm' if norm else 'vision_rotary',component,tuple(x.shape),
        str(x.dtype).removeprefix('torch.'),device=str(x.device),
        layout='last-dim-contiguous' if norm else 'strided',strides=tuple(x.stride()),
        architecture='sm'+''.join(map(str,torch.cuda.get_device_capability(x.device))),
        compiler='triton'+triton.__version__,numerics=NORM if norm else ELEMENTWISE)
    selected=_registry.select(case,backend='triton',name=name)
    if norm:
        _validate_arguments('exact_rms',x,args,kw)
    else:
        k,c,s=args
        if (k.shape!=x.shape or c.shape!=s.shape or c.shape!=(768,64)
                or k.device!=x.device or c.device!=x.device or s.device!=x.device
                or k.dtype!=x.dtype or c.dtype!=s.dtype or c.dtype not in (torch.float32,torch.bfloat16)):
            raise ValueError('Vision rotary secondary tensor mismatch')
    record_variant(name,component,x)
    return selected.run(x,*args,**kw)
