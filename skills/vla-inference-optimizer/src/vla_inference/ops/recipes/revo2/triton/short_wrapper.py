"""Guarded two-chunk AE GDN candidate; keeps native final-state semantics."""

import math

from vla_inference.ops.contracts import OperatorCase
from vla_inference.ops.dispatch import Implementation,Registry
from ..dispatch import L2,record_variant

_registry=Registry()


def _supports(case):
    return (case.component=='ae' and case.shape in ((1,100,16,128),(1,110,16,128))
            and case.dtype=='bfloat16' and case.device.startswith('cuda')
            and case.strides[-1]==1 and case.architecture=='sm120'
            and case.compiler=='triton3.3.1' and case.numerics==L2)


def _compute(q,k,v,g,beta,*,output_final_state,use_qk_l2norm_in_kernel):
    import torch
    from fla.modules.l2norm import l2norm_fwd
    from fla.ops.utils import chunk_local_cumsum
    from fla.ops.utils.constant import RCP_LN2
    from fla.ops.gated_delta_rule.chunk_fwd import chunk_gated_delta_rule_fwd_intra
    from fla.ops.common.chunk_o import chunk_fwd_o
    from .short_gdn import _short_h
    q,k,v,g,beta=[x.contiguous() for x in (q,k,v,g,beta)]
    if use_qk_l2norm_in_kernel:
        q,k=l2norm_fwd(q)[0],l2norm_fwd(k)[0]
    gates=chunk_local_cumsum(g,chunk_size=64,scale=RCP_LN2)
    w,u,_=chunk_gated_delta_rule_fwd_intra(k=k,v=v,g=gates,beta=beta,chunk_size=64)
    t=q.shape[1]
    h=torch.empty((1,2,16,128,128),device=q.device,dtype=k.dtype)
    new_v=torch.empty_like(u)
    final=torch.zeros((1,16,128,128),device=q.device,dtype=torch.float32) if output_final_state else None
    _short_h[(4,16)](k=k,v=u,w=w,v_new=new_v,g=gates,gk=None,h=h,h0=None,ht=final,
        cu_seqlens=None,chunk_offsets=None,T=t,H=16,HV=16,K=128,V=128,BT=64,BV=32,
        USE_G=True,USE_GK=False,USE_INITIAL_STATE=False,STORE_FINAL_STATE=output_final_state,
        SAVE_NEW_VALUE=True,STATE_V_FIRST=False,IS_VARLEN=False,num_warps=2,num_stages=2)
    out=chunk_fwd_o(q=q,k=k,v=new_v,h=h,g=gates,scale=1/math.sqrt(128),chunk_size=64)
    return out,final


_registry.register(Implementation('fresh_ae_short_h_native_state','triton','gated_delta_net',_supports,_compute))


def short_gdn(q,k,v,g,beta,*,initial_state=None,output_final_state=False,
              use_qk_l2norm_in_kernel=False,**kwargs):
    import torch
    import triton
    if kwargs or initial_state is not None or torch.__version__!='2.7.1+cu128':
        raise ValueError('short GDN excludes initial state and undeclared flags')
    case=OperatorCase('gated_delta_net','ae',tuple(q.shape),str(q.dtype).removeprefix('torch.'),
        layout='native-contiguous-after-input-guard',device=str(q.device),strides=tuple(q.stride()),
        architecture='sm'+''.join(map(str,torch.cuda.get_device_capability(q.device))),
        compiler='triton'+triton.__version__,numerics=L2)
    selected=_registry.select(case,backend='triton',name='fresh_ae_short_h_native_state')
    for value,shape,dtype in ((k,q.shape,q.dtype),(v,q.shape,q.dtype),
                              (g,q.shape[:-1],torch.float32),(beta,q.shape[:-1],q.dtype)):
        if value.shape!=shape or value.dtype!=dtype or value.device!=q.device:
            raise ValueError('short GDN secondary tensor contract mismatch')
    record_variant('fresh_ae_short_h_native_state','ae',q)
    return selected.run(q,k,v,g,beta,output_final_state=output_final_state,
                        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)
