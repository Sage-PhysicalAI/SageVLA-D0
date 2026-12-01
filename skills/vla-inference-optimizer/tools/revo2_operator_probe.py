"""Isolated native/recipe measurements from freshly observed real operands."""

import inspect
import time

import torch

from revo2_readapt import describe, numerics, save, stats
from vla_inference.adapters.internvla_a15.readaptation import map_tensors
from vla_inference.ops.recipes.revo2.dispatch import run,selection_audit
from vla_inference.ops.recipes.revo2.fresh_dispatch import run as fresh_run
from vla_inference.runtime.stateful_graph import capture_callable


def compare_tree(a,b):
    aa,bb = [],[]
    map_tensors(a,lambda x:aa.append(x) or x)
    map_tensors(b,lambda x:bb.append(x) or x)
    checks = [numerics(x.float().cpu().numpy(),y.float().cpu().numpy()) for x,y in zip(aa,bb)]
    return dict(passed=len(aa)==len(bb) and bool(checks) and all(x['passed'] for x in checks),checks=checks)


def measure_graph(graph,samples,warmups):
    for _ in range(warmups):
        graph.replay()
    torch.cuda.synchronize()
    values = []
    for _ in range(samples):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b))
    return stats(values)


def probes(adapter,batch,out,samples=50,warmups=10):
    model = adapter.policy.model
    q = model.qwen3_5_with_expert
    observed,handles,patches = {},[],[]
    def capture(key):
        def hook(module,args):
            observed.setdefault(key,(module,args[0]))
        return hook
    for component,root in (('ae',q.action_expert),('vlm',q.qwen3_5.language_model)):
        for module in root.modules():
            if type(module).__name__=='Qwen3_5RMSNorm':
                def norm_hook(mod,args,_component=component):
                    key = _component+'_rms_'+str(tuple(args[0].shape))
                    observed.setdefault(key,(mod,args[0]))
                handles.append(module.register_forward_pre_hook(norm_hook))
    attention = next(layer.self_attn for layer in q.action_expert.layers if hasattr(layer,'self_attn'))
    handles += [attention.q_norm.register_forward_pre_hook(capture('ae_qnorm')),
                attention.k_norm.register_forward_pre_hook(capture('ae_knorm'))]
    mlp = q.action_expert.layers[0].mlp
    gdn = q.action_expert.layers[0].linear_attn
    handles += [mlp.register_forward_pre_hook(capture('dual_mlp')),
                gdn.in_proj_a.register_forward_pre_hook(capture('dual_ab'))]
    dependency = inspect.getmodule(type(attention))
    text_rope,vision_rope = dependency.apply_rotary_pos_emb,dependency.apply_rotary_pos_emb_vision
    def text(*args,**kw):
        if args[0].shape[2] in (100,110):
            observed.setdefault('text_rope',args)
        return text_rope(*args,**kw)
    def vision(*args,**kw):
        observed.setdefault('vision_rope',args)
        return vision_rope(*args,**kw)
    patches += [(dependency,'apply_rotary_pos_emb',text_rope),(dependency,'apply_rotary_pos_emb_vision',vision_rope),
                (gdn,'causal_conv1d_fn',gdn.causal_conv1d_fn)]
    conv = gdn.causal_conv1d_fn
    def convolution(*args,**kw):
        value = conv(*args,**kw)
        observed.setdefault('mixed',value.transpose(1,2))
        return value
    dependency.apply_rotary_pos_emb = text
    dependency.apply_rotary_pos_emb_vision = vision
    gdn.causal_conv1d_fn = convolution
    try:
        with torch.inference_mode():
            adapter.policy.predict_action_chunk(batch)
        torch.cuda.synchronize()
    finally:
        for handle in handles:
            handle.remove()
        for obj,name,fn in reversed(patches):
            setattr(obj,name,fn)
    cases = {}
    for name,(module,x) in ((k,v) for k,v in observed.items() if '_rms_' in k):
        component = name.split('_')[0]
        def candidate(_x=x,_m=module,_component=component):
            fn = fresh_run if _component=='vlm' else run
            return fn('fresh_prefix_rms' if _component=='vlm' else 'exact_rms',_component,_x,_m.weight,_m.eps)
        cases[name] = (lambda _m=module,_x=x:_m(_x),candidate,describe(x),'native Qwen RMS versus explicit native-order Triton; same actual operands/weights')
    qm,qx = observed['ae_qnorm']
    km,kx = observed['ae_knorm']
    cos,sin = observed['text_rope'][2:4]
    cases['qknorm_rope_ae'] = (
        lambda:text_rope(qm(qx).transpose(1,2),km(kx).transpose(1,2),cos,sin),
        lambda:(run('exact_rms','ae',qx,qm.weight,qm.eps,rope=(cos,sin)),
                run('exact_rms','ae',kx,km.weight,km.eps,rope=(cos,sin))),
        describe((qx,kx,cos,sin)),'Q/K norm plus native partial rotary; projections excluded from both')
    vr = observed['vision_rope']
    cases['vision_rope'] = (lambda:vision_rope(*vr),lambda:fresh_run('fresh_vision_rotary','vision',*vr),
        describe(vr),'Vision FP32-product rotary; separate from AE BF16-product recipe')
    _,x = observed['dual_mlp']
    cases['dual_mlp'] = (lambda:mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x),
        lambda:run('dual_mlp','ae',x,mlp.gate_proj.weight,mlp.up_proj.weight),describe(x),
        'Separate native gate/up GEMMs plus rounded SiLU/mul versus dual recipe; unchanged down projection excluded')
    _,gx = observed['dual_ab']
    with torch.inference_mode():
        start = time.perf_counter()
        neg = -gdn.A_log.float().exp()
        torch.cuda.synchronize()
        packing_ms = (time.perf_counter()-start)*1000
    cases['dual_ab'] = (lambda:(-gdn.A_log.float().exp()*torch.nn.functional.softplus(gdn.in_proj_a(gx).float()+gdn.dt_bias),gdn.in_proj_b(gx).sigmoid()),
        lambda:run('dual_ab','ae',gx,gdn.in_proj_a.weight,gdn.in_proj_b.weight,gdn.dt_bias,neg),
        describe(gx),'Native a/b projections and gates versus fused native-rounded recipe; owned negative-A constant preparation separately charged')
    from fla.modules.l2norm import l2norm_fwd
    mixed = observed['mixed']
    t = mixed.shape[1]
    def native_split():
        qn,kn,vn = [part.reshape(1,t,16,128).contiguous() for part in mixed.split(2048,-1)]
        return l2norm_fwd(qn)[0],l2norm_fwd(kn)[0],vn
    cases['split_l2'] = (native_split,lambda:run('split_l2','ae',mixed),describe(mixed),
        'Native split+contiguous+frozen-plan L2(Q/K) versus fused split/L2; excludes unchanged chunk scan/H/O')
    result = {}
    for name,(native,candidate,shape,boundary) in cases.items():
        row = dict(shape=shape,boundary=boundary,method='CUDA events around isolated static-operand Graph replay; milliseconds',
                   samples=samples,warmups=warmups)
        try:
            with torch.inference_mode():
                row['numerics'] = compare_tree(native(),candidate())
                if not row['numerics']['passed']:
                    row['status'] = 'rejected_numerics'
                else:
                    audit = {}
                    ng,no,nc = capture_callable(native,device='cuda:0')
                    with selection_audit(audit):
                        cg,co,cc = capture_callable(candidate,device='cuda:0')
                    row.update(native_initialization=nc,candidate_initialization=cc,dispatch_audit=audit)
                    repeats = []
                    for repeat in range(2):
                        timing = {}
                        for key,graph in ([('native',ng),('candidate',cg)] if repeat==0 else [('candidate',cg),('native',ng)]):
                            timing[key] = measure_graph(graph,samples,warmups)
                        timing['gain_fraction'] = 1-timing['candidate']['p50']/timing['native']['p50']
                        repeats.append(timing)
                    row.update(repeats=repeats,status='measured',preparation_ms=packing_ms if name=='dual_ab' else 0)
        except Exception as exc:
            row.update(status='contract_or_runtime_failure',error=repr(exc))
        result[name] = row
        save(out/'isolated_operators.json',result)
        print('OPERATOR_PROBE',name,row['status'],flush=True)
    return result
