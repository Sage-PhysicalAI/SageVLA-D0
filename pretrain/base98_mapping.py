"""Explicit base32 -> full pretrain98 weight mapping, for a NEW model only.

The caller constructs the target using a recorded initialization seed, and
separately supplies the complete frozen teacher state. No optimizer is reused.
Unknown names or dimensions are errors, not strict=False omissions.
"""
import torch

HEAD='model.qwen3_5_with_expert.qwen3_5.lm_head.weight'
EMBED='model.qwen3_5_with_expert.qwen3_5.model.language_model.embed_tokens.weight'
EXPAND={'model.action_in_proj.weight':1,'model.action_out_proj.weight':0,'model.action_out_proj.bias':0}
NEW={'model.state_proj.weight','model.state_proj.bias'}
TEACHER='model.wan_video_model.'

def build_plan(source,target,teacher,*,initialization_seed):
    if type(initialization_seed) is not int or initialization_seed<0:raise ValueError('recorded seed required')
    if any(k.startswith(TEACHER) for k in source):raise ValueError('unexpected base teacher payload')
    if set(teacher)!={k for k in target if k.startswith(TEACHER)} or not teacher:
        raise ValueError('complete independent teacher required')
    if set(source)-set(target):raise ValueError('unknown base keys')
    if not NEW.issubset(target) or NEW.intersection(source):raise ValueError('new continuous state path required')
    if set(EXPAND)-set(source):raise ValueError('missing base action projection')
    if tuple(target['model.state_proj.weight'].shape)!=(1024,98) or tuple(target['model.state_proj.bias'].shape)!=(1024,):
        raise ValueError('state projection contract')
    plan=[]
    for key,value in target.items():
        if key in NEW:
            plan.append((key,'new_seeded',None));continue
        if key.startswith(TEACHER):
            src=teacher[key];mode='teacher';src_key=key
        elif key==EMBED and key not in source:
            if HEAD not in source or HEAD not in target:raise ValueError('missing tied head')
            if value is not target[HEAD] and (value.device.type=='meta' or value.data_ptr()!=target[HEAD].data_ptr()):
                raise ValueError('target embedding/head must actually be tied')
            src=source[HEAD];mode='tied_alias';src_key=HEAD
        elif key in source:
            src=source[key];mode='copy';src_key=key
        else:raise ValueError('unmapped target key: '+key)
        if key in EXPAND:
            axis=EXPAND[key];shape=list(value.shape);shape[axis]=32
            if tuple(src.shape)!=tuple(shape) or value.shape[axis]!=98:raise ValueError('projection shape')
            mode='native_joint_0_16_only'
        elif src.shape!=value.shape:raise ValueError('shape mismatch: '+key)
        if src.dtype!=value.dtype:raise ValueError('dtype mismatch: '+key)
        plan.append((key,mode,src_key))
    return plan

@torch.no_grad()
def apply_mapping(source,target,teacher,*,initialization_seed):
    plan=build_plan(source,target,teacher,initialization_seed=initialization_seed)
    # Validate every tensor before any mutation, including new seeded regions.
    for values in (source,target,teacher):
        for key,value in values.items():
            if value.device.type=='meta' or not torch.isfinite(value).all():raise ValueError('unmaterialized/nonfinite: '+key)
    for key,mode,src_key in plan:
        if mode=='new_seeded':continue
        src=(teacher if mode=='teacher' else source)[src_key]
        dst=target[key]
        if mode=='native_joint_0_16_only':
            sl=[slice(None)]*dst.ndim;sl[EXPAND[key]]=slice(0,16)
            dst[tuple(sl)].copy_(src[tuple(sl)])
        else:dst.copy_(src)
    return {'seed':initialization_seed,'mapped_tensors':len(plan),'modes':{mode:sum(p[1]==mode for p in plan) for _,mode,_ in plan},'dead_base_slots_16_32_copied':False,'optimizer_loaded':False}
