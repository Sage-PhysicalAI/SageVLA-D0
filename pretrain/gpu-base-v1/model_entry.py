"""Complete official base + strict video teacher, fresh diagnostic process only."""
import importlib.util
import os
from pathlib import Path
import sys

M1 = Path(__file__).resolve().parents[1]
REPO = M1.parent
sys.path.insert(0, str(REPO / "d0_runtime"))
from release_paths import QWEN, WAN as WAN_PATH
BASE = Path(os.getenv("D0_A15_BASE", "/path/to/private-resource"))
VLM, WAN = str(QWEN), str(WAN_PATH)
SEED=2026101317

def setup():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',INTERNVLA_QWEN_PATH=VLM)
    sys.path[:0]=[str(REPO/'src'),str(M1/'fast-quality98-v1'),str(REPO/'d0_runtime'),str(M1)]

def configuration():
    setup()
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.internvla_a1_5.configuration_egoverse_pretrain_98 import EgoPretrain98Config
    return EgoPretrain98Config(device='cuda',push_to_hub=False,pretrained_path=None,
        vlm_model_name_or_path=VLM,wan_checkpoint_path=WAN,wan_config_path=WAN,vae_path=WAN+'/Wan2.2_VAE.pth',
        action_expert_hidden_size=1024,action_expert_intermediate_size=3072,
        knowledge_insulation=False,freeze_vision_encoder=False,train_expert_only=False,
        inference_backend='standard',dtype='bfloat16',video_precision='bfloat16',empty_cameras=0,
        gradient_checkpointing=False,
        input_features={'observation.state':PolicyFeature(type=FeatureType.STATE,shape=(98,))},
        output_features={'action':PolicyFeature(type=FeatureType.ACTION,shape=(98,))})

def build(stage):
    setup()
    import torch
    from safetensors.torch import load_file
    import video_model_v2 as video
    from base98_mapping import apply_mapping,TEACHER
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0); torch.cuda.set_per_process_memory_fraction(0.90)
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    cfg=configuration()
    name='lerobot.policies.internvla_a1_5.m1_full_base_candidate'
    spec=importlib.util.spec_from_file_location(name,M1/'fast-quality98-v1/modeling_egoverse_pretrain_98.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    stage('construct_full_student_and_strict_teacher')
    with video.strict_video_constructor_scope(): policy=mod.EgoPretrain98Policy(cfg)
    video.require_precision(policy.model.wan_video_model)
    teacher=policy.model.wan_video_model
    assert teacher.pretrained_load_contract['random_fallback'] is False
    vlm=policy.model.qwen3_5_with_expert.qwen3_5
    keys=tuple(vlm.state_dict())
    for attr in ('visual','language_model'):
        assert not hasattr(vlm,attr)
        object.__setattr__(vlm,attr,getattr(vlm.model,attr))
    assert tuple(vlm.state_dict())==keys
    from lerobot.policies.internvla_a1_5.wan.modules.model import rope_params
    wan=teacher.wan_model
    assert wan.freqs.is_meta
    dim=wan.dim//wan.num_heads
    with torch.device('cpu'):
        freqs=torch.cat([rope_params(1024,dim-4*(dim//6)),rope_params(1024,2*(dim//6)),rope_params(1024,2*(dim//6))],dim=1)
    assert freqs.shape==wan.freqs.shape and freqs.dtype==wan.freqs.dtype and torch.isfinite(freqs).all()
    wan.freqs=freqs.to(wan.patch_embedding.weight.device)
    assert not any(t.is_meta for t in list(policy.parameters())+list(policy.buffers()))
    stage('load_complete_official_base')
    source=load_file(str(BASE/'model.safetensors'),device='cpu')
    assert len(source)==950, 'complete official base tensor count'
    # Bypass policy's checkpoint teacher exclusion only for this complete audit.
    target=torch.nn.Module.state_dict(policy)
    independent_teacher={k:v for k,v in target.items() if k.startswith(TEACHER)}
    stage('validate_complete_base_mapping',source_tensors=len(source),target_tensors=len(target),teacher_tensors=len(independent_teacher))
    report=apply_mapping(source,target,independent_teacher,initialization_seed=SEED)
    del source,target,independent_teacher
    policy.config.gradient_checkpointing=True
    policy.model.gradient_checkpointing_enable()
    assert all(not p.requires_grad for p in teacher.parameters()), 'teacher must remain frozen'
    torch.cuda.synchronize()
    report.update(teacher_contract=teacher.pretrained_load_contract,base_tensors=950,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  gpu_name=torch.cuda.get_device_name(),cuda_complete_load=True,
                  training_updates=0,old_project_checkpoint_loaded=False)
    stage('complete_base_teacher_loaded',**report)
    return policy,report
