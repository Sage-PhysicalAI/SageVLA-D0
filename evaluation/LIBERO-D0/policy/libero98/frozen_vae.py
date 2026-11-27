"""FP32 frozen VAE batch slicing; main student and WanDiT stay true batch8."""
import json,time
from pathlib import Path
import torch
from contextlib import contextmanager

@contextmanager
def ieee_vae():
 old_cudnn=torch.backends.cudnn.allow_tf32
 old_matmul=torch.backends.cuda.matmul.allow_tf32
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_tf32=False
 try:yield
 finally:
  torch.backends.cudnn.allow_tf32=old_cudnn
  torch.backends.cuda.matmul.allow_tf32=old_matmul

@torch.no_grad()
def encode_frozen_video(teacher,video):
 if video.ndim!=5 or video.dtype!=torch.float32 or video.requires_grad:raise ValueError('frozen_fp32_video_required')
 if any(p.requires_grad for p in teacher.vae.model.parameters()):raise ValueError('vae_must_be_frozen')
 with ieee_vae(),torch.amp.autocast('cuda',enabled=False):return torch.cat([teacher.encode_video(video[i:i+1]) for i in range(len(video))],dim=0)

def qualify_frozen_vae(teacher,output,rank):
 assert teacher.vae.dtype==torch.float32
 for m in teacher.vae.model.modules():
  if isinstance(m,torch.nn.modules.batchnorm._BatchNorm):raise ValueError('batch_coupled_vae_not_admitted')
  if isinstance(m,torch.nn.Dropout) and m.p:raise ValueError('stochastic_vae_not_admitted')
 dev=next(teacher.vae.model.parameters()).device;pattern=torch.arange(8*3*5*224*224,device=dev,dtype=torch.float32).reshape(8,3,5,224,224);pattern=pattern.remainder(997).div_(996).mul_(1.8).sub_(.9);rng=torch.cuda.get_rng_state().clone();backend_before=(torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32);checks=[]
 for frames in [5,1]:
  v=pattern[:,:,:frames]
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  with ieee_vae(),torch.no_grad(),torch.amp.autocast('cuda',enabled=False):reference=teacher.encode_video(v)
  reference_peak=torch.cuda.max_memory_allocated();reference=reference.detach().cpu();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();actual=encode_frozen_video(teacher,v);slice_peak=torch.cuda.max_memory_allocated();actual=actual.cpu();torch.testing.assert_close(actual,reference,atol=2e-4,rtol=2e-4);assert torch.equal(rng,torch.cuda.get_rng_state());assert backend_before==(torch.backends.cudnn.allow_tf32,torch.backends.cuda.matmul.allow_tf32)
  checks.append({'frames':frames,'shape':list(actual.shape),'max_abs_error':float((actual-reference).abs().max()),'reference_peak':reference_peak,'slice_peak':slice_peak,'atol':2e-4,'rtol':2e-4});del actual,reference
 report={'passed':True,'encoding':'ieee_fp32_frozen_batch_slice1_v1','tf32_disabled_only_for_vae':True,'other_backend_flags_restored':True,'true_batch':8,'vae_slice':1,'fp32_preserved':True,'rng_unchanged':True,'checks':checks,'timestamp':time.time()};p=Path(output)/f'VAE_SLICE_EQUIVALENCE_RANK{rank}.json';p.write_text(json.dumps(report,indent=2));del pattern;torch.cuda.empty_cache()
