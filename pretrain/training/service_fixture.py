"""Explicit source0 tensors for lifecycle tests; never selected by training."""
from lerobot.datasets.pretraining_layout import identifier
import torch

def sample(m1=False):
    n=20
    result={
        'observation.state':torch.zeros(98),'action':torch.zeros(50,98),
        'state_mask':torch.zeros(98,dtype=torch.bool) if m1 else torch.ones(98,dtype=torch.bool),
        'action_mask':torch.zeros(50,98,dtype=torch.bool) if m1 else torch.ones(50,98,dtype=torch.bool),
        'vqa_type':torch.tensor(int(m1)),'egoverse_contract_id':torch.tensor(1),
        'wrist_frame_mode_id':torch.tensor(0),'hand_qc_degraded':torch.tensor(False),
        'fast_quality_policy_id':torch.tensor(1),'action_is_pad':torch.zeros(50,dtype=torch.bool),
        'observation.input_ids':torch.arange(n),'observation.attention_mask':torch.ones(n,dtype=torch.bool),
        'observation.fast_token_mask':torch.zeros(n,dtype=torch.bool),
        'observation.pixel_values':torch.zeros(1,3),'observation.image_grid_thw':torch.tensor([[1,1,1]]),
        'VQA.labels':torch.full((n,),-100,dtype=torch.long),
        'trajectory_sequence_audit':dict(protected_prefix_complete=True,synthetic_eos=False,kept_tokens=n,
            truncated=False,full_tokens=n,full_fast_tokens=0,kept_fast_tokens=0),
        'state_text_audit':dict(full_state_visible=True,state_dimensions=98),
        'm1_sequence_audit':dict(policy=identifier("vision-language-224px-650-tokens"),supervised_tokens=0,
            truncated=False,zero_label_due_to_truncation=True,full_tokens=n)}
    if not m1:result['observation.video_frames']=torch.zeros(5,3,224,224)
    return result

class FixtureAdapter:
    def __init__(self,name):self.name=name
    def read(self,ordinal,profile=None,draw_ordinal=0):
        out=sample();out['observation.state'][0]=ordinal;out['action'][0,0]=draw_ordinal
        return out,dict(source=self.name,ordinal=ordinal,split='train',detail={'fixture':True})
    def close(self):pass
