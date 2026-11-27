"""Model-facing allowlist; raw decoded images must not be stacked a second time."""
from pathlib import Path
import torch
MODEL_KEYS=frozenset(('observation.state','action','state_mask','action_mask','vqa_type',
    'egoverse_contract_id','wrist_frame_mode_id','hand_qc_degraded','fast_quality_policy_id','action_is_pad',
    'observation.input_ids','observation.attention_mask','observation.fast_token_mask',
    'observation.pixel_values','observation.image_grid_thw','VQA.labels'))
def model_tensors(sample):
    if not MODEL_KEYS<=sample.keys():raise ValueError('missing model fields')
    return {k:sample[k] for k in MODEL_KEYS}
source=(Path(__file__).resolve().parent/'m1_batch.py').read_text()
old='sample={k:v for k,v in sample.items() if isinstance(v,torch.Tensor)}'
assert source.count(old)==1
namespace=dict(__name__=__name__,model_tensors=model_tensors)
exec(compile(source.replace(old,'sample=model_tensors(sample)'),'<mounted-M1-model-only-collate-v2>','exec'),namespace)
read_batch=namespace['read_batch']
