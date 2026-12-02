"""Actual mounted M1 bytes, original decoder and processor, tensor-only collate."""
import os
import io,json
from pathlib import Path
import torch
def read_batch(root,row_ids):
    from mounted_records import MountedRecords
    from lerobot.datasets.vqa_dataset import VQADataset,llava_to_openai
    from torchvision.transforms import ToTensor
    from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15VQAProcessorTransformFn
    from lerobot.datasets.factory import _multimodal_collate
    config=json.loads((Path(root)/'PREPARED.json').read_text())
    reader=MountedRecords(root,os.environ["D0_M1_RECORD_ROOT"],config['root_map'])
    decoder=object.__new__(VQADataset);decoder._to_tensor=ToTensor()
    processor=InternVLAA15VQAProcessorTransformFn(pretrained_model_name_or_path=os.environ["INTERNVLA_QWEN_PATH"])
    rows=[];audit=[]
    try:
        for row in row_ids:
            sample=reader.sample98(config['manifest'],row,decode_image=lambda b:decoder._load_image(io.BytesIO(b)),convert_conversation=llava_to_openai)
            sample=processor(sample)
            sample.update(egoverse_contract_id=torch.tensor(1),wrist_frame_mode_id=torch.tensor(0),hand_qc_degraded=torch.tensor(False),fast_quality_policy_id=torch.tensor(1),action_is_pad=torch.zeros(50,dtype=torch.bool))
            sample={k:v for k,v in sample.items() if isinstance(v,torch.Tensor)}
            assert not sample['action_mask'].any() and not sample['state_mask'].any() and not sample['observation.fast_token_mask'].any()
            assert (sample['VQA.labels']!=-100).any()
            audit.append(dict(row_id=row,input_tokens=int(sample['observation.attention_mask'].sum()),supervised_tokens=int((sample['VQA.labels']!=-100).sum())))
            rows.append(sample)
    finally:reader.close()
    return _multimodal_collate(rows),audit
