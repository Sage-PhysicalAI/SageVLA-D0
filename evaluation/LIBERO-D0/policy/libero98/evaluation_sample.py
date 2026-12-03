"""Prepare a two-camera LIBERO observation for the frozen policy."""
import torch
from ego98_posttrain.data98 import TaskNormalization
from ego98_joint_cont.pipeline import JointPipeline
from .action_adapter import ACTIVE, condition_text

def evaluation_sample(sample,qwen,stats):
 from ego98_posttrain.vendor.annotationlib_worker_cache import initialize_worker
 initialize_worker()
 from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
 from ego98_joint_cont.contract import wrap_chat
 from ego98_joint.eval_prompt import action_only_eval
 chat=InternVLAA15ChatProcessorTransformFn(pretrained_model_name_or_path=qwen,tokenize_state=False,max_length=1536,max_state_dim=98,use_fast_action_tokens=False,action_mode='end_effector',num_views=3,mode='eval')
 chat=action_only_eval(wrap_chat(chat));norm=TaskNormalization(stats[sample['robot_type']]);mask=torch.zeros(50,98,dtype=torch.bool);mask[:,ACTIVE]=True
 data={'observation.state':norm.transform('observation.state',sample['observation.state'],sample['state_mask']),'state_mask':sample['state_mask'],'action':torch.zeros(50,98),'action_mask':mask,'task':sample['task'],'language_memory':condition_text(sample['robot_type'],2)}
 for i,img in enumerate(sample['images']):data[f'observation.images.image{i}']=JointPipeline.resize(img);data[f'observation.images.image{i}_mask']=torch.tensor(True)
 data['observation.images.image2_mask']=torch.tensor(False)
 out=chat(data);text=chat.processor.tokenizer.decode(out['observation.input_ids'][out['observation.attention_mask'].bool()],skip_special_tokens=False)
 assert 'State:' not in text and '<Action>' in text and '<Subtask, Action>' not in text and data['language_memory'] in text
 return out
