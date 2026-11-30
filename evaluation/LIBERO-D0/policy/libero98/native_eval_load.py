"""Inference-only C350/post200k loader, separate from training initialization.

Import and CPU binding checks never open a checkpoint or construct a model.
Actual checkpoint loading is restricted to the assigned CUDA evaluation worker.
"""
from pathlib import Path
import json
import os
import torch
from ego98_joint_cont.contract import require_complete_student_shapes

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
from release_paths import QWEN as QWEN_PATH, WAN as WAN_PATH
CHECKPOINT = os.environ.get(
    "D0_LIBERO_CHECKPOINT",
    "/path/to/private-resource",
)
QWEN, WAN = str(QWEN_PATH), str(WAN_PATH)
SCHEMA = 'libero_c350_cont_loss111_bs4_complete_v6'
RECIPE_SCHEMA = 'libero_c350_cont_loss111_bs4_200k_v6'


def require_binding(payload, complete):
    expected_complete = {
        'passed': True, 'schema': SCHEMA, 'recipe_schema': RECIPE_SCHEMA,
        'step': 200000, 'initialization_step': 350000, 'tokenize_state': False,
        'training_steps': 200000, 'scheduler_decay': 200000,
        'bytes': 16161578463, 'student_entries': 953, 'adam_entries': 951,
        'rank_rng': 8, 'all_saved_values_equal': True,
        'action_video_fast_weights': [1., 1., 1.],
    }
    for key, value in expected_complete.items():
        if type(complete.get(key)) is not type(value) or complete[key] != value:
            raise ValueError('native_final200k_complete_mismatch:' + key)
    if payload.get('schema') != SCHEMA or type(payload.get('step')) is not int or payload['step'] != 200000:
        raise ValueError('native_final200k_payload_identity')
    expected_recipe = {
        'schema': RECIPE_SCHEMA, 'initialization_step': 350000,
        'initialization_checkpoint': '/path/to/private-resource',
        'initialization_source_schema': 'm1-fullpool-v210-complete-phaseinit-v4',
        'initialization_mode': 'weights_only_fresh_optimizer_and_200k_schedule',
        'initialization_model_key': 'model', 'resume_checkpoint': '/path/to/private-resource',
        'state_dim': 98, 'action_dim': 98, 'tokenize_state': False,
        'horizon': 50, 'gbs': 32, 'batch_size': 4, 'world_size': 8,
        'accumulation': 1, 'steps': 200000, 'gradient_checkpointing': False,
        'seed': 42, 'probe': False, 'action_video_fast_weights': [1., 1., 1.],
        'action_semantics': 'libero98-world-goal-grip-site-axes-v2',
        'statistics': 'four independent suite dictionaries; exact all-frame and masked H50 targets',
    }
    recipe = payload['recipe']
    for key, value in expected_recipe.items():
        if type(recipe.get(key)) is not type(value) or recipe[key] != value:
            raise ValueError('native_final200k_recipe_mismatch:' + key)
    if tuple(recipe['tasks']) != SUITES or set(payload['statistics']) != set(SUITES):
        raise ValueError('native_four_suite_statistics_required')
    scheduler = payload['scheduler']
    for key, value in {'next_step': 200000, 'decay': 200000, 'warmup': 3000,
                       'peak': 1e-4, 'floor': 1e-6}.items():
        if scheduler.get(key) != value:
            raise ValueError('native_final200k_schedule_mismatch:' + key)
    # These states remain in the complete training save; inference does not
    # restore or use optimizer/scheduler/rank or data-loader RNG.
    if len(payload['model']) != 953 or len(payload['rank_rng']) != 8:
        raise ValueError('native_final200k_complete_state_counts')
    return {'checkpoint': CHECKPOINT, 'schema': SCHEMA, 'step': 200000,
            'initialization_step': 350000, 'student_entries': 953,
            'continuous_state_projection_loaded': True, 'tokenize_state': False,
            'seed': 42, 'prediction_horizon': 50, 'execute_steps': 10,
            'optimizer_restored': False, 'scheduler_restored': False,
            'rank_or_loader_rng_restored': False}


def copy_complete_student(policy, source):
    target = policy.state_dict()
    require_complete_student_shapes({k: v.shape for k, v in source.items()},
                                    {k: v.shape for k, v in target.items()})
    # Validate every source tensor before modifying the inference instance.
    for key, value in target.items():
        if value.is_meta or source[key].dtype != value.dtype:
            raise ValueError('native_student_dtype_or_meta:' + key)
        if not bool(torch.isfinite(source[key]).all()):
            raise ValueError('native_nonfinite_saved_student:' + key)
    with torch.no_grad():
        for key, value in target.items():
            value.copy_(source[key])
            if not torch.equal(value.detach().cpu(), source[key].detach().cpu()):
                raise ValueError('native_student_copy_mismatch:' + key)
    return len(target)


def load_final_student(checkpoint, qwen, wan, device):
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise ValueError('native_final_load_only_on_assigned_cuda_worker')
    if str(Path(checkpoint)) != CHECKPOINT or str(qwen) != QWEN or str(wan) != WAN:
        raise ValueError('native_final_frozen_model_path_binding')
    checkpoint = Path(checkpoint)
    complete = json.loads((checkpoint.parent / 'COMPLETE.json').read_text())
    if checkpoint.stat().st_size != complete['bytes']:
        raise ValueError('native_final_checkpoint_bytes')
    payload = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    metadata = require_binding(payload, complete)
    from ego98_joint_cont.policy import construct
    torch.manual_seed(42)
    policy = construct(qwen, wan, str(device))
    if policy.config.num_inference_steps != 10:
        raise ValueError('native_inference_denoising_steps')
    metadata['student_entries'] = copy_complete_student(policy, payload['model'])
    policy.eval()
    policy.requires_grad_(False)
    statistics = payload['statistics']
    del payload
    metadata['all_student_values_equal_after_copy'] = True
    metadata['frozen_qwen'] = qwen
    metadata['frozen_wan'] = wan
    metadata['no_training_initialization_called'] = True
    return policy, statistics, metadata
