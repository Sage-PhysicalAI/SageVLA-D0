"""Load a trained LIBERO policy for inference.

Import and CPU binding checks never open a checkpoint or construct a model.
Actual checkpoint loading is restricted to the assigned CUDA evaluation worker.
"""
from pathlib import Path
import os
import torch
from ego98_joint_cont.contract import require_complete_student_shapes

SUITES = ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10')
from release_paths import QWEN as QWEN_PATH, WAN as WAN_PATH
CHECKPOINT = os.environ.get("D0_LIBERO_CHECKPOINT")
QWEN, WAN = str(QWEN_PATH), str(WAN_PATH)


def require_binding(payload):
    expected_recipe = {
        'state_dim': 98, 'action_dim': 98, 'tokenize_state': False, 'horizon': 50,
        'action_semantics': 'libero98-world-goal-grip-site-axes-v2',
        'statistics': 'four independent suite dictionaries; exact all-frame and masked H50 targets',
    }
    recipe = payload['recipe']
    for key, value in expected_recipe.items():
        if type(recipe.get(key)) is not type(value) or recipe[key] != value:
            raise ValueError('native_recipe_mismatch:' + key)
    if tuple(recipe['tasks']) != SUITES or set(payload['statistics']) != set(SUITES):
        raise ValueError('native_four_suite_statistics_required')
    return {'schema': payload.get('schema'), 'step': payload.get('step'),
            'initialization_step': recipe.get('initialization_step'),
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
    if str(qwen) != QWEN or str(wan) != WAN:
        raise ValueError('native_final_frozen_model_path_binding')
    if checkpoint is None:
        raise ValueError("Set D0_LIBERO_CHECKPOINT to the local LIBERO checkpoint file")
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    metadata = require_binding(payload)
    metadata['checkpoint'] = str(checkpoint)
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
