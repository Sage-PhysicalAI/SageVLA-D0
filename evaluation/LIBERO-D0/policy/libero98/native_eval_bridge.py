"""Live LIBERO observations to the already-qualified continuous98 policy seam.

Preparation module only: importing this file never loads a model, initializes
an environment, submits a job, or accepts a software license.
"""
import numpy as np
import torch
from ego98_posttrain.data98 import TaskNormalization
from ego98_posttrain.image_pipeline import collate98
from .action_adapter import ACTIVE, state98, decode
from .evaluation_sample import evaluation_sample

CAMERAS = ('agentview_image', 'robot0_eye_in_hand_image')

class InvalidPolicyPrediction(ValueError):
    """A model output failure; a formal runner must count it as a policy failure."""


def native_state(observation):
    # Use the exact official quaternion conversion qualified against OSC_POSE.
    from robosuite.utils.transform_utils import quat2axisangle
    value = np.concatenate((np.asarray(observation['robot0_eef_pos']),
                            quat2axisangle(observation['robot0_eef_quat']),
                            np.asarray(observation['robot0_gripper_qpos'])))
    if value.shape != (8,) or not np.isfinite(value).all():
        raise ValueError('live_native_state8_shape_or_finite')
    return value.astype(np.float64, copy=True)


def live_sample(observation, suite, instruction):
    if suite not in ('libero_spatial', 'libero_object', 'libero_goal', 'libero_10'):
        raise ValueError('native_suite_identity')
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('native_task_instruction')
    raw = native_state(observation)
    mask = np.zeros(98, dtype=bool)
    mask[ACTIVE] = True
    images = []
    for camera in CAMERAS:
        rgb = np.asarray(observation[camera])
        if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8:
            raise ValueError('native_camera_shape_or_dtype:' + camera)
        # This transform was closed by the original native camera qualification.
        images.append(torch.from_numpy(rgb[::-1, ::-1].copy()).permute(2, 0, 1))
    return {'observation.state': torch.from_numpy(state98(raw).astype(np.float32)),
            'state_mask': torch.from_numpy(mask), 'images': images,
            'robot_type': suite, 'task': instruction,
            'raw_state': torch.from_numpy(raw.astype(np.float32))}


class NativeChunkPolicy:
    """H50 prediction, execute first10 with a fixed anchor and live reprojection."""
    horizon = 50
    execute_steps = 10

    def __init__(self, policy, qwen, statistics, suite, instruction, device):
        if policy.training:
            raise ValueError('evaluation_requires_policy_eval_mode')
        if suite not in statistics:
            raise ValueError('missing_own_suite_training_statistics')
        self.policy = policy
        self.qwen = qwen
        self.statistics = statistics
        self.suite = suite
        self.instruction = instruction
        self.device = torch.device(device)
        self.normalization = TaskNormalization(statistics[suite])
        self.reset()

    def reset(self):
        self.policy.reset()
        self.chunk = None
        self.anchor = None
        self.position = 0
        self.prediction_calls = 0
        self.executed_steps = 0

    def _predict(self, observation):
        sample = live_sample(observation, self.suite, self.instruction)
        encoded = evaluation_sample(sample, self.qwen, self.statistics)
        batch = {key: value.to(self.device) for key, value in collate98([encoded]).items()}
        with torch.inference_mode():
            prediction = self.policy.predict_action_chunk(batch)
        if prediction.shape != (1, 50, 98) or not bool(torch.isfinite(prediction).all()):
            raise InvalidPolicyPrediction('nonfinite_or_wrong_shape_action_chunk')
        if bool(prediction[~batch['action_mask']].any()):
            raise InvalidPolicyPrediction('nonzero_inactive_action_slots')
        canonical = self.normalization.transform('action', prediction[0].detach().cpu(),
                         batch['action_mask'][0].detach().cpu(), inverse=True).numpy()
        if canonical.shape != (50, 98) or not np.isfinite(canonical).all():
            raise InvalidPolicyPrediction('invalid_unnormalized_action_chunk')
        self.chunk = canonical
        self.anchor = native_state(observation)
        self.position = 0
        self.prediction_calls += 1

    def action(self, observation):
        if self.chunk is None or self.position == self.execute_steps:
            self._predict(observation)
        # Re-read the live pose each native step. The prediction anchor stays
        # fixed throughout the10 executed steps, as required by action_adapter.
        current = native_state(observation)
        try:
            value = decode(self.chunk[self.position], self.anchor, current)
        except ValueError as error:
            raise InvalidPolicyPrediction('invalid_predicted_pose:' + str(error)) from error
        if value.shape != (7,) or not np.isfinite(value).all() or np.max(np.abs(value)) > 1:
            raise InvalidPolicyPrediction('invalid_native_action7')
        self.position += 1
        self.executed_steps += 1
        return value
