"""Run one native LIBERO inference with the held-out smoke initial state."""
import argparse
import copy
import json
import numpy as np
import torch
from .native_eval_load import CHECKPOINT, QWEN, WAN, SUITES, load_final_student
from .settled_observation_bridge import NativeChunkPolicy

def smoke(task, policy, statistics, device):
    from libero.libero.envs import OffScreenRenderEnv
    states = torch.load(task['init_states'], map_location='cpu', weights_only=False)
    if len(states) <= 20:
        raise ValueError('native_nonformal_smoke_state20_missing')
    env = OffScreenRenderEnv(bddl_file_name=task['bddl'], camera_heights=256, camera_widths=256)
    try:
        env.reset()
        env.seed(42)
        first = copy.deepcopy(env.set_init_state(states[20]))
        bridge = NativeChunkPolicy(policy, QWEN, statistics, task['suite'], task['instruction'], device)
        for _ in range(5):
            live, _, _, _ = env.step(np.zeros(7))
        action = bridge.action(live, conditioning_observation=first)
        after, _, _, _ = env.step(action)
        for key in ('agentview_image', 'robot0_eye_in_hand_image'):
            rgb = np.asarray(after[key])
            if rgb.shape != (256, 256, 3) or rgb.dtype != np.uint8 or rgb.max() <= rgb.min():
                raise ValueError('native_real_camera_invalid:' + key)
        torch.cuda.synchronize(device)
    finally:
        env.close()
    return {'passed': True, 'task_id': task['id'], 'suite': task['suite'],
            'native_init_state_index': 20, 'formal_trials_executed': 0,
            'real_final_model_inference': True, 'dual_rgb': True,
            'action_shape': list(action.shape), 'environment_close_returned': True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITES, required=True)
    parser.add_argument("--bddl", required=True)
    parser.add_argument("--init-states", required=True)
    parser.add_argument("--instruction", required=True)
    args = parser.parse_args()
    policy, stats, _ = load_final_student(CHECKPOINT, QWEN, WAN, "cuda:0")
    task = dict(suite=args.suite, id=args.bddl, bddl=args.bddl,
                init_states=args.init_states, instruction=args.instruction)
    print(json.dumps(smoke(task, policy, stats, "cuda:0")))


if __name__ == "__main__":
    main()
