"""DexJoCo inference with the trained continuous-state projection."""

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np
import torch
from ego98_joint.eval_prompt import PROMPT_CONTRACT, action_only_eval
from ego98_posttrain.serve import TaskPolicy, serve

from benchmark_checkpoint import load_checkpoint
from .contract import ContinuousImageChatPipeline as ImageChatPipeline, require_complete_student_shapes
from .evaluation_contract import TASKS, evaluation_metadata
from .policy import construct


class JointTaskPolicy(TaskPolicy):
    def __init__(self, checkpoint, qwen, wan, task, seed, variant="action"):
        if seed not in (0,) or variant != "action":
            raise ValueError("stepcurve_seed_prompt")
        self.eval_seed = seed
        # This is a new inference load, not a training restart or an old gate rerun.
        payload = load_checkpoint(checkpoint)
        self.metadata = evaluation_metadata(payload, task, checkpoint)
        self.robot_type = self.metadata["statistics_key"]
        torch.manual_seed(self.eval_seed)
        self.policy = construct(qwen, wan, "cuda")
        source, target = payload["model"], self.policy.state_dict()
        require_complete_student_shapes(
            {k: v.shape for k, v in source.items()}, {k: v.shape for k, v in target.items()}
        )
        if len(target) != 953 or self.policy.config.num_inference_steps != 10:
            raise ValueError("joint_inference_model_contract")
        with torch.no_grad():
            for key, value in target.items():
                if source[key].dtype != value.dtype:
                    raise ValueError("joint_dtype_mismatch:" + key)
                value.copy_(source[key])
        self.policy.eval()
        self.pipeline = ImageChatPipeline(qwen, payload["statistics"][self.robot_type], mode="eval")
        self.pipeline.chat = action_only_eval(self.pipeline.chat, variant)
        self.metadata.update(prompt_contract=PROMPT_CONTRACT, prompt_output="Action", prompt_variant=variant, seed=seed, inference_seed=seed)
        self.camera_keys = (
            ["base", "wrist_left", "wrist_right"] if task.startswith("bimanual_") else ["base", "wrist"]
        )
        self.metadata["student_entries"] = len(target)
        del payload, source, target

    def warmup(self, prompt):
        start = time.monotonic()
        state = np.zeros(self.metadata["native_state_dim"], dtype=np.float32)
        state[3] = 1.0  # Valid wxyz quaternion; synthetic, never a replayed input.
        if len(state) == 46:
            state[10] = 1.0  # Dual layout: right pose[0:7], left pose[7:14], then hands.
        observation = {key: np.zeros((224, 224, 3), dtype=np.uint8) for key in self.camera_keys}
        observation.update(state=state, prompt=prompt)
        for _ in range(2):
            self.infer(observation)
        torch.cuda.synchronize()
        torch.manual_seed(self.eval_seed)  # Match reference: two warmups, then reset before accepting clients.
        self.metadata["warmup"] = {
            "passed": True,
            "calls": 2,
            "synthetic": True,
            "seed_reset": self.eval_seed,
            "seconds": time.monotonic() - start,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(0,), default=0)
    parser.add_argument("--variant", choices=("action",), default="action")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-path", required=True)
    parser.add_argument("--wan-path", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    if args.ready.exists() or torch.cuda.device_count() != 1:
        raise ValueError("fresh_single_gpu_server_required")
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.9)
    policy = JointTaskPolicy(args.checkpoint, args.qwen_path, args.wan_path, args.task, args.seed, args.variant)
    policy.warmup(args.prompt)
    asyncio.run(serve(policy, "127.0.0.1", args.port, args.ready))


if __name__ == "__main__":
    main()
