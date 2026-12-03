"""Convert the frozen 485k student's native 98-slot prediction to the release trajectory interface."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from lerobot.policies.sagevla_d0.sys1 import Sys1Inputs


def trajectory(actions, means, scales, rates):
    """Decode physical rotations before resampling. At observation time the relative pose is identity."""
    decoded = actions[..., 25:34].detach().float().cpu().numpy() * scales[:, None] + means[:, None]
    query = np.arange(1, 51) / 30
    plans = []
    for value, rate in zip(decoded, rates, strict=True):
        first, second = value[:, 3:6], value[:, 6:]
        norm = np.linalg.norm(first, axis=1, keepdims=True)
        if (norm < 1e-8).any():
            raise ValueError("Degenerate first rotation column in Sys1 prediction")
        first = first / norm
        second = second - (first * second).sum(1, keepdims=True) * first
        norm = np.linalg.norm(second, axis=1, keepdims=True)
        if (norm < 1e-8).any():
            raise ValueError("Degenerate second rotation column in Sys1 prediction")
        second = second / norm
        rotations = np.stack((first, second, np.cross(first, second)), axis=-1)
        times = np.arange(51) / rate
        xyz = np.vstack((np.zeros(3), value[:, :3]))
        positions = np.stack([np.interp(query, times, col) for col in xyz.T], axis=-1)
        rot = Rotation.from_matrix(np.concatenate((np.eye(3)[None], rotations)))
        quats = Slerp(times, rot)(query).as_quat(canonical=True, scalar_first=True)
        plans.append(np.c_[positions, quats])
    output = actions.new_zeros((len(actions), 50, 98), dtype=torch.float32)
    output[..., 25:32] = torch.as_tensor(np.stack(plans), device=actions.device, dtype=torch.float32)
    return output


def sys1_inputs(proc, samples, device):
    proc.tokenizer.padding_side = "left"
    texts, images = [], []
    for s in samples:
        bins = np.digitize(s["state"] / 3, np.linspace(-1, 1, 257)[:-1]) - 1
        state = " ".join(map(str, bins))
        prompt = f"Task: {s['task']}; {s['condition']}; Control Mode: <joint>; State: {state}; Output: <Subtask, Action>"
        content = [dict(type="image") for _ in s["images"]] + [dict(type="text", text=prompt)]
        texts.append(
            proc.apply_chat_template(
                [
                    dict(role="system", content="You are a helpful physical assistant."),
                    dict(role="user", content=content),
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
        images.extend(s["images"])
    enc = proc(
        text=texts, images=images, do_rescale=False, return_tensors="pt", padding=True, truncation=False
    )
    if enc.input_ids.shape[1] > 1536:
        raise ValueError("Sys1 prompt exceeds student context budget")
    mask = torch.zeros(len(samples), 50, 98, device=device, dtype=torch.bool)
    mask[..., 25:34] = True
    return Sys1Inputs(
        enc.pixel_values.to(device),
        enc.image_grid_thw.to(device),
        enc.input_ids.to(device),
        enc.attention_mask.to(device).bool(),
        torch.as_tensor(np.stack([s["state"] for s in samples]), device=device),
        mask,
    )


def sys0_inputs(samples, quantiles, device):
    def stack(key):
        return np.stack([s[key] for s in samples])

    meta = stack("meta")
    meta[..., 1:] = quantiles.encode(meta[..., 1:], slice(0, 7))
    values = (
        quantiles.encode(stack("history")),
        quantiles.encode(stack("target")),
        meta,
        stack("observation_pose"),
        stack("reference_pose"),
        stack("age"),
    )
    return [torch.as_tensor(v, device=device, dtype=torch.float32) for v in values]
