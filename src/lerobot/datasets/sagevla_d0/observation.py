"""The shared SageVLA D0 observation and normalization contract."""

import numpy as np
import torch

from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
from lerobot.utils.constants import OBS_STR


class ObservationChat(InternVLAA15ChatProcessorTransformFn):
    """Use the common chat format with quantile-scaled state text."""

    def _encode_state(self, data):
        state = data["observation.state"].numpy()
        bins = np.linspace(-1, 1, 257)[:-1]
        return "State: " + " ".join(map(str, np.digitize(state, bins) - 1))


class Quantiles:
    def __init__(self, values: dict, size: int):
        self.low = np.asarray(values["q01"], dtype=np.float64)
        high = np.asarray(values["q99"], dtype=np.float64)
        if self.low.shape != (size,) or high.shape != (size,):
            raise ValueError(f"Expected {size} quantiles")
        if not np.isfinite([self.low, high]).all() or (high < self.low).any():
            raise ValueError("Invalid normalization quantiles")
        self.span = high - self.low + 1e-6

    def encode(self, value, slots=slice(None)):
        return (2 * (value - self.low[slots]) / self.span[slots] - 1).astype(np.float32)

    def decode(self, value, slots=slice(None)):
        return (value + 1) / 2 * self.span[slots] + self.low[slots]


class ObservationProcessor:
    def __init__(self, qwen: str):
        self.chat = ObservationChat(
            pretrained_model_name_or_path=qwen,
            max_length=1536,
            max_state_dim=98,
            tokenize_state=True,
            action_mode="abs",
            mode="action_inference",
            use_fast_action_tokens=False,
            truncation=False,
        )

    def __call__(self, state, task, images, active):
        values = {"observation.state": state, "task": task}
        for index, image in enumerate(images):
            values[f"observation.images.image{index}"] = image
            values[f"observation.images.image{index}_mask"] = True
        encoded = self.chat(values)
        ids = encoded[f"{OBS_STR}.input_ids"]
        if len(ids) > self.chat.max_length:
            raise ValueError("Observation prompt exceeds the 1536-token budget")
        mask = torch.zeros(50, 98, dtype=torch.bool)
        mask[:, active] = True
        return {
            "pixels": encoded[f"{OBS_STR}.pixel_values"],
            "grids": encoded[f"{OBS_STR}.image_grid_thw"],
            "tokens": ids,
            "valid": encoded[f"{OBS_STR}.attention_mask"].bool(),
            "state": state,
            "action_mask": mask,
        }
