"""The shared SageVLA D0 observation and normalization contract."""

import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Lock

import numpy as np
import torch

from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
from lerobot.utils.constants import OBS_STR

from .video import pad_rgb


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


class ProcessorKwargs:
    """Cache merged settings and give each processor call a private copy."""

    def __init__(self, processor):
        self.processor = processor
        self.merge = processor._merge_kwargs
        self.cache = OrderedDict()

    def __call__(self, model_kwargs, tokenizer_init_kwargs=None, **kwargs):
        init = tokenizer_init_kwargs or {}
        effective = {name: getattr(self.processor.tokenizer, name, value) for name, value in init.items()}
        options = (kwargs, init, effective, model_kwargs._defaults)
        key = model_kwargs, json.dumps(options, sort_keys=True, default=repr)
        if key not in self.cache:
            merged = self.merge(model_kwargs, tokenizer_init_kwargs=tokenizer_init_kwargs, **kwargs)
            self.cache[key] = deepcopy(merged)
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return deepcopy(self.cache[key])


class ObservationPreprocessor:
    def __init__(self, processor):
        self.processor = processor
        self.settings = ProcessorKwargs(processor.chat.processor)
        processor.chat.processor._merge_kwargs = self.settings
        self.pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="sagevla-rgb")
        self.lock = Lock()
        self.lookup = (torch.arange(256, dtype=torch.float32) / 255).numpy()

    def _image(self, image):
        return torch.from_numpy(self.lookup[pad_rgb(image)]).permute(2, 0, 1)

    def __call__(self, state, prompt, images, active):
        with self.lock:
            return self.processor(state, prompt, list(self.pool.map(self._image, images)), active)

    def close(self):
        self.pool.shutdown(wait=True)
        self.processor.chat.processor._merge_kwargs = self.settings.merge
