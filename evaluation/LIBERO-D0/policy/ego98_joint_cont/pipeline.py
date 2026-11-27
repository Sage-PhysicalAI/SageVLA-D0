"""Local FAST, continuous state, real multiview images and five video frames."""

import importlib.util
import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as functional
from ego98_joint.cameras import camera_order
from ego98_posttrain.data98 import TaskNormalization
from libero98.adapter import condition_text
from ego98_posttrain.vendor.annotationlib_worker_cache import initialize_worker


class JointPipeline:
    def __init__(self, qwen, fast_root, statistics):
        initialize_worker()
        from transformers import PreTrainedTokenizerFast

        from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import (
            FASTInternVLAA15ActionTokenizerTransformFn,
            InternVLAA15ChatProcessorTransformFn,
        )

        self.norms = {
            key: TaskNormalization(value) for key, value in statistics.items()
        }
        self.decoders = OrderedDict()
        root = Path(fast_root)
        spec = importlib.util.spec_from_file_location(
            "joint_local_fast", root / "processing_action_tokenizer.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cfg = json.loads((root / "processor_config.json").read_text())
        bpe = PreTrainedTokenizerFast(
            tokenizer_file=str(root / "tokenizer.json"),
            clean_up_tokenization_spaces=False,
        )
        self.fast = object.__new__(FASTInternVLAA15ActionTokenizerTransformFn)
        self.fast.action_tokenizer = module.UniversalActionProcessor(
            bpe,
            scale=cfg["scale"],
            min_token=cfg["min_token"],
            vocab_size=cfg["vocab_size"],
            action_dim=98,
            time_horizon=50,
        )
        self.fast.max_action_dim, self.fast.chunk_size = 98, 50
        self.chat = InternVLAA15ChatProcessorTransformFn(
            pretrained_model_name_or_path=qwen,
            tokenize_state=False,
            max_length=1536,
            max_state_dim=98,
            use_fast_action_tokens=True,
            action_mode="end_effector",
            num_views=3,
            mode="train",
        )

        from .contract import wrap_chat

        self.chat = wrap_chat(self.chat)

    def decoder(self, path):
        from torchcodec.decoders import VideoDecoder

        key = str(path)
        if key not in self.decoders:
            if len(self.decoders) >= 3:
                self.decoders.popitem(last=False)
            self.decoders[key] = VideoDecoder(key, device="cpu", num_ffmpeg_threads=1)
        self.decoders.move_to_end(key)
        return self.decoders[key]

    @staticmethod
    def resize(frame):
        if frame.dtype != torch.uint8:
            raise ValueError("expected_uint8_decoded_frame")
        value = frame.float() / 255
        if value.ndim != 3 or value.shape[0] != 3 or value.shape[1] != value.shape[2]:
            raise ValueError("expected_square_rgb")
        resized = functional.interpolate(
            value[None],
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
        if (
            not bool(torch.isfinite(resized).all())
            or resized.min() < -1e-6
            or resized.max() > 1 + 1e-6
        ):
            raise ValueError("resized_image_outside_roundoff_tolerance")
        return resized.clamp(0, 1)

    def __call__(self, sample):
        images=[self.resize(x) for x in sample.pop('images')]
        video=torch.stack([self.resize(x) for x in sample.pop('video')])
        return self.encode(sample,images,video)

    def encode(self, sample, images, video):
        if len(images) not in (2, 3) or video.shape != (5, 3, 224, 224):
            raise ValueError("joint_image_video_shape")
        data = {
            key: sample[key]
            for key in (
                "state_mask",
                "action_mask",
                "task",
                "action_is_pad",
                "video_frames_is_pad",
            )
        }
        norm = self.norms[sample["robot_type"]]
        for key, mask in (
            ("observation.state", "state_mask"),
            ("action", "action_mask"),
        ):
            data[key] = norm.transform(key, sample[key], sample[mask])
        data["language_memory"] = condition_text(sample["robot_type"], len(images))
        for i, value in enumerate(images):
            if (
                not bool(torch.isfinite(value).all())
                or value.min() < 0
                or value.max() > 1
            ):
                raise ValueError("image_range")
            data[f"observation.images.image{i}"] = value
            data[f"observation.images.image{i}_mask"] = torch.tensor(True)
        for i in range(len(images), 3):
            data[f"observation.images.image{i}_mask"] = torch.tensor(False)
        data["observation.video_frames"] = video * 2 - 1
        result = self.chat(self.fast(data))
        decoded = self.chat.processor.tokenizer.decode(
            result["observation.input_ids"][
                result["observation.attention_mask"].bool()
            ],
            skip_special_tokens=False,
        )
        if data["language_memory"] not in decoded:
            raise ValueError("condition_truncated")
        if bool((result["observation.state"][~result["state_mask"]] != 0).any()):
            raise ValueError("inactive_state_nonzero")
        return result


def collate(samples):
    from ego98_posttrain.image_pipeline import collate98

    result = collate98(samples)
    for key in ["libero_global_index","libero_suite_id"]:
        if key in samples[0]:result[key]=torch.stack([x[key] for x in samples])
    for key in (
        "VQA.labels",
        "action_is_pad",
        "video_frames_is_pad",
        "observation.video_frames",
    ):
        result[key] = torch.stack([sample[key] for sample in samples])
    return result
