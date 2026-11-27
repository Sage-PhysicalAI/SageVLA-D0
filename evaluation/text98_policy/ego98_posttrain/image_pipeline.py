"""Independent real-video and chat path for DexJoCo98 action-only training."""

from collections import OrderedDict

import torch
import torch.nn.functional as functional

from .data98 import TaskNormalization

CONDITION_VERSION = "dexjoco-semantic98-world-v1"


def condition_text(robot_type: str, camera_count: int) -> str:
    """Do not mislabel simulator world coordinates as robot-base coordinates.

    This additive benchmark condition is distinct from frozen pretraining r3.
    Dataset paths, task identities, QC results and future masks never enter it.
    """
    if robot_type not in {"dexjoco_single_arm", "dexjoco_dual_arm"} or camera_count not in {2, 3}:
        raise ValueError("unsupported_condition_capabilities")
    dual = robot_type == "dexjoco_dual_arm"
    blocks = "eef_left,eef_right,faas_left,faas_right" if dual else "eef_right,faas_right"
    return (
        f"Output: eef_faas; Requested blocks: {blocks}; Embodiment: articulated_robot; "
        f"Joint schema: none; Hands: left={'allegro' if dual else 'none'},right=allegro; "
        "Joint action: none; Joint units: none; EEF action: relative_pose; "
        "EEF frame: simulator_world_delta; EEF point: flange; Rotation: rot6d; "
        f"Hand action: absolute_joint; Observed cameras: {camera_count}"
    )


class ImageChatPipeline:
    def __init__(self, qwen_path: str, stats: dict, *, mode="train"):
        from .vendor.annotationlib_worker_cache import initialize_worker

        initialize_worker()
        from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import (
            InternVLAA15ChatProcessorTransformFn,
        )

        if mode not in {"train", "eval"}:
            raise ValueError("invalid_chat_mode")
        self.normalization = TaskNormalization(stats)
        self.decoders = OrderedDict()
        self.chat = InternVLAA15ChatProcessorTransformFn(
            pretrained_model_name_or_path=qwen_path,
            tokenize_state=False,
            max_state_dim=98,
            use_fast_action_tokens=False,
            action_mode="end_effector",
            num_views=3,
            mode=mode,
        )

    def __call__(self, sample: dict) -> dict:
        from torchcodec.decoders import VideoDecoder

        images = []
        for _, reference in sorted(sample["camera_frames"].items()):
            key = str(reference["path"])
            if key not in self.decoders:
                if len(self.decoders) >= 3:
                    self.decoders.popitem(last=False)
                self.decoders[key] = VideoDecoder(key, device="cpu", num_ffmpeg_threads=1)
            self.decoders.move_to_end(key)
            frame = self.decoders[key].get_frame_played_at(reference["timestamp"])
            images.append(frame.data.float() / 255)
        return self.encode_images(sample, images)

    def encode_images(self, sample: dict, images: list[torch.Tensor]) -> dict:
        if len(images) not in {2, 3}:
            raise ValueError("expected_two_or_three_real_views")
        data = {key: sample[key] for key in ("state_mask", "action_mask", "task")}
        for key, mask in (("observation.state", "state_mask"), ("action", "action_mask")):
            data[key] = self.normalization.transform(key, sample[key], sample[mask])
        data["language_memory"] = condition_text(sample["robot_type"], len(images))
        for index, image in enumerate(images):
            if image.ndim != 3 or image.shape[0] != 3 or not torch.isfinite(image).all():
                raise ValueError("invalid_decoded_rgb")
            # DexJoCo stored views are square. Fail instead of silently distorting a new source.
            if image.shape[1] != image.shape[2]:
                raise ValueError("non_square_dexjoco_image")
            data[f"observation.images.image{index}"] = functional.interpolate(
                image.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False, antialias=True
            ).squeeze(0)
            data[f"observation.images.image{index}_mask"] = torch.tensor(True)
        for index in range(len(images), 3):
            data[f"observation.images.image{index}_mask"] = torch.tensor(False)
        result = self.chat(data)
        decoded = self.chat.processor.tokenizer.decode(
            result["observation.input_ids"][result["observation.attention_mask"].bool()],
            skip_special_tokens=False,
        )
        if data["language_memory"] not in decoded:
            raise ValueError("condition_truncated_or_changed")
        return result


def collate98(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("empty_batch")
    result = {}
    for key in ("observation.state", "action", "state_mask", "action_mask"):
        result[key] = torch.stack([sample[key] for sample in samples])
    for key in ("observation.pixel_values", "observation.image_grid_thw"):
        result[key] = torch.cat([sample[key] for sample in samples])
    # Training is fixed-length650; evaluation supports one variable-length sample.
    for key in ("observation.input_ids", "observation.attention_mask", "observation.fast_token_mask"):
        lengths = {sample[key].shape for sample in samples}
        if len(lengths) != 1:
            raise ValueError("chat_batch_requires_equal_length")
        result[key] = torch.stack([sample[key] for sample in samples])
    return result
