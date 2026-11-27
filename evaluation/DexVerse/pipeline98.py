"""Four real cameras and native state98 text; isolated benchmark processor."""
import torch
import torch.nn.functional as F

from data98 import ROBOT
from ego98_joint_text.pipeline import JointPipeline as BasePipeline, collate
from ego98_joint_text.contract import wrap_chat
from ego98_joint.eval_prompt import action_only_eval
from ego98_posttrain.data98 import TaskNormalization


def condition_text(sample):
    sides=",".join(sample["sides"])
    cameras=",".join(sample["camera_names"])
    return ("Output: eef_faas; Embodiment: floating_shadow; Active sides: " + sides + "; "
            "EEF frame: robot_base_delta; EEF point: palm; Rotation: rot6d; "
            "EEF action: translation_delta_relative_rotation; Hand action: absolute_joint; "
            "Hand profile: shadow_faas_v1; Hand units: radian; "
            "Observed cameras: " + cameras)


def resize_rgb(array):
    image = torch.as_tensor(array.copy())
    if image.dtype != torch.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("expected real uint8 RGB")
    image = image.permute(2, 0, 1).float() / 255
    h, w = image.shape[-2:]
    height, width = (224, max(1, round(224 * w / h))) if h >= w else (max(1, round(224 * h / w)), 224)
    image = F.interpolate(image[None], size=(height, width), mode="bilinear", align_corners=False, antialias=True)[0]
    top, left = (224 - height) // 2, (224 - width) // 2
    return F.pad(image, (left, 224 - width - left, top, 224 - height - top)).clamp(0, 1)


class Pipeline98(BasePipeline):
    def __init__(self, qwen, fast, stats):
        super().__init__(qwen, fast, stats)
        self.chat.original.num_views = 3
        self.chat.original.action_mode = "end_effector"

    def __call__(self, sample):
        images = [resize_rgb(image) for image in sample["images"]]
        video = torch.stack([resize_rgb(image) for image in sample["video"]])
        return self.encode(sample, images, video)

    def encode(self, sample, images, video):
        if len(images) not in (2, 3) or video.shape != (5, 3, 224, 224):
            raise ValueError("two_or_three_views_and_five_video_frames_required")
        data = {key: torch.as_tensor(sample[key]) for key in (
            "state_mask", "action_mask", "action_is_pad", "video_frames_is_pad")}
        data["task"] = sample["task"]
        norm = self.norms[ROBOT]
        for key, mask in (("observation.state", "state_mask"), ("action", "action_mask")):
            data[key] = norm.transform(key, torch.as_tensor(sample[key]), data[mask])
        data["language_memory"] = condition_text(sample)
        for i, image in enumerate(images):
            data[f"observation.images.image{i}"] = image
            data[f"observation.images.image{i}_mask"] = torch.tensor(True)
        data["observation.video_frames"] = video * 2 - 1
        self.chat.original.num_views = len(images)
        result = self.chat(self.fast(data))
        decoded = self.chat.processor.tokenizer.decode(result["observation.input_ids"], skip_special_tokens=False)
        if condition_text(sample) not in decoded:
            raise ValueError("benchmark condition truncated")
        return result


class EvalPipeline98:
    def __init__(self, qwen, stats):
        from ego98_posttrain.vendor.annotationlib_worker_cache import initialize_worker
        initialize_worker()
        from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import InternVLAA15ChatProcessorTransformFn
        self.norm = TaskNormalization(stats[ROBOT])
        chat = InternVLAA15ChatProcessorTransformFn(
            pretrained_model_name_or_path=qwen, tokenize_state=True, max_length=1536,
            max_state_dim=98, use_fast_action_tokens=False, action_mode="end_effector",
            num_views=3, mode="eval")
        self.chat = action_only_eval(wrap_chat(chat))

    def __call__(self, sample):
        data = {key: torch.as_tensor(sample[key]) for key in ("state_mask", "action_mask")}
        data["task"] = sample["task"]
        data["observation.state"] = self.norm.transform("observation.state", torch.as_tensor(sample["observation.state"]), data["state_mask"])
        data["language_memory"] = condition_text(sample)
        if len(sample["images"]) not in (2, 3):
            raise ValueError("two_or_three_real_views_required")
        for i, image in enumerate(sample["images"]):
            data[f"observation.images.image{i}"] = resize_rgb(image)
            data[f"observation.images.image{i}_mask"] = torch.tensor(True)
        self.chat.original.num_views = len(sample["images"])
        return self.chat(data)


def collate_eval(samples):
    if len(samples) != 1:
        raise ValueError("evaluation uses one environment per connection")
    result = {}
    for key in ("observation.state", "state_mask", "action_mask",
                "observation.input_ids", "observation.attention_mask",
                "observation.fast_token_mask"):
        result[key] = torch.stack([s[key] for s in samples])
    for key in ("observation.pixel_values", "observation.image_grid_thw"):
        result[key] = torch.cat([s[key] for s in samples])
    return result
