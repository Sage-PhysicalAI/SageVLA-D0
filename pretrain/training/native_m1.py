"""H original M1 transform calls; only PT path and existing98 batch interface.

No coordinate/text rewrite, filtering, redraw or custom label acceptance.
"""
from lerobot.datasets.pretraining_layout import identifier

from lerobot.transforms.core import (
    ResizeVQAImagesWithPadFn,
    PadStateAndActionTransformFn,
)
from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import (
    InternVLAA15VQAProcessorTransformFn,
)


class NativeM1Pipeline:
    def __init__(self, qwen_path):
        self.resize = ResizeVQAImagesWithPadFn(height=224, width=224)
        self.pad = PadStateAndActionTransformFn(max_state_dim=98, max_action_dim=98)
        self.processor = InternVLAA15VQAProcessorTransformFn(
            pretrained_model_name_or_path=qwen_path
        )
        assert self.processor.max_length == 650

    def __call__(self, data):
        result = self.processor(self.pad(self.resize(data)))
        stats = result["a15_sequence_stats"]
        full, kept = int(stats[2]), int(stats[3])
        supervised = int((result["VQA.labels"][1:] != -100).sum())
        result["m1_sequence_audit"] = dict(
            policy=identifier("vision-language-224px-650-tokens"),
            max_length=650,
            full_tokens=full,
            kept_tokens=kept,
            supervised_tokens=supervised,
            truncated=full > 650,
            zero_label_due_to_truncation=(supervised == 0 and full > 650),
        )
        return result
