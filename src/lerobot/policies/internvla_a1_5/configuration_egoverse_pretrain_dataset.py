"""Dataset configs for the reviewed, prepared mixed EgoVerse view."""
from dataclasses import dataclass, field, replace
from lerobot.configs.default import DatasetConfig, VQADatasetConfig
from lerobot.policies.internvla_a1_5.configuration_internvla_a1_5 import (
    InternVLAA15DatasetConfig, InternVLAA15VQADatasetConfig,
    UnifyInternVLAA15InputsTransformFn, UnifyInternVLAA15VQAInputsTransformFn,
)
from lerobot.policies.internvla_a1_5.transform_internvla_a1_5 import (
    FASTInternVLAA15ActionTokenizerTransformFn, InternVLAA15ChatProcessorTransformFn,
    ExtractVideoFramesTransformFn, InternVLAA15VQAProcessorTransformFn,
)
from lerobot.transforms.core import (
    ComposeFieldsTransform, PadStateAndActionTransformFn, RemapImageKeyTransformFn,
    ResizeImagesWithPadFn, ResizeVQAImagesWithPadFn, TransformGroup, NormalizeTransformFn,
)
from .egoverse_pretrain_transforms import (
    ValidateEgoVersePretrainViewTransformFn, UnifyEgoVersePretrainInputsTransformFn,
    UnifyEgoVersePretrainVQAInputsTransformFn,
)


@DatasetConfig.register_subclass("internvla_a1_5_ego_pretrain")
@dataclass
class EgoPretrainDatasetConfig(InternVLAA15DatasetConfig):
    max_state_dim: int = 96
    max_action_dim: int = 82
    max_prompt_length: int = 650
    action_mode: str = "abs"
    use_fast_action_tokens: bool = True
    data_transforms: TransformGroup = field(default_factory=lambda: TransformGroup(inputs=[
        ResizeImagesWithPadFn(height=224, width=224), RemapImageKeyTransformFn(),
        ExtractVideoFramesTransformFn(), NormalizeTransformFn(), ComposeFieldsTransform(),
        ValidateEgoVersePretrainViewTransformFn(),
        FASTInternVLAA15ActionTokenizerTransformFn(max_action_dim=82),
        InternVLAA15ChatProcessorTransformFn(tokenize_state=False, max_state_dim=96,
                                              max_length=650, use_fast_action_tokens=True),
        PadStateAndActionTransformFn(max_state_dim=96, max_action_dim=82),
        UnifyEgoVersePretrainInputsTransformFn(),
    ], outputs=[]))

    def __post_init__(self):
        DatasetConfig.__post_init__(self)
        if self.action_mode != "abs":
            raise ValueError("prepared_egoverse_actions_are_already_reviewed_deltas")
        if self.tokenize_state:
            raise ValueError("state_tokenization_not_supported_with_frame_conditioning")


@VQADatasetConfig.register_subclass("internvla_a1_5_ego_pretrain")
@dataclass
class EgoPretrainVQADatasetConfig(InternVLAA15VQADatasetConfig):
    max_state_dim: int = 96
    max_action_dim: int = 82
    data_transforms: TransformGroup = field(default_factory=lambda: TransformGroup(inputs=[
        ResizeVQAImagesWithPadFn(height=224, width=224),
        PadStateAndActionTransformFn(max_state_dim=96, max_action_dim=82),
        InternVLAA15VQAProcessorTransformFn(),
        UnifyEgoVersePretrainVQAInputsTransformFn(),
    ], outputs=[]))
