"""Dataset config for the prepared 98/98 mixed view (abs mode)."""
from dataclasses import dataclass, field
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
from .egoverse_pretrain_transforms_98 import (
    ValidateEgoVersePretrain98ViewTransformFn, UnifyEgoVersePretrain98InputsTransformFn,
    UnifyEgoVersePretrain98VQAInputsTransformFn,
)


@DatasetConfig.register_subclass("internvla_a1_5_ego_pretrain_98")
@dataclass
class EgoPretrain98DatasetConfig(InternVLAA15DatasetConfig):
    max_state_dim: int = 98
    max_action_dim: int = 98
    max_prompt_length: int = 1024
    action_mode: str = "abs"
    use_fast_action_tokens: bool = True
    data_transforms: TransformGroup = field(default_factory=lambda: TransformGroup(inputs=[
        ResizeImagesWithPadFn(height=224, width=224), RemapImageKeyTransformFn(),
        ExtractVideoFramesTransformFn(), NormalizeTransformFn(), ComposeFieldsTransform(),
        ValidateEgoVersePretrain98ViewTransformFn(),
        FASTInternVLAA15ActionTokenizerTransformFn(max_action_dim=98),
        InternVLAA15ChatProcessorTransformFn(tokenize_state=False, max_state_dim=98,
                                              max_length=1024, use_fast_action_tokens=True),
        PadStateAndActionTransformFn(max_state_dim=98, max_action_dim=98),
        UnifyEgoVersePretrain98InputsTransformFn(),
    ], outputs=[]))


@DatasetConfig.register_subclass("internvla_a1_5_ego_pretrain_98_vqa")
@dataclass
class EgoPretrain98VQADatasetConfig(InternVLAA15VQADatasetConfig):
    max_state_dim: int = 98
    max_action_dim: int = 98
    data_transforms: TransformGroup = field(default_factory=lambda: TransformGroup(inputs=[
        ResizeVQAImagesWithPadFn(height=448, width=448),
        InternVLAA15VQAProcessorTransformFn(max_length=1024),
        PadStateAndActionTransformFn(max_state_dim=98, max_action_dim=98),
        UnifyEgoVersePretrain98VQAInputsTransformFn(),
    ], outputs=[]))
