"""Mixed pretraining, distinct from every DexJoCo U82/absquat configuration."""
from dataclasses import dataclass
from lerobot.configs.policies import PreTrainedConfig
from .configuration_internvla_a1_5 import InternVLAA15Config
from .egoverse_pretrain_contract import CONTRACT


@PreTrainedConfig.register_subclass("internvla_a1_5_ego_pretrain")
@dataclass
class EgoPretrainConfig(InternVLAA15Config):
    max_state_dim: int = 96
    max_action_dim: int = 82
    chunk_size: int = 50
    n_action_steps: int = 50
    tokenize_state: bool = False
    gradient_checkpointing: bool = False
    action_loss_only: bool = False
    enable_vqa_loss: bool = True
    video_loss_weight: float = 1.0
    frame_mode_embedding_enabled: bool = True
    ego_pretrain_contract: str = CONTRACT

    def __post_init__(self):
        super().__post_init__()
        if self.ego_pretrain_contract != CONTRACT:
            raise ValueError("foreign_ego_pretrain_contract")
        if (self.max_state_dim, self.max_action_dim, self.chunk_size, self.n_action_steps) != (96, 82, 50, 50):
            raise ValueError("ego_pretrain_requires_state96_action82_h50")
        if self.action_loss_only or not self.enable_vqa_loss or self.video_loss_only:
            raise ValueError("do_not_replace_mixed_pretraining_with_dexjoco_action_only")
        if self.tokenize_state and self.frame_mode_embedding_enabled:
            raise ValueError("frame_embedding_requires_continuous_state")
        if (self.action_token_min, self.action_token_max) != (248077, 250124):
            raise ValueError("action_token_mapping_must_not_change")
        if self.pretrained_path is not None:
            raise ValueError("checkpoint_migration_requires_explicit_semantic_gate")
