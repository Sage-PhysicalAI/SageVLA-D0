"""98/98 mixed-pretraining policy config (Rot6D v3, action_mode=abs)."""
from dataclasses import dataclass
from lerobot.configs.policies import PreTrainedConfig
from .configuration_internvla_a1_5 import InternVLAA15Config
from .contract98 import CONTRACT


@PreTrainedConfig.register_subclass("internvla_a1_5_ego_pretrain_98")
@dataclass
class EgoPretrain98Config(InternVLAA15Config):
    max_state_dim: int = 98
    max_action_dim: int = 98
    chunk_size: int = 50
    n_action_steps: int = 50
    tokenize_state: bool = False
    gradient_checkpointing: bool = False
    action_loss_only: bool = False
    enable_vqa_loss: bool = True
    video_loss_weight: float = 1.0
    frame_mode_embedding_enabled: bool = False   # metadata rides the prompt
    action_mode: str = "abs"
    ego98_contract: str = CONTRACT

    def __post_init__(self):
        super().__post_init__()
        if self.ego98_contract != CONTRACT:
            raise ValueError("foreign_ego98_contract")
        if (self.max_state_dim, self.max_action_dim, self.chunk_size,
                self.n_action_steps) != (98, 98, 50, 50):
            raise ValueError("ego98_requires_state98_action98_h50")
        if self.action_mode != "abs":
            raise ValueError("ego98_smoke_is_abs_only")
        if self.frame_mode_embedding_enabled:
            raise ValueError("ego98_frame_embedding_disabled_use_prompt")
        if self.action_loss_only or not self.enable_vqa_loss or self.video_loss_only:
            raise ValueError("do_not_replace_mixed_pretraining_with_action_only")
        if (self.action_token_min, self.action_token_max) != (248077, 250124):
            raise ValueError("action_token_mapping_must_not_change")
