"""Share the SageVLA D0 objective across frozen, Full and KI training."""

import torch
from torch import nn

from .sys1 import Sys1Inputs


class TrainingSystem(nn.Module):
    def __init__(self, sys1, sagevla_d0, stage: str, mode: str | None):
        super().__init__()
        self.sys1, self.sagevla_d0 = sys1, sagevla_d0
        self.stage, self.mode = stage, mode
        if stage == "sys0":
            self.sys1.requires_grad_(False)

    def checkpoint_model(self):
        # The paired frozen student is already identified by the run manifest.
        return self.sagevla_d0 if self.stage == "sys0" else self

    def losses(self, batch):
        inputs = Sys1Inputs(
            *(batch[key] for key in ("pixels", "grids", "tokens", "valid", "state", "action_mask"))
        )
        device_type = inputs.state.device.type
        if self.stage != "sys0":
            self.sys1.train()
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                loss = self.sys1.action_loss(inputs, batch["action"])
            yield "sys1", loss
        if self.stage != "sys1":
            self.sys1.eval()
            with torch.autocast(device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
                with torch.set_grad_enabled(torch.is_grad_enabled() and self.mode == "full"):
                    actions, cache = self.sys1.rollout(inputs)
                loss = self.sagevla_d0(
                    actions,
                    cache,
                    batch["history"],
                    batch["target"],
                    batch["meta"],
                    batch["observation_pose"],
                    batch["reference_pose"],
                    batch["age"],
                )
            yield "sys0", loss
