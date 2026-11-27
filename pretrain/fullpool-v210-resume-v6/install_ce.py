"""Install only on a fresh independent policy; no global/frozen-file mutation."""

import inspect
import textwrap
from bounded_ce import VERSION, token_cross_entropy, replace_ce_source


def install(policy):
    import torch
    import video_model_v2 as video
    from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as stock

    before = tuple(policy.state_dict())
    source = textwrap.dedent(
        replace_ce_source(inspect.getsource(stock.InternVLAA15.forward))
    )
    old = "        if has_video:\n"
    assert source.count(old) == 1
    source = source.replace(
        old, "        video_loss = torch.zeros((), device=actions.device)\n" + old
    )
    scope = dict(
        stock.InternVLAA15.forward.__globals__, token_cross_entropy=token_cross_entropy
    )
    exec(compile(source, "<independent-bounded-ce-native-forward>", "exec"), scope)
    bounded_forward = scope["forward"]
    source = textwrap.dedent(inspect.getsource(video.StrictVideoInternVLAA15.forward))
    old = "output = super().forward("
    assert source.count(old) == 1
    source = source.replace(old, "output = bounded_forward(self, ")
    scope = dict(
        video.StrictVideoInternVLAA15.forward.__globals__,
        bounded_forward=bounded_forward,
    )
    exec(
        compile(source, "<independent-bounded-ce-strict-video-forward>", "exec"), scope
    )
    strict_forward = scope["forward"]

    class BoundedMixedModel(video.StrictVideoInternVLAA15):
        def forward(self, *args, video_frames=None, video_mask=None, **kwargs):
            actions = kwargs.get("actions", args[5] if len(args) > 5 else None)
            if actions is None or video_mask is None or video_mask.dtype != torch.bool:
                raise ValueError("explicit task mask required")
            if video_mask.shape != (actions.shape[0],):
                raise ValueError("task mask shape")
            if video_mask.any():
                return strict_forward(
                    self,
                    *args,
                    video_frames=video_frames,
                    video_mask=video_mask,
                    **kwargs,
                )
            if video_frames is not None:
                raise ValueError("pure VQA must not carry fabricated video")
            result = bounded_forward(
                self, *args, video_frames=None, video_mask=video_mask, **kwargs
            )
            assert torch.isfinite(result[2]) and result[2].item() == 0
            return result

    assert isinstance(policy.model, video.StrictVideoInternVLAA15)
    policy.model.__class__ = BoundedMixedModel
    assert tuple(policy.state_dict()) == before
    policy.model.ce_workspace_version = VERSION
    return policy
