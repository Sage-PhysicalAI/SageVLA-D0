"""Independent task-aware policy; frozen running training is never patched."""

import inspect, textwrap, types
import torch


def policy_forward(original):
    source = textwrap.dedent(inspect.getsource(original))
    pairs = [
        (
            'video_frames=batch["observation.video_frames"]',
            'video_frames=batch.get("observation.video_frames")',
        )
    ]
    for old, new in pairs:
        assert source.count(old) == 1
        source = source.replace(old, new)
    namespace = dict(original.__globals__)
    exec(compile(source, "<aligned-M1-subset-policy>", "exec"), namespace)
    return namespace["forward"]


def install(policy):
    import video_model_v2 as video
    from lerobot.policies.internvla_a1_5 import modeling_internvla_a1_5 as stock

    base = stock.InternVLAA15
    source = textwrap.dedent(inspect.getsource(base.forward))
    old = "        if has_video:\n"
    assert source.count(old) == 1
    source = source.replace(
        old, "        video_loss = torch.zeros((), device=actions.device)\n" + old
    )
    namespace = dict(base.forward.__globals__)
    exec(compile(source, "<new-explicit-no-video-task-branch>", "exec"), namespace)
    no_video_forward = namespace["forward"]
    strict = video.StrictVideoInternVLAA15

    class MixedModel(strict):
        def forward(self, *args, video_frames=None, video_mask=None, **kwargs):
            actions = kwargs.get("actions", args[5] if len(args) > 5 else None)
            if (
                actions is None
                or video_mask is None
                or video_mask.dtype != torch.bool
                or video_mask.shape != (actions.shape[0],)
            ):
                raise ValueError("explicit task mask required")
            if video_mask.any():
                result = super().forward(
                    *args, video_frames=video_frames, video_mask=video_mask, **kwargs
                )
                return result
            if video_frames is not None:
                raise ValueError("pure VQA may not carry fabricated video")
            result = no_video_forward(
                self, *args, video_frames=None, video_mask=video_mask, **kwargs
            )
            assert torch.isfinite(result[2]) and result[2].item() == 0
            return result

    assert type(policy.model) is strict
    policy.model.__class__ = MixedModel
    forward = policy_forward(type(policy).forward)
    policy.forward = types.MethodType(forward, policy)
    return policy
