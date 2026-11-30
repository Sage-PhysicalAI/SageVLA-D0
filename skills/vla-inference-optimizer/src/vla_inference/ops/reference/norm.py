import torch


def rms_norm(x, gamma=None, eps=1e-6):
    value = x.float()
    value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + eps)
    if gamma is not None:
        value = value * gamma.float()
    return value.to(x.dtype)


def layer_norm(x, weight=None, bias=None, eps=1e-5):
    value = torch.nn.functional.layer_norm(
        x.float(), (x.shape[-1],),
        None if weight is None else weight.float(),
        None if bias is None else bias.float(), eps,
    )
    return value.to(x.dtype)
