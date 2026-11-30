import torch


def rope_interleaved(x, cosine, sine):
    """Cosine/sine broadcast against x[..., 0::2]; positions are caller-owned."""
    if x.shape[-1] % 2:
        raise ValueError("RoPE requires an even last dimension")
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, odd * cosine + even * sine), -1).flatten(-2)
