import torch


def gated_mlp(x, gate_weight, up_weight, down_weight, activation="gelu_tanh"):
    gate = x @ gate_weight
    if activation == "gelu_tanh":
        gate = torch.nn.functional.gelu(gate, approximate="tanh")
    elif activation == "silu":
        gate = torch.nn.functional.silu(gate)
    else:
        raise ValueError(f"unsupported activation: {activation}")
    return (gate * (x @ up_weight)) @ down_weight
