def tensor_signature(tensor):
    return (tuple(tensor.shape), tensor.dtype, tensor.device, tuple(tensor.stride()))


def copy_static_inputs(buffers, inputs):
    if set(buffers) != set(inputs):
        raise ValueError("graph input names changed")
    for name, value in inputs.items():
        if tensor_signature(buffers[name]) != tensor_signature(value):
            raise ValueError(f"graph shape/dtype/device/layout guard failed: {name}")
    for name, value in inputs.items():
        buffers[name].copy_(value)


def clone_output_tree(output):
    if isinstance(output, dict):
        return {key: clone_output_tree(value) for key, value in output.items()}
    if isinstance(output, tuple):
        return tuple(clone_output_tree(value) for value in output)
    if isinstance(output, list):
        return [clone_output_tree(value) for value in output]
    if hasattr(output, "clone"):
        return output.clone()
    raise TypeError("captured outputs must be tensors or tensor containers")
