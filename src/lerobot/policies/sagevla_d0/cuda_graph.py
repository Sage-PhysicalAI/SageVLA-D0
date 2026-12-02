"""Static CUDA execution for the SageVLA D0 sampling tensors."""

import torch

from .attention import LayerKV, TextContext


class PinnedInputs:
    """Reuse one host/device staging buffer per field on an inference lane."""

    def __init__(self, device):
        self.device = device
        self.buffers = {}

    def copy(self, name, value):
        source = torch.as_tensor(value)
        if name not in self.buffers:
            host = torch.empty_like(source, device="cpu", pin_memory=True)
            self.buffers[name] = host, torch.empty_like(source, device=self.device)
        host, target = self.buffers[name]
        if source.shape != host.shape or source.dtype != host.dtype:
            raise ValueError(f"SageVLA D0 input geometry changed for {name}")
        host.copy_(source)
        return target.copy_(host, non_blocking=True)


class PinnedOutputs:
    """Copy related outputs on the producing stream and synchronize once."""

    def __init__(self):
        self.buffers = None

    def copy(self, *values):
        if self.buffers is None:
            self.buffers = tuple(torch.empty_like(value, device="cpu", pin_memory=True) for value in values)
        for host, value in zip(self.buffers, values, strict=True):
            host.copy_(value, non_blocking=True)
        torch.cuda.current_stream(values[0].device).synchronize()
        return self.buffers


class FrozenSample(torch.nn.Module):
    def __init__(self, modules, sample):
        super().__init__()
        self.models = torch.nn.ModuleList(modules)
        self.sample = sample

    def forward(self, *inputs):
        return self.sample(*inputs)


class SampleGraph:
    """Capture on the owning inference stream and keep input storage private."""

    def __init__(self, sample, inputs, modules=()):
        self.inputs = tuple(tensor.clone() for tensor in inputs)
        self.kernel = FrozenSample(modules, sample)
        self.weights = {
            f"{name}.{role}": value.to(torch.bfloat16)
            for name, layer in self.kernel.named_modules()
            if isinstance(layer, torch.nn.Linear)
            for role, value in layer.named_parameters(recurse=False)
            if value.dtype == torch.float32
        }

        def run():
            return torch.func.functional_call(self.kernel, self.weights, self.inputs)

        for _ in range(3):
            run()
        self.graph = torch.cuda.CUDAGraph()
        torch.cuda.current_stream().synchronize()
        torch.clear_autocast_cache()
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            self.output = run()

    def __call__(self, inputs):
        for target, value in zip(self.inputs, inputs, strict=True):
            if target.shape != value.shape or target.dtype != value.dtype:
                raise ValueError("SageVLA D0 sampling geometry changed after CUDA warmup")
            target.copy_(value)
        self.graph.replay()
        return self.output


def snapshot(actions, context):
    """Own the outputs until every dependent Sys0 request finishes."""
    return actions.clone(), TextContext(
        {index: LayerKV(kv.key.clone(), kv.value.clone()) for index, kv in context.layers.items()},
        context.mask.clone(),
        context.positions.clone(),
    )


class VisionGraph:
    """Capture one fixed image grid using Qwen's original vision blocks."""

    def __init__(self, visual):
        self.visual = visual
        self.graph = None

    def __call__(self, pixels, grid_cpu):
        grid_cpu = grid_cpu.reshape(-1, 3)
        pixels = pixels.reshape(-1, pixels.shape[-1])
        if self.graph is None:
            self.grid = grid_cpu.clone()
            grid = grid_cpu.to(pixels.device)
            position = self.visual.fast_pos_embed_interpolate(grid)
            rotation = self.visual.rot_pos_emb(grid)
            rotation = torch.cat((rotation, rotation), dim=-1)
            pair = (rotation.cos(), rotation.sin())
            lengths = torch.repeat_interleave(grid_cpu[:, 1] * grid_cpu[:, 2], grid_cpu[:, 0])
            bounds = torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))

            def encode(values):
                hidden = self.visual.patch_embed(values) + position
                for block in self.visual.blocks:
                    hidden = block(hidden, cu_seqlens=bounds, position_embeddings=pair)
                return self.visual.merger(hidden)

            self.graph = SampleGraph(encode, (pixels,), (self.visual,))
        if not torch.equal(self.grid, grid_cpu):
            raise ValueError("SageVLA D0 vision grid changed after CUDA warmup")
        return self.graph((pixels,))
