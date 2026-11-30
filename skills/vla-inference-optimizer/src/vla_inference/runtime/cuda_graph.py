"""Single-device stateless tensor-callable graph adapter.

Stateful models must provide their own reset/cache wrapper and validate it. This
class neither owns model lifecycle nor establishes deployment acceptance.
"""

from .buffers import clone_output_tree, copy_static_inputs


class CudaGraphRunner:
    def __init__(self, fn, example_inputs, *, warmups=3):
        import torch

        if not example_inputs or type(warmups) is not int or warmups < 1:
            raise ValueError("nonempty tensor inputs and positive warmups are required")
        devices = {value.device for value in example_inputs.values()}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise ValueError("inputs must be on one CUDA device")
        self.fn = fn
        self.device = next(iter(devices))
        self.inputs = {name: value.clone() for name, value in example_inputs.items()}
        copy_static_inputs(self.inputs, example_inputs)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(self.device), torch.inference_mode():
            main = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                for _ in range(warmups):
                    fn(**self.inputs)
            main.wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = fn(**self.inputs)
            main.wait_stream(stream)

    def __call__(self, *, use_graph=True, **inputs):
        import torch

        with torch.cuda.device(self.device), torch.inference_mode():
            if not use_graph:
                return self.fn(**inputs)
            copy_static_inputs(self.inputs, inputs)
            self.graph.replay()
            return clone_output_tree(self.outputs)
