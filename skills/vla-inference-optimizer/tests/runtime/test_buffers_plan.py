import pytest
import torch

from vla_inference.runtime.buffers import clone_output_tree, copy_static_inputs
from vla_inference.runtime.cuda_graph import CudaGraphRunner
from vla_inference.runtime.plan import StagePlan


def test_retained_output_survives_next_update_and_shapes_are_guarded():
    output = {"actions": torch.tensor([1.0])}
    owned = clone_output_tree(output)
    output["actions"].fill_(2)
    assert owned["actions"].item() == 1
    buffers = {"x": torch.zeros(2)}
    copy_static_inputs(buffers, {"x": torch.ones(2)})
    assert buffers["x"].sum() == 2
    with pytest.raises(ValueError, match="guard"):
        copy_static_inputs(buffers, {"x": torch.ones(3)})
    assert buffers["x"].sum() == 2


def test_graph_plans_reject_fusion_and_cuda_runner_rejects_cpu():
    with pytest.raises(ValueError, match="plumbing"):
        StagePlan("b", ("operator_fusion",), "native")
    with pytest.raises(ValueError, match="CUDA"):
        CudaGraphRunner(lambda x: x, {"x": torch.ones(2)})
