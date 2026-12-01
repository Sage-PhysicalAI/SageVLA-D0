from vla_inference.runtime.stateful_graph import GraphPool, GraphRevision, SerialGraphLease
import pytest


def test_capacity_replacement_invalidation_and_failure_accounting():
    pool = GraphPool(GraphRevision("weights-a", "capture"), 1)
    pool["377"] = object()
    pool["377"] = object()
    with pytest.raises(ValueError, match="capacity"):
        pool["383"] = object()
    pool.fallback("capacity")
    assert pool.fallbacks == {"capacity": 1}
    pool.invalidate(GraphRevision("weights-b", "capture"))
    assert not pool and pool.revision.model == "weights-b"
    pool["383"] = object()


def test_serial_lease_rejects_reentry_and_recovers_after_failure():
    lease = SerialGraphLease()
    with pytest.raises(ValueError):
        with lease:
            with pytest.raises(RuntimeError, match="serial"):
                with lease:
                    pass
            raise ValueError("fixture")
    with lease:
        pass


def test_mapping_helpers_cannot_bypass_the_pool_capacity():
    pool = GraphPool(GraphRevision("fixture", "capture"), 1)
    pool.update({"a": object()})
    for add in (lambda: pool.setdefault("b", object()), lambda: pool.update({"b": object()})):
        with pytest.raises(ValueError, match="capacity"):
            add()
    assert set(pool) == {"a"}


def test_actual_state_reset_before_warmup_capture_and_replay():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from vla_inference.runtime.stateful_graph import capture_callable
    x = torch.ones(8, device="cuda")
    state = torch.zeros_like(x)

    def compute():
        state.add_(x)
        return state * 2

    graph, output, costs = capture_callable(compute, reset=lambda: state.zero_())
    state.zero_()
    x.fill_(3)
    graph.replay()
    first = output.clone()
    state.zero_()
    x.fill_(4)
    graph.replay()
    assert torch.equal(first, torch.full_like(first, 6))
    assert torch.equal(output, torch.full_like(output, 8))
    assert costs["warmups"] == 3
