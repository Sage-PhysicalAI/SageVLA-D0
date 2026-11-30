import pytest


def test_external_events_record_real_replayed_work():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from vla_inference.validation.graph_events import record_external
    from vla_inference.runtime.stateful_graph import capture_callable
    x = torch.randn((512, 512), device="cuda")
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    start.record()
    end.record()
    torch.cuda.synchronize()
    def compute():
        record_external(start)
        output = x @ x
        record_external(end)
        return output
    graph, output, _ = capture_callable(compute)
    graph.replay()
    end.synchronize()
    assert start.elapsed_time(end) > 0
    torch.testing.assert_close(output, x @ x)
    x.zero_()
    graph.replay()
    end.synchronize()
    assert start.elapsed_time(end) > 0
    assert output.count_nonzero() == 0
