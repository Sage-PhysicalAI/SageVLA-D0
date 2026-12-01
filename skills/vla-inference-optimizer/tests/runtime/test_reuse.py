import pytest
import torch

from vla_inference.runtime.reuse import ConditioningKey, ConditioningTable, RequestKVCache


def test_conditioning_invalidates_when_schedule_or_weights_change():
    key = ConditioningKey("w1", (1., .5), "float32", "cpu", "shared-time")
    calls = []

    def compute(t):
        calls.append(t)
        return torch.tensor([t])

    table = ConditioningTable(key, compute)
    torch.testing.assert_close(table.get(1, key=key), torch.tensor([.5]))
    assert calls == [1., .5]
    with pytest.raises(ValueError, match="conditioning changed"):
        table.get(0, key=ConditioningKey("w2", (1., .5), "float32", "cpu", "shared-time"))


def test_kv_cache_is_request_scoped_and_owns_storage():
    cache = RequestKVCache()
    k, v = torch.ones(2, 3), torch.zeros(2, 3)
    calls = []

    def compute():
        calls.append(1)
        return k, v

    cache.begin("frame1")
    first = cache.get_or_compute((0, "positions", "mask"), compute, request_id="frame1")
    cache.get_or_compute((0, "positions", "mask"), compute, request_id="frame1")
    k.zero_()
    assert first[0].eq(1).all() and len(calls) == 1
    cache.begin("frame2")
    second = cache.get_or_compute((0, "positions", "mask"), compute, request_id="frame2")
    assert second[0].eq(0).all() and len(calls) == 2
    with pytest.raises(ValueError, match="request"):
        cache.get_or_compute((0,), compute, request_id="frame1")
