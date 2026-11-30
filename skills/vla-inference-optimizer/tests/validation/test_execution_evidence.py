import pytest

from vla_inference.validation.reporting import execution_errors, TIMINGS_V2


def fixture():
    return {"timings": {k: {"boundary": "fixture", "method": "fixture", "samples_ms": [45, 46]}
                        for k in TIMINGS_V2},
        "evidence_files": [{"path": "fixture", "sha256": "fixture"}],
        "execution": {"plan_id": "fixture", "source_fingerprint": "fixture",
            "runtime_evidence": "fixture", "fallback_evidence": "fixture", "partitions": {
                p: {"scope": "whole", "graphs": 1, "replays": 2} for p in ("vision", "vlm", "ae")}}}


def test_many_small_graphs_are_not_whole_loop_evidence():
    record = fixture()
    assert not execution_errors("b", record)
    record["execution"]["partitions"]["ae"] = {"scope": "partial", "graphs": 151,
        "replays": 100, "reason": "MLP only"}
    errors = execution_errors("b", record)
    assert any("whole-loop capture attempt" in e for e in errors)
    assert any("cross-stage followup" in e for e in errors)


def test_target_claim_must_match_measurements_and_pending_work_is_explicit():
    record = fixture()
    record["optimization_outcome"] = {"status": "target_met", "targets_ms": {"ae_denoise": 30}}
    assert any("not met" in e for e in execution_errors("e", record))
    record["optimization_outcome"] = {"status": "partial", "remaining_bottlenecks": ["launch"],
                                      "stop_reason": "capture needs a model-specific cache adapter"}
    assert not execution_errors("e", record)


def test_silent_fallback_invalidates_performance_acceptance():
    record = fixture()
    record["execution"]["unexpected_fallbacks"] = 1
    assert any("unexpected" in e for e in execution_errors("d", record))


@pytest.mark.parametrize("invalid", [None, "1", True, float("nan"), float("inf"), -1])
def test_whole_graph_evidence_requires_observed_integer_counts(invalid):
    record = fixture()
    record["execution"]["partitions"]["ae"]["replays"] = invalid
    assert any("observed graphs and replays" in e for e in execution_errors("b", record))


@pytest.mark.parametrize("invalid", [None, "30", True, float("nan"), float("inf"), 0, -30])
def test_invalid_latency_targets_cannot_pass(invalid):
    record = fixture()
    record["optimization_outcome"] = {"status": "target_met", "targets_ms": {"model": invalid}}
    assert any("invalid target evidence" in e for e in execution_errors("e", record))
