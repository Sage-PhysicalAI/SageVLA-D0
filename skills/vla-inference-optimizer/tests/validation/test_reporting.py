from copy import deepcopy

from vla_inference.validation.reporting import (
    GATES, TIMINGS, candidate_errors, report_errors, stage_errors,
)


def synthetic_stage(stage):
    """Synthetic unit-test values are not project performance evidence."""
    return {"status": "complete", "baseline_ref": "frozen-baseline",
            "gates": {key: {"passed": True, "evidence": "unit-fixture"} for key in GATES[stage]},
            "timings": {key: {"boundary": "unit-boundary", "method": "unit-clock",
                              "samples_ms": [1, 2, 3]} for key in TIMINGS},
            "numerics": {"passed": True, "evidence": "unit-fixture"},
            "changes": ["static_buffers", "capture_replay"]}


def test_service_and_prior_stages_cannot_be_omitted():
    stage = synthetic_stage("b")
    assert not stage_errors("b", stage)
    del stage["timings"]["service"]
    assert any("service" in error for error in stage_errors("b", stage))
    errors = report_errors({"stages": {"b": synthetic_stage("b")}}, "b")
    assert any("stage a" in error for error in errors)


def test_graph_stage_rejects_operator_and_cache_optimizations():
    for change in ("operator_fusion", "weight_packing", "cross_step_reuse", "precision"):
        stage = synthetic_stage("b")
        stage["changes"].append(change)
        assert any("plumbing" in error for error in stage_errors("b", stage))


def synthetic_candidate():
    return {"id": "unit-candidate", "stage": "d", "component": "ae", "operator": "gemm",
            "conditions": {"dtype": "float32"}, "shapes": {"M": 50}, "backend": "triton",
            "origin": "matched_variant", "parent_variant": "unit-parent",
            "decision": "retained", "reason": "unit-fixture",
            "experience_search": {"pattern": "gemm"},
            "numerics": {"passed": True, "evidence": "unit-numerics"},
            "performance": {"scope": "model", "boundary": "unit-boundary",
                            "evidence": "unit-timing", "min_gain_fraction": 0.05, "repeats": [
                {"baseline_ms": [10, 10], "candidate_ms": [9, 9]},
                {"baseline_ms": [10, 10], "candidate_ms": [9, 9]}]},
            "implementation_ref": "unit-code", "experience_ref": "unit-experience", "case_ref": "unit-case"}


def test_retained_candidates_require_repeated_gain_and_library_links():
    candidate = synthetic_candidate()
    assert not candidate_errors(candidate)
    regression = deepcopy(candidate)
    regression["performance"]["repeats"][1]["candidate_ms"] = [11, 11]
    assert any("threshold" in error for error in candidate_errors(regression))
    del candidate["case_ref"]
    assert any("case_ref" in error for error in candidate_errors(candidate))


def test_failed_match_requires_diagnosis_and_followup():
    candidate = synthetic_candidate()
    candidate["decision"] = "rejected"
    assert any("mismatch" in error for error in candidate_errors(candidate))
    candidate.update(mismatch_analysis={"M": "short sequence"}, followup="unit-child-variant")
    assert not candidate_errors(candidate)
