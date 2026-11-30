"""Evidence gates reject incomplete stages and unsupported acceptance claims."""

import math

from .timing import summarize

STAGES = ("a", "b", "c", "d", "e")
TIMINGS = ("ae_denoise", "vlm", "model", "service")
TIMINGS_V2 = ("vision", "vlm", "ae_forward", "ae_denoise", "model", "service")
GATES = {
    "a": ("source_review_complete", "operator_inventory_complete", "provenance_frozen",
          "native_reproduced", "boundaries_defined", "full_chain_profiled"),
    "b": ("deployment_smoke_passed", "output_ownership_checked", "fallback_tested"),
    "c": ("partition_profiled", "experience_search_complete", "operator_coverage_complete",
          "independent_ablations_complete"),
    "d": ("partition_profiled", "experience_search_complete", "operator_coverage_complete",
          "all_modules_reviewed", "hotspots_validated", "independent_ablations_complete"),
    "e": ("incremental_ablations_complete", "service_regression_passed",
          "fresh_process_reproduced", "final_config_saved", "fallback_tested"),
}
GRAPH_CHANGES = {"static_buffers", "shape_management", "warmup", "capture_replay",
                 "output_ownership", "original_path_switch", "instrumentation"}


def stage_errors(stage, record):
    if stage not in STAGES:
        raise ValueError(f"unknown stage: {stage}")
    errors = []
    if record.get("status") != "complete":
        errors.append("stage is not complete")
    for key in GATES[stage]:
        gate = record.get("gates", {}).get(key, {})
        if gate.get("passed") is not True or not gate.get("evidence"):
            errors.append(f"gate {key} needs a pass and evidence reference")
    for name in TIMINGS:
        measurement = record.get("timings", {}).get(name, {})
        if not measurement.get("boundary") or not measurement.get("method"):
            errors.append(f"{name}: timing boundary and method are required")
        try:
            summarize(measurement.get("samples_ms", []))
        except (ValueError, TypeError):
            errors.append(f"{name}: finite positive measured samples are required")
    if stage != "a":
        numerical = record.get("numerics", {})
        if numerical.get("passed") is not True or not numerical.get("evidence"):
            errors.append("numerical acceptance and evidence are required")
        if not record.get("baseline_ref"):
            errors.append("baseline_ref is required")
    if stage == "b":
        changes = record.get("changes", [])
        if not changes or set(changes) - GRAPH_CHANGES:
            errors.append("stage b permits only CUDA Graph adaptation plumbing")
    return errors


def candidate_errors(candidate):
    errors = []
    for key in ("id", "stage", "component", "operator", "conditions", "shapes",
                "backend", "origin", "decision", "reason", "experience_search"):
        if not candidate.get(key):
            errors.append(f"candidate requires {key}")
    if candidate.get("stage") not in ("c", "d"):
        errors.append("optimization candidates belong to stage c or d")
    if candidate.get("origin") not in ("matched_variant", "new"):
        errors.append("candidate origin must be matched_variant or new")
    if candidate.get("origin") == "matched_variant" and not candidate.get("parent_variant"):
        errors.append("matched candidate requires its parent_variant")
    if candidate.get("decision") not in ("retained", "rejected", "deferred"):
        errors.append("decision must be retained, rejected or deferred")
    if candidate.get("decision") == "retained":
        numerical = candidate.get("numerics", {})
        if numerical.get("passed") is not True or not numerical.get("evidence"):
            errors.append("retained candidate needs passed numerical evidence")
        performance = candidate.get("performance", {})
        for key in ("scope", "boundary", "evidence"):
            if not performance.get(key):
                errors.append(f"candidate performance requires {key}")
        repeats = performance.get("repeats", [])
        minimum = performance.get("min_gain_fraction")
        if not isinstance(minimum, (int, float)) or not 0 <= minimum < 1:
            errors.append("retained candidate needs a declared gain threshold")
        if len(repeats) < 2:
            errors.append("stable benefit requires at least two measured repeats")
        for repeat in repeats:
            try:
                before = summarize(repeat["baseline_ms"])["p50_ms"]
                after = summarize(repeat["candidate_ms"])["p50_ms"]
                gain = (before - after) / before
                if not gain > 0 or (isinstance(minimum, (int, float)) and gain < minimum):
                    errors.append("candidate repeat fails declared gain threshold")
            except (KeyError, ValueError, TypeError):
                errors.append("candidate repeat lacks valid baseline/candidate samples")
        for key in ("implementation_ref", "experience_ref", "case_ref"):
            if not candidate.get(key):
                errors.append(f"retained candidate requires {key}")
    if candidate.get("origin") == "matched_variant" and candidate.get("decision") == "rejected":
        if not candidate.get("mismatch_analysis") or not candidate.get("followup"):
            errors.append("rejected matched experience needs mismatch analysis and followup")
    return errors


def report_errors(report, stage, candidates=()):
    errors = stage_errors(stage, report.get("stages", {}).get(stage, {}))
    for earlier in STAGES[:STAGES.index(stage)]:
        errors.extend(f"stage {earlier}: {error}" for error in stage_errors(
            earlier, report.get("stages", {}).get(earlier, {})))
    for candidate in candidates:
        if candidate.get("stage") in STAGES[:STAGES.index(stage) + 1]:
            errors.extend(f"{candidate.get('id', '?')}: {error}"
                          for error in candidate_errors(candidate))
    if report.get("schema_version", 1) >= 2:
        for checked in STAGES[:STAGES.index(stage) + 1]:
            errors.extend(f"stage {checked}: {error}" for error in execution_errors(
                checked, report.get("stages", {}).get(checked, {})))
    return errors


def execution_errors(stage, record):
    """Version-2 evidence requirements, independent of legacy report acceptance.

    This checks observable runtime facts and explicit unresolved work. The CLI
    additionally verifies artifact identities; neither proves search optimality.
    """
    errors = []
    for name in TIMINGS_V2:
        measurement = record.get("timings", {}).get(name, {})
        if not measurement.get("method") or not measurement.get("boundary"):
            errors.append(f"{name}: boundary and method required")
        try:
            summarize(measurement.get("samples_ms", []))
        except (TypeError, ValueError):
            errors.append(f"{name}: actual samples required")
    if not record.get("evidence_files"):
        errors.append("hashed evidence_files are required")
    if stage in ("a", "c", "d"):
        profile = record.get("bottleneck_profile", {})
        if profile.get("classification") not in ("launch", "compute", "memory", "transfer", "mixed"):
            errors.append("measured bottleneck classification is required")
        for key in ("evidence", "boundary", "overlap_policy", "critical_path"):
            if not profile.get(key):
                errors.append(f"bottleneck_profile requires {key}")
        if type(profile.get("kernel_count")) is not int or profile.get("kernel_count", -1) < 0:
            errors.append("observed kernel_count is required")
    if stage == "a":
        backends = record.get("existing_backends", [])
        if not backends or not any(b.get("role") == "native_reference" for b in backends):
            errors.append("native reference backend record required")
        if not any(b.get("role") == "strongest_relevant" and b.get("evidence") for b in backends):
            errors.append("strongest relevant backend needs measured evidence or explicit unavailability evidence")
    if stage != "a":
        execution = record.get("execution", {})
        for key in ("plan_id", "source_fingerprint", "runtime_evidence", "fallback_evidence"):
            if not execution.get(key):
                errors.append(f"execution requires {key}")
        for partition in ("vision", "vlm", "ae"):
            coverage = execution.get("partitions", {}).get(partition, {})
            if coverage.get("scope") not in ("whole", "partial", "native"):
                errors.append(f"{partition}: explicit graph scope required")
            if coverage.get("scope") != "whole" and not coverage.get("reason"):
                errors.append(f"{partition}: uncaptured scope needs a reason")
            if coverage.get("scope") == "whole":
                if any(type(coverage.get(key)) is not int or coverage[key] < 1 for key in ("graphs", "replays")):
                    errors.append(f"{partition}: claimed whole graph needs observed graphs and replays")
            if partition == "ae" and coverage.get("scope") != "whole":
                if coverage.get("capture_attempted") is not True or not coverage.get("attempt_evidence"):
                    errors.append("partial AE requires whole-loop capture attempt evidence")
                if not coverage.get("followup"):
                    errors.append("partial AE requires a cross-stage followup")
        if execution.get("unexpected_fallbacks", 0) != 0:
            errors.append("unexpected native fallback invalidates accelerated measurements")
    if stage == "e":
        outcome = record.get("optimization_outcome", {})
        if outcome.get("status") not in ("target_met", "target_unmet", "partial"):
            errors.append("optimization outcome must be distinct from integration completion")
        if outcome.get("status") == "target_met":
            targets = outcome.get("targets_ms", {})
            if not targets:
                errors.append("target_met requires declared targets")
            for name, limit in targets.items():
                try:
                    if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                        raise ValueError("finite positive timing target required")
                    if summarize(record["timings"][name]["samples_ms"])["p50_ms"] > limit:
                        errors.append(f"{name}: claimed target is not met")
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{name}: invalid target evidence")
        elif not outcome.get("remaining_bottlenecks") or not outcome.get("stop_reason"):
            errors.append("unmet/partial optimization requires remaining bottlenecks and a stop reason")
    return errors
