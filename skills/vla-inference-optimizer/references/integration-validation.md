# Validation and delivery

Use the package's numerical/timing helpers and docs/validation.md. Set per-output
tolerances and task-sensitive checks before optimization. Compare independent
references, intermediates where needed, complete denoising trajectories and
final physical actions; include force outputs where present. NaN, Inf, stale
cache, shape broadcasting and silent backend fallback are failures.

At each a/b/c/d/e checkpoint save Vision, VLM, each AE forward, AE total across
the fixed denoising schedule, pure model, and full service samples with explicit boundaries. Save partition
profiles immediately before c and d. Profiling instrumentation and acceptance
timing may be separate runs with identical config: instrumentation can perturb
execution, especially graphs and multi-stream overlap.

Independent ablation means comparing one change to the same frozen stage input;
incremental ablation means adding changes to a retained combination. Both are
required. Check fresh-process and normal-service selection; in-process monkey
patches and warmed graph replay alone do not establish deployment readiness.

Deliver architecture.md, operators.yaml, provenance/environment/config/input
references, results.json, candidates.yaml, profiles, numerical reports and final
config/rollback instructions. Use check_report.py as a structural completeness
check, then inspect the referenced real evidence. It cannot establish honesty,
scientific validity, model task success or deployment readiness by itself.

If any required measurement or acceptance condition is unavailable, report its
status and reason and keep the affected stage pending. Do not claim stage b
adaptation complete solely from model replay or mark e complete with no service.
