# fixed-time-conditioning: portable case

Status: experimental. Implementation: `src/vla_inference/runtime/reuse.py:ConditioningTable` (toolkit-root relative).
Provenance notice IDs: MIT-01, APACHE-01; attribution is in the root third-party notices.

For ten fixed denoising times, construct a `ConditioningKey` and `ConditioningTable(key, compute_time_and_style)` before graph capture. `compute` can include both the time MLP and each layer's adaptive norm scale/shift/gate; storing only sinusoidal embeddings leaves those MLPs in the hot loop. Never cache noise/action-dependent branches. A changed schedule, weight revision, dtype or conditioning variant requires rebuilding and recapturing. The local CPU example proves only a mathematical invariant; `tests/runtime/test_reuse.py` checks key invalidation. Measure memory and amortized setup cost as well as AE total latency.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
