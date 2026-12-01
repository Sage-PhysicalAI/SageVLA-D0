# shape-aware-gemm: portable case

Status: experimental. Implementation: `src/vla_inference/ops/backends/triton/linear.py:linear` (toolkit-root relative).
Provenance notice IDs: MIT-01; attribution is in the root third-party notices.

Compare AE short-row down projection [64,4096]@[4096,1024] against VLM prefix down projection [512 or 768,16384]@[16384,2048]. These are different component/cache scopes, not interchangeable tuning results. The original short-row seed uses tile (16,32,256), warps=4, stages=4; the prefix seed uses (64,64,64), warps=4, stages=3. These remain unmeasured tuning seeds. The local `linear(...,tile=...,num_warps=...,num_stages=...)` exposes explicit choices and bounds tails. Do not infer that a seed is fast on another GPU or sequence length. Compare grouped scheduling, ordinary GEMM and Split-K independently, then measure the selected component and complete model.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
