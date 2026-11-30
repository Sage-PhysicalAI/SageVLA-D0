# stream-pipeline: portable case

Status: experimental. Implementation: `src/vla_inference/runtime/streams.py:run_independent` (toolkit-root relative).
Provenance notice IDs: MIT-01; attribution is in the root third-party notices.

The local `run_independent([vision_branch, action_prepare],device='cuda:0')` waits for caller inputs, launches independent side streams, then joins the caller stream before outputs are consumed. Keep inputs alive through the join; branches must own distinct outputs. It creates streams per call and is an experimental scheduling example, so its overhead may erase overlap gains. Persistent graph streams and a layerwise prefix-K/V-ready event pipeline require a model-specific plan. PDL additionally requires verified GPU/compiler support and is not shipped as a portable implementation. Profile overlap and contention; do not sum branch elapsed times as if sequential.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
