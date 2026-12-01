# graph-static-buffers: portable case

Status: experimental. Implementation: `src/vla_inference/runtime/cuda_graph.py:CudaGraphRunner` (toolkit-root relative).
Provenance notice IDs: MIT-01, APACHE-01; attribution is in the root third-party notices.

Use `CudaGraphRunner(fn, example_inputs)` for a stateless tensor callable. Capture the complete unchanged model when safe; keep state reset outside this helper when necessary. For each prompt/image/action shape bucket, recapture a separate graph. Test new input values, output survival after a later replay, and `use_graph=False`. Padded logical lengths may vary through device masks only if the native path already has identical padding/mask semantics. Full model loading and service integration remain adapter responsibilities.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
