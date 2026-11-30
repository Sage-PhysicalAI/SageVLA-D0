# packed-gated-mlp: portable case

Status: experimental. Implementation: `src/vla_inference/ops/backends/triton/gated_mlp.py:packed_gate_up` (toolkit-root relative).
Provenance notice IDs: MIT-01; attribution is in the root third-party notices.

`pack_gate_up(Wg,Wu)` returns [K,2N] with adjacent gate/up columns. `packed_gate_up(X,packed,activation='gelu_tanh')` computes the two projections, activation and multiply in one launch. Select `activation='silu'` only when it matches the target. This implementation excludes biases and the down projection. The source cases use both a packed GELU family and a separate-weight SiLU family with native [N,K] weights; this toolkit normalizes the public convention to [K,N] and preserves activation as an explicit choice. Compare interleaved packing against separate projections, account for packing memory/setup, and revalidate AE and VLM independently.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
