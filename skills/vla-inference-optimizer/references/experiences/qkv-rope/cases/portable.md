# qkv-rope: portable case

Status: experimental. Implementation: `src/vla_inference/ops/backends/triton/rope.py:qkv_rope` (toolkit-root relative).
Provenance notice IDs: MIT-01, APACHE-01; attribution is in the root third-party notices.

Run `qkv_rope(x,w,cos,sin,q_heads=8,kv_heads=1,head_dim=256)` for the common shared-K/V shape, or choose explicit grouped heads. Outputs are owned contiguous Q[M,Hq,D], K/V[M,Hkv,D]. Each tile computes a projection, rounds to input dtype, rotates Q/K in FP32 and writes directly to the separate outputs. The local GQA test covers Hq/Hkv=(4,1),(4,2),(2,2), D=32 and ragged M/K. For split-half checkpoints use `interleave_rope_weight` on Q and K separately and align all downstream consumers. Q/K normalization, bias or rotary scaling requires a distinct variant. Cache writes belong to adapter code with separate prefix/suffix lifetime rules.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
