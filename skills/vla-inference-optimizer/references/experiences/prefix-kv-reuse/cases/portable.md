# prefix-kv-reuse: portable case

Status: experimental. Implementation: `src/vla_inference/runtime/reuse.py:RequestKVCache` (toolkit-root relative).
Provenance notice IDs: MIT-01, APACHE-01; attribution is in the root third-party notices.

Compute the VLM prefix once per observation, then reuse each layer's K/V over all AE denoising steps. `RequestKVCache.begin(request_id)` clears old observations; `get_or_compute(key, compute_kv, request_id=...)` owns detached copies. Include layer, weights, RoPE positions and mask convention in the explicit key. Build caches before capture; captured reads need stable adapter-owned buffers. For a cross-attention DiT, separately prove that encoder features and K/V projections do not depend on time or action before extending this recipe. This is a candidate, not an assertion that all cross-attention implementations already hoist K/V. Removing final-prefix-layer Q/attention/MLP is legal only if the sole downstream outputs are that layer's K/V. Inspect residual consumers before pruning.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
