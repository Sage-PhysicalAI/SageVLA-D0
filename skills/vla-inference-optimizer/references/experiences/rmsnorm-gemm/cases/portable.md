# rmsnorm-gemm: portable case

Status: experimental. Implementation: `src/vla_inference/ops/backends/triton/linear.py:rms_norm_linear` (toolkit-root relative).
Provenance notice IDs: MIT-01; attribution is in the root third-party notices.

With `r=rsqrt(mean(X²)+eps)` and `W'=diag(gamma)W`, use `rms_norm_linear(X,W',bias)`. Prepare W' using `fold_rms_scale(W,gamma,offset=0)` or explicit `offset=1` for zero-centered norm parameters. Epsilon and gamma convention must match. Bias belongs after row scaling. The factor kernel reduces rows in FP32; GEMM applies factors in its FP32 epilogue. This removes the normalized activation buffer but uses two kernels. It is not a valid generic LayerNorm rewrite, and rounding differs from materializing BF16 RMSNorm. Test native output and the full denoising trajectory separately from the FP32 arithmetic oracle.

Validation: local references and tests are included; no model weights or service
run is bundled. See [implementation map](../../../source-map.md) for tests and
measurement entrypoints. Synthetic CPU/interpreter checks establish neither GPU
performance nor target-model equivalence. AE denoising, VLM, pure-model and full
service times remain unmeasured until a target adaptation supplies evidence.

Retain/reject: retain this implementation as an experimental reusable candidate;
select it for a deployment only after independent numerical checks, repeated
component timing, and integrated ablation. Record failure conditions in a related
variant instead of broadening this case's applicability.
