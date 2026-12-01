# Protected attention: standalone numerical case

Implementation: `src/vla_inference/ops/reference/attention.py:math_attention_fp32`.
Provenance: APACHE-01; status experimental.

Local tests use Q[1,4,7,16] scaled by 1000 and K/V[1,2,9,16], with identical
BF16-representable input values promoted to FP32 and FP64. Boolean and additive
masks exclude the final two keys. FP32 math is checked against double precision,
including ambient BF16 autocast. A separate causal fixture compares full
attention with a cached suffix using an explicit offset mask. These CPU checks
are not a model accuracy guarantee.

Test: `tests/ops/test_attention_precision.py`. No model module, checkpoint or
attention adapter is required. The helper preserves SDPA's [B,H,L,D] layout and
returns FP32 rather than silently casting back to BF16.

Decision: retain as an opt-in reference/protection path. It has no speed claim.
For a real failed match, log native compute dtype, failing block/step, logit
range, max/mean error, cast boundaries, masks and cache differences; create a
related fast variant only after the full trajectory and four stage latencies
are accepted. Do not assume that all layers or both AE and VLM need FP32.
