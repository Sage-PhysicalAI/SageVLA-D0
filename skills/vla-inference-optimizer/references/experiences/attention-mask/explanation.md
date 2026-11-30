# Use fixed-capacity attention with dynamic prefix length

The local softmax operates on logits[rows,N], with one device int32 scalar controlling logical prefix length. A key is allowed if col<valid_prefix or col>=prefix_capacity. Invalid columns get exactly zero; fully masked rows return zero instead of NaN or a uniform distribution. Length is clamped to the allocated prefix bounds. This corrects an important edge case in finite-negative masking recipes: equal finite negatives can give nonzero probability when every key is invalid. This is NOT a FlashAttention kernel and materializes scores; retain PyTorch SDPA or another proven attention engine for long sequences unless measured evidence favors this decomposition. Causal masks, per-example lengths and sliding windows need distinct variants.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
