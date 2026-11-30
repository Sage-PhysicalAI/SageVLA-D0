# Sensitive precision islands

Some adaptive-normalization paths produce large query magnitudes. A model may
already preserve selected AE blocks, style MLPs or attention in FP32. Replacing
them with BF16 fused kernels bypasses that precision policy even when checkpoint
storage is BF16. Inspect the actual forward/autocast path and preserve it in
stages a/b; do not infer compute dtype from parameter dtype.

Use the local `math_attention_fp32` to diagnose attention errors with explicit
MATH SDPA and autocast disabled. Casting inputs alone does not force a math
backend. Keep FP32 output until a documented cast boundary. Mask origin, Q/K
normalization, RoPE and cache contracts still apply.

A native attention precision failure requires diagnosis and a protected variant,
not an automatic tolerance increase. Target-approved precision changes belong
in stage d and need numerical and latency evidence. Full FP32 can be slower and
materializes scores; retain it for a demonstrated requirement, then optimize
other hotspots or investigate a separately validated mixed-precision variant.

See [portable case](cases/portable.md) for local evidence and shape examples.
