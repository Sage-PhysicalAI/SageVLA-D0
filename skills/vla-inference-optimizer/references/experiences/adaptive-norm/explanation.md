# Fuse adaptive RMSNorm or LayerNorm with scale and shift

Compute norm(X)*(1+scale)+shift in one pass over a row, with FP32 statistics and affine arithmetic. The public `normalize` wrapper accepts `kind='rms'` or `'layer'`; choose epsilon explicitly. Shared styles and rowwise styles have different dependencies. A denoising step with action-prefix conditioning can have one time value per action token: broadcasting one shared style is numerically wrong even when shapes appear compatible. Gate is not part of this norm output: retain its [K] or [M,K] values for the residual GEMM epilogue. Precompute time-only style projections in stage c only after proving invariance. Adaptive gamma/shift must not be folded into a globally fixed GEMM weight if they change with time, observation or token.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
