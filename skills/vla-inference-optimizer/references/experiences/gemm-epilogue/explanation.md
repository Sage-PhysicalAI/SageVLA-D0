# Fuse GEMM bias activation adaptive gate and residual

The exact contract is Y=activation((X@W)*row_scale+bias)*gate+residual with FP32 accumulation/epilogue and one final cast. This covers vision FFN up+bias+GELU and adaptive AE output projection+gate+residual without temporary activations. `row_scale` is optional FP32 [M], distinct from feature gate. Bias participates in activation/gating; residual does not. A target that rounds GEMM before adding bias or gate can differ numerically. The source families include both Triton epilogues and a cuBLASLt bias epilogue; this package supplies the portable Triton variant, not a hidden C++ extension. Use the target's native vendor GEMM as the performance baseline.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
