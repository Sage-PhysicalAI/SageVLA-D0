# Fuse NHWC patch gathering projection bias and position

Gather nonoverlapping image patches directly inside GEMM, then add projection bias and per-patch position in the FP32 epilogue. Avoids a materialized patch matrix and separate position-add launch. Convert a Conv2d weight[N,C,P,P] using permute(2,3,1,0).reshape(P*P*C,N); a plain flatten has the wrong channel order. Images must already have exactly the native resize/normalization applied. This variant has no padding, class token, interpolation or overlapping stride. Batch can represent multiple camera views only if native camera ordering agrees. Position addition after an intermediate BF16 cast is a different numerical boundary.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
