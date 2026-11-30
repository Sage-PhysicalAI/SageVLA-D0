# Increase short-row GEMM parallelism with FP32 Split-K

Split the K tiles across independent programs when M/N do not provide enough parallel work. Each partial accumulates in FP32; a second kernel sums partials and applies bias, gate, residual and activation once. Scratch memory and merge traffic can dominate for long-prefix or wide-output matrices. Explicit `workspace` avoids allocation during replay. This local variant intentionally improves partial precision relative to source cases that stored BF16 partials, so it is a separate candidate with independent error and performance validation. Never use atomics into uncleared output or apply residual/bias once per split.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
