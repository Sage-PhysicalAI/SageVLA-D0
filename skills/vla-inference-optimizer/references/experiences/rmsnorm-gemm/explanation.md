# RMSNorm and GEMM

For each row, r=rsqrt(mean(x*x)+epsilon). With fixed gamma and W,
Y=(x @ (diag(gamma) @ W))*r + bias in real arithmetic. Pi0 folds learned scale
into QKV/FFN weights; its decoder computes row factors separately and applies
them in a GEMM-related kernel. This is partial fusion, not necessarily one kernel.

Distinguish full normalization materialization, factor-only reduction, applying
factors inside GEMM, and applying a row factor to the accumulator. Their finite
precision and traffic differ. A single kernel may redundantly reduce a row for
every output tile and lose performance.

Test epsilon, zero/small/large inputs, gamma versus 1+scale, BF16 rounding, bias
and residual order, nonmultiple dimensions and dtype. LayerNorm subtracts the
mean and needs a different derivation. GEMM followed by norm may require a
cross-tile output reduction and is a separate experience. Do not reuse AE launch
parameters for VLM or assume one successful shape covers a whole module.
