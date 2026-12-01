# Fuse rounded residual addition and normalization

The local fused path produces both rounded S=(X+residual).to(input_dtype) and Norm(S). This preserves the rounding boundary of a materialized residual addition while eliminating an extra launch/read. The sum is an observable output for the residual stream, so do not silently drop it. Gamma is literal multiplicative weight; LayerNorm has centered variance and optional beta. Outputs cannot alias each other or any input. Pre-norm and post-norm residual topologies require separate call-site analysis. `normalize(...,residual=r,out=y,residual_out=s)` accepts preallocated buffers for graph use.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
