# Short native-chunk DeltaNet

For a two-chunk AE suffix, prove which initial/final state values are read.
If initial state is zero and final state is not consumed, skip the corresponding
matrix products/update while retaining native chunk64, casts and update order.
For Revo2 the candidate T is100/110, H/HV16 and K/V128, BV32, warps2.
The guarded capture adapter delegates all other FLA launch conditions to native.

Related projection/layout candidates share input reads for two independent
projections, round each projection to BF16, and preserve softplus/sigmoid types.
Split/L2/layout fusion must match the actual selected FLA normalization plan.
Changing chunk size or replacing gate/scan equations has separate numerical
risks; a failure of those variants does not reject the guarded native-chunk case.

Implementation is local under src/vla_inference/ops/recipes/revo2.
Historical model evidence is archived; this candidate needs fresh integration acceptance.
