# Component-specific GEMM choices

The optimized Pi0 path uses different blocks for short AE down projections and
longer VLM prefix down projections. These are sibling variants in one family,
not one implementation selected solely from the name linear or MLP.

In the source's empty-prompt 2/3-view Pi0 case, AE has 64 rows (63 actions plus
one state row), while VLM has 512/768 prefix rows. Its AE down projection uses
M/N/K blocks 16/32/256; VLM uses 64/64/64. Grouped tile scheduling and residual
accumulation belong to each implementation's contract. Other source vision
matrices also use Split-K, whose partial-buffer and reduction cost must count.

For a target failure compare occupancy, launch work, memory reuse, register
pressure and packing overhead. Explore a child variant for new shapes, dtype,
hardware or component. A Pi05 gated residual down projection has additional
semantics and cannot silently reuse the ungated Pi0 implementation. Run repeated
numerical and timing validation separately for every AE/VLM shape family.
