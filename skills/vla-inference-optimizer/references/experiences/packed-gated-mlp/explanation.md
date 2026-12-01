# Packed gate/up MLP

Interleaving gate/up channels permits one tiled projection to produce paired
accumulators and fuse activation/multiplication. Down projection and residual
fusion may need a different layout, especially for short AE sequences.

The source uses a tanh-style GELU approximation expressed through sigmoid.
A SiLU model must preserve SiLU. Record activation, dimensions, padding, packed
weight order, invalidation, initial packing time, resident memory and all casts.
Benchmark AE and VLM separately. Extra register pressure and packing can erase
a kernel win. Compare standalone branches, fused output and complete MLP/model.
