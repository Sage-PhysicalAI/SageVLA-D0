# Revo2 experience retained for new adaptation

These are candidate conditions and diagnosed failure modes. Historical complete
implementations and measurements have been archived. No combination is selected
here, and no current model or service acceptance is implied.

## Native execution and capture

Revo2 may import checkpoint-matched source outside the model checkout. Inspect
module.__file__, the real deployment wrapper and Torch/Transformers/FLA code.
The studied workload used serial batch1, three views, horizon50 and ten Euler
steps. Its BF16 intermediates coexist with FP32 noise/Euler/output and FP64 time
basis. Keep those boundaries. AE suffix100/110 and VLM prefixes358/365/377/383
are historical candidate shapes; discover the current input range anew.

For launch-bound AE, attempt the whole unchanged loop before settling for small
MLP/norm graphs. Native host-literal tensor factories may need owned static
literal storage and equivalent per-step clones. Preserve per-step conditions,
masks and cache copies in stage b. Do not move work out of the loop and label it
Graph-only plumbing. Prove specialized loop control against all Euler states.

Vision can convert CUDA image_grid_thw to a Python list during position
interpolation. VLM prefill can branch on a CUDA cache-position scalar. Inspect
the actual branch and input domain before specializing it. Grid-specific
position/RoPE metadata and extra cache organization are stage-c candidates.
Keep dynamic images, embeddings, tokens, masks, positions and noise refreshed.
Use bounded shape pools, revision invalidation, serial ownership and owned public
outputs; test A/B/A replay, shape transitions, errors and native restoration.

## Cache and structural candidates

The native prefix is already computed once. Removing AE cache deepcopy is a
different proposal from reusing prefix computation. Inspect object and tensor
writes: attention may concatenate new KV while multi-token DeltaNet overwrites
conv/recurrent state. Copying containers is safe only if shared prefix tensors
remain immutable. Do not extend that conclusion to single-token decoding,
cache-producing calls or other FLA paths.

Cache containers, static attention buffers, conditioning and masks can be coupled.
Declare a coupled candidate as a group unless individual controls are valid.
Other proposals include fixed-step time tables, rotary preparation, GDN
constants, unused AE state elimination and final-prefix KV-only output. Each
needs independent/removal checks after capture; mathematical invariance does not
guarantee measurable benefit. A no-op self-copy may already be optimized away.

Condition tokens at the input do not prove that all deeper condition activations
are invariant: attention and matrix shape can change their computation. Full
versus sliced MLP may choose different GEMM paths. Inspect dependencies and all
ten trajectories before caching condition MLP outputs.

## Operator candidates and contracts

Retained code is under `src/vla_inference/ops/recipes/revo2/`. Its narrow dispatch
conditions are deliberate; moving the files did not validate new platforms or
shapes. Use the explicit registry and separate AE/VLM cases. Short-GDN exposes a
low-level kernel; implement and test a guarded wrapper before model integration.

| Candidate | Conditions to check and failure modes |
|---|---|
| RMSNorm / residual norm | Native four-accumulator reduction order, epsilon and 1+weight convention; residual must round before statistics. Generic reductions/factor reassociation can differ. |
| Q/K norm + partial RoPE | Actual sliced strides, D256/R64 and Q/K head counts; round the two BF16 products before their sum, without FMA. Vision RoPE uses a different FP32-product contract. |
| Dual AE MLP | Independent rounded gate/up GEMMs and rounded SiLU; candidate M100/110, K1024, N3072. Packed GEMM changes can alter numerical paths. VLM needs its own test. |
| GDN a/b projection and gates | Candidate input K1024 and projection N16; preserve separate BF16 projection casts and softplus/sigmoid/A/dt operations. Packed projections or generic fused gate paths may disagree. |
| GDN split/L2/layout | Match the current native L2 launch plan; BT8/warps4 and BT8/warps2 are distinct variants. Do not retune the native oracle to match. |
| Short GDN chunk-H | Historical T100/110, heads16, K/V128, chunk64, BV32. Skip zero-initial-state products or final updates only after proving their state is unconsumed. VLM/recurrent decode are excluded. |
| Force down projection | Candidate M110/K3072/N1024, tile16/64/64, one owned transposed BF16 weight copy; packing/invalidation costs count. Base has a different numerical/performance case. |
| Attention gate/layout | Fuse transpose, sigmoid and gate only with matching rounding; preserve original QK/softmax/AV unless separately validated. |

Changing GDN chunk size, fusing scan/gates, substituting SDPA/softmax, folding
Euler or moving precision casts can change outputs. A failed variant is evidence
about that variant, not the entire family. Explore related native-order variants
when profiling justifies them. Vision LayerNorm/GELU/GEMMs, preprocessing,
general attention and residual GEMM work still require current hotspot analysis;
the retained recipe list is not a declaration of optimization completeness.

## Validation scope

The historical software family was SM120, Torch2.7.1+cu128, Triton3.3.1,
Transformers5.2.0 and FLA0.5.2. Both checkpoints, AE/VLM, masks, cache lifetimes
and native autotune plans require separate verification. First compare fixed
FP32 noise, all32 output channels and all10 states, then physical outputs and
real local service behavior. Freeze criteria before experiments; bitwise
acceptance was the historical standard, not permission to loosen the new run.

Use the [re-adaptation procedure](readaptation.md) to separate actual operator
benefit from overall Graph gains and from improvements in search efficiency.
