# Operator contracts

## Revo2 Operator Candidates

Standalone candidates live in `ops/recipes/revo2/`; the old complete model
adapter and release choices are archived. Their inspected conditions remain
SM120, Torch 2.7.1/cu128, Transformers 5.2.0, Triton 3.3.1 and FLA 0.5.2.
The target checkpoint loader remains the model-loading authority. Operator
dispatch is explicit and does not install Graphs or certify a model integration.

`NumericalContract` records accumulation, intermediate rounding, reduction,
mask, rotary, epsilon and state semantics. `OperatorCase` additionally carries
architecture/compiler and actual strides. Revo2's lazy dispatcher requires
component-specific shapes: AE suffix100/110 and VLM prefix358/365/377/383.
The Force-only down projection requires `[1,110,3072]`; this is not the generic
linear API. Exact RMS follows the inspected four-accumulator native reduction,
including rounded residual/weight intermediates. GEMM and L2 have separate
contracts. The callable validates secondary inputs and actual epsilon.

The model maintains BF16 internals, FP32 initial noise/Euler/output and native
FP64 sinusoidal construction. There is no precision or denoising-step change.
See [fresh adaptation](revo2_readaptation.md) for the current experiment boundary.
The short-GDN entry is a low-level kernel, not a safe public model wrapper.

## Generic Operators

An implementation is selected by explicit backend and implementation ID plus
an OperatorCase. Match component and cache semantics as well as dimensions.
No implicit fastest-backend selection, dtype conversion or reference fallback
is provided by Registry. An unsupported implementation fails explicitly.

For each implementation document all input/output shapes, dtype/accumulation,
device, stride/alignment/tail handling, transpose, mask/position semantics,
epsilon, activation, bias/residual order, alias/ownership, scratch requirements,
packed weight lifetime and graph/stream requirements. Record support predicates
and exact known validation scope; installed backend packages imply no coverage.

Reference linear weights use [K,N]. RMSNorm uses actual multiplicative gamma,
not an implicit 1+scale; convert model parameters explicitly. References use
float32 norm statistics and cast normalized results to input dtype. Gated MLP
supports explicit GELU-tanh and SiLU. RoPE reference is interleaved pairing with
caller-supplied broadcastable cosine/sine and positions. These are declared
semantics, not automatic matches to all model implementations.

Algebraic folding can change finite-precision rounding. RMSNorm scale folding,
row factor movement, kernel fusion and post-GEMM normalization are distinct
transformations. Gate/up packing cannot change activation. Test each semantic
boundary against an independent target reference.

AE and VLM entries need distinct sequence/M/N/K, head grouping and cache lifetime.
Registry support functions must encode proven restrictions, not broad operator
names. A backend-specific implementation can support only a subset of shapes;
tests must cover rejection outside its range.

## Supplied Triton APIs

Imports below are relative to `vla_inference.ops.backends.triton`. Backend
registration is lazy; importing the toolkit core never imports Torch/Triton.
All GPU APIs are inference-only and reject `requires_grad` operands, CPU inputs,
empty tensors, unsupported dtype and noncontiguous layout. Outputs are fresh or
explicit caller buffers and must not share storage with inputs or each other.
No implicit `.contiguous()`, casts or native fallback run inside a wrapper.

| Module / API | Inputs -> outputs | Semantics and restrictions |
|---|---|---|
| norm.rms_norm / layer_norm | X[...,K], gamma/beta[K] -> same shape | FP16/BF16/FP32; FP32 stats/affine; K<=16384; positive finite epsilon |
| norm.normalize | X, optional residual, scale/shift -> norm or (norm,sum) | kind=rms/layer; style [K] or exactly X.shape; sum rounded before stats |
| norm.rms_factor | X[M,K] -> factor[M] FP32 | rsqrt(mean(X²)+eps), K<=16384 |
| linear.linear | X[M,K], W[K,N] -> Y[M,N] | FP16/BF16 dot, FP32 epilogue; masked M/N/K tails |
| linear.rms_norm_linear | X, folded W -> Y | reduction + row-scaled GEMM; **two kernels**, no normalized-X buffer |
| gated_mlp.packed_gate_up | X[M,K], W[K,2N] -> [M,N] | interleaved gate/up; GELU-tanh/SiLU; no bias/down projection |
| rope.qkv_rope | X, W[K,(Hq+2Hkv)D], cos/sin[M,D/2] -> Q/K/V | Hq%Hkv=0, D%32=0; interleaved pairing; projection rounds before rotary |
| attention.masked_softmax | logits[R,N], device int32 length scalar -> [R,N] | fixed prefix capacity + all-valid suffix; N<=16384; empty row -> zero |
| position.concat_position | state[B,Ts,D], future[Tf,D], action[B,Ta,D], optional pos[>=Ta,D] | position starts at action token zero; output [B,Ts+Tf+Ta,D] |
| vision.patch_embed | NHWC[B,H,W,C], W[P²C,N], bias[N], position[T,N] -> [B,T,N] | no padding/overlap/class token; P divides H/W; flatten patch in y,x,c order |

`linear.linear` computes exactly the declared fused expression
`activation((X@W)*row_scale+bias)*gate+residual` in FP32, then casts once.
Feature gate may be [N] or [M,N]; row_scale must be FP32 [M]. Activations are
none, SiLU or GELU-tanh. Split-K=2/4/8 requires [split_k,M,N] FP32 workspace;
it reduces partials before applying the epilogue once. `out` and `workspace`
can be allocated before capture. The default tile is (32,64,32); M/N tiles may
be 16/32/64/128, K also permits 256, with explicit warps=4/8 and stages=2/3/4.
These are exposed candidates, not autotuned performance guarantees.

Preallocate `out`, residual sum, Q/K/V outputs, factor and Split-K workspace
before graph capture for a stable buffer plan. Warm up exact dtype/shape/flags
and compile all variants before capture. Tensor values such as dynamic prefix
length may change by in-place copy; Python flags and shape select another graph.
Graph compatibility for the target's complete stateful model remains unproven
until actual capture/replay and ownership tests pass on the target GPU.

Offline `ops.transforms` functions use public [K,N] layout: `pack_gate_up`,
`fold_rms_scale`, `interleave_rope_weight` and `compose_affine`. They do not
mutate original parameters. Apply outside capture, retain original parameters
for rollback, and validate each cast/layout change independently.

`ops.reference.attention.math_attention_fp32` is an explicit protection/reference
API, not a GPU speedup: Q[B,Hq,Lq,D], K[B,Hkv,Lk,D], V[B,Hkv,Lk,Dv] ->
FP32 [B,Hq,Lq,Dv]. It disables autocast, selects MATH SDPA, repeats GQA K/V,
and uses zero dropout. Boolean masks mean True=allowed; floating masks are
additive. Explicit masks and `is_causal=True` are exclusive. Cached suffixes
need an offset-aware explicit mask because implicit causality has a top-left
origin. Retain native FP32 islands unless a separately validated stage-d
candidate permits changing them. Merely casting Q/K/V to FP32 does not force
an FP32 math backend.
