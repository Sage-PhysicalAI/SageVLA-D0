# Standalone operator and experience validation

This historical record describes validation on 2026-10-23, when the repository
organized its optimization patterns into 17 experience families with local
source, variants, and self-contained cases. All implementations at that point
were `experimental`; none automatically became a deployment solution for a new
model. The methods and limits below describe that run. Passing an individual
test does not replace five-stage acceptance.

## Reproducible local checks

Recorded environment: Python 3.11, PyTorch 2.7.1+cu128, Triton 3.3.1.
That environment had no `/dev/nvidia*` devices, and PyTorch CUDA initialization
failed. No GPU kernels, models, or services were timed. TileLang was not
installed, and no implementation for that backend was added.

The run had 39 passing tests and 28 skipped GPU tests; all 17 experience entries
and the skill passed validation. The wheel built successfully and was loaded
from `/tmp` with an isolated import path. Package imports, lazy backend
registration, and third-party license files passed checks. No upstream source
repository was installed or imported.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 python -m pytest -q
python scripts/search_experiences.py --validate
TRITON_INTERPRET=1 PYTHONPATH=src python tests/ops/interpreter_cases.py
```

| Layer | Checks | Does not establish |
|---|---|---|
| CPU reference/runtime tests | Affine transforms/packing, RMS scale conventions, cache ownership and invalidation, experience index | Target-model equivalence or GPU performance |
| Triton CPU interpreter | 42 arithmetic cases covering M/N/K tails, shared/per-row gates, normalization, GQA, masks, positions, and patch order | GPU execution, identical rounding, or concurrency safety |
| Offline NVIDIA compilation | SM80/SM120 × FP16/BF16, producing PTX and cubin | Correctness or gains on the corresponding hardware |
| GPU test entrypoints | Numerics, output ownership, dynamic-length Graph replay; explicitly skipped without CUDA | Whole-model or service acceptance |

Interpreter checks exposed a pointer/mask broadcasting bug for a shared gate;
offline compilation exposed inconsistent FP16/BF16 and FP32 branch types in
positional concatenation. Both were fixed. These checks cannot replace device
execution. Test tolerances apply to specific synthetic inputs, not default
acceptance criteria for a target model.

## Running in the target environment

Check the device and PyTorch/Triton compatibility in the model's native
environment first; do not upgrade it merely to run a microbenchmark. Once a GPU
is available, rerun the complete test suite and probe candidates with actual
shapes:

```bash
python benchmarks/benchmark_ops.py --op packed_gate_up --backend triton \
  --device cuda --dtype bfloat16 --component ae --m 50 --k 1024 --n 4096 \
  --activation gelu_tanh --atol 0.03 --rtol 0.03 --samples 100 --repeats 3 \
  --output experiments/probe/ae_mlp.json

python benchmarks/benchmark_ops.py --op linear --backend triton \
  --device cuda --dtype bfloat16 --component vlm --m 512 --k 16384 --n 2048 \
  --tile 64 64 64 --split-k 1 --atol 0.03 --rtol 0.03 \
  --output experiments/probe/vlm_gemm.json
```

The tolerances above are examples; agree on the model's error budget first.
Entrypoints compare the native Torch expression with the candidate before timing.
Numerical failure returns a nonzero exit code without generating latency samples.
Synchronized wall time includes Python dispatch and allocation, excluding
compilation and offline packing. All samples are retained, with alternating
baseline/candidate order across repetitions. Record initialization costs,
resident memory, and Graph replay latency separately; this microbenchmark does
not establish them.

`--backend reference` can check the entrypoint on CPU by running the same Torch
path twice; this is not an optimization. `--backend tilelang` is explicitly
rejected. The AE, VLM, pure-model, and full-service fields in `stage_metrics`
remain null until populated from actual stage experiments. Stable gains require
independent ablations and real inputs; passing a synthetic microbenchmark only
supports further evaluation.

## Recorded adaptation risks

- Folding RMS gamma/1+gamma, moving RMS factors, and fusing postprocessing can change intermediate BF16 rounding.
- Shared time conditioning is unsuitable for branches with per-action-token time conditioning.
- RoPE implements adjacent pairing only. Split-half layouts require explicit conversion and alignment of all consumers; V is not converted.
- Prefix caches are reused only within the same observation request; a changing AE suffix cannot be reused.
- Split-K uses FP32 scratch, a distinct variant from low-precision partial sums. Include the reduction cost.
- Fixed-capacity prefix softmax is not a complete attention kernel; compare established SDPA implementations first for long sequences.
- The basic stream helper does not implement persistent multistream Graphs, per-layer readiness pipelines, or PDL.
- At the time of this record, there was no whole-model implementation bound to a real checkpoint, and no measured model or service speedup.

For each inapplicable case, retain the matched experience ID, mismatch diagnosis,
candidate variants, and acceptance/rejection reasons. Do not generalize results
from one shape or component to the entire library.
