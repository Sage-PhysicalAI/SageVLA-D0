# readapt-revo2_base-qknorm_rope_ae-20261025

Parent: `revo2-qknorm-partial-rope`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_base-qknorm_rope_ae-20261025.yaml`.

Concrete shape contract: `{"hidden": [1, 100, 1024], "q": [1, 100, 8, 256], "k": [1, 100, 2, 256], "rotary": [1, 100, 64], "epsilon": 1e-06, "affine": "FP32(1+weight)", "layout": "actual positive sliced strides, last stride1"}`.

Independent model gain fractions, two paired repeats: `[0.04458989898475907, 0.04256809830434427]`. Incremental fractions: `[0.024142437162770647, 0.025296009001234965]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
