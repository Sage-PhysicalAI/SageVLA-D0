# readapt-revo2_force-rms_ae-20261025

Parent: `revo2-native-order-rms-ae`.

Fresh experiment: `experiments/revo2_readapt_20261025/force`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_force-rms_ae-20261025.yaml`.

Concrete shape contract: `{"hidden": [1, 110, 1024], "q": [1, 110, 8, 256], "k": [1, 110, 2, 256], "rotary": [1, 110, 64], "epsilon": 1e-06, "affine": "FP32(1+weight)", "layout": "actual positive sliced strides, last stride1"}`.

Independent model gain fractions, two paired repeats: `[0.1162516192156755, 0.11532075458788404]`. Incremental fractions: `[0.11524054391505678, 0.11659244902694665]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
