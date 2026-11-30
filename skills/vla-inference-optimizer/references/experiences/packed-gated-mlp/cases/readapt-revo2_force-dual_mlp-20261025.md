# readapt-revo2_force-dual_mlp-20261025

Parent: `revo2-dual-mlp-ae-rounded`.

Fresh experiment: `experiments/revo2_readapt_20261025/force`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_force-dual_mlp-20261025.yaml`.

Concrete shape contract: `{"x": [1, 110, 1024], "gate_up_weight": [3072, 1024], "M": 110, "N": 3072, "K": 1024, "activation": "native rounded BF16 SiLU and multiply; separate rounded projection accumulations"}`.

Independent model gain fractions, two paired repeats: `[0.027571983413099743, 0.026943854334302242]`. Incremental fractions: `[0.038584895519319984, 0.036270834987546685]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
