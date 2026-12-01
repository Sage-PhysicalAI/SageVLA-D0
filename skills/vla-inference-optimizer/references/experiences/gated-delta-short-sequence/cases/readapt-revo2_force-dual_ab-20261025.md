# readapt-revo2_force-dual_ab-20261025

Parent: `revo2-gdn-short-native-rounded`.

Fresh experiment: `experiments/revo2_readapt_20261025/force`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_force-dual_ab-20261025.yaml`.

Concrete shape contract: `{"x": [1, 110, 1024], "a_b_weights": [16, 1024], "M": 110, "N": 16, "K": 1024, "preparation": "owned negative-A constant; separately charged; native BF16 a/b projections, FP32 g and BF16 beta"}`.

Independent model gain fractions, two paired repeats: `[0.04865793050451861, 0.04686274516385547]`. Incremental fractions: `[0.0548338622668767, 0.05476425220874692]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
