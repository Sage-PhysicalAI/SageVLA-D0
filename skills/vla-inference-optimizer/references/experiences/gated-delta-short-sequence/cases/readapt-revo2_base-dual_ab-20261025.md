# readapt-revo2_base-dual_ab-20261025

Parent: `revo2-gdn-short-native-rounded`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_base-dual_ab-20261025.yaml`.

Concrete shape contract: `{"x": [1, 100, 1024], "a_b_weights": [16, 1024], "M": 100, "N": 16, "K": 1024, "preparation": "owned negative-A constant; separately charged; native BF16 a/b projections, FP32 g and BF16 beta"}`.

Independent model gain fractions, two paired repeats: `[0.05181757181778601, 0.05201088517347108]`. Incremental fractions: `[0.05899580575884611, 0.05974030076314252]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
