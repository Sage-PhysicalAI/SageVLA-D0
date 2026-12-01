# readapt-revo2_force-rms_vlm_expanded-20261025

Parent: `revo2-native-order-rms-vlm`.

Fresh experiment: `experiments/revo2_readapt_20261025/force`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_force-rms_vlm_expanded-20261025.yaml`.

Concrete shape contract: `{"hidden": "[1,L,2048]", "q": "[1,L,8,256]", "k": "[1,L,2,256]", "L": [358, 359, 360, 362], "mask": "[1,1,L,L] additive native prefix mask", "epsilon": 1e-06}`.

Independent model gain fractions, two paired repeats: `[0.016267840829597424, 0.016146212309928742]`. Incremental fractions: `[0.020012113642201457, 0.020622290402652177]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
