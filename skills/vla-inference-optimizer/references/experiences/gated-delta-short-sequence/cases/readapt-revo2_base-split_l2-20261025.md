# readapt-revo2_base-split_l2-20261025

Parent: `revo2-gdn-short-native-rounded`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_base-split_l2-20261025.yaml`.

Concrete shape contract: `{"mixed": [1, 100, 6144], "q_k_v": [1, 100, 16, 128], "chunk": 64, "initial_state": null, "final_state": "computed where requested; dead-state removal is a separate c candidate", "mask": "native cached multi-token AE mask specialization; not recurrent decode"}`.

Independent model gain fractions, two paired repeats: `[0.01965315654640587, 0.018660536748343892]`. Incremental fractions: `[0.022185338173474456, 0.019532900283661836]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
