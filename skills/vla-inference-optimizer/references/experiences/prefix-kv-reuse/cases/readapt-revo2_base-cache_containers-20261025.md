# readapt-revo2_base-cache_containers-20261025

Parent: `prefix-kv-reuse-any-source`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/any/readapt-revo2_base-cache_containers-20261025.yaml`.

Concrete shape contract: `{"ae": [1, 100, 1024], "prefix_lengths": [358, 359, 360, 362], "details": "architecture.md and observed operators.yaml"}`.

Independent model gain fractions, two paired repeats: `[0.011783359817356676, 0.012626984362558269]`. Incremental fractions: `[0.011724370295198683, 0.010615474156435156]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
