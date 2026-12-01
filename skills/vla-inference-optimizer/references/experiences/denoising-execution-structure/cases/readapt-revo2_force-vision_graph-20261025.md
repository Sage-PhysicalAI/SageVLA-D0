# readapt-revo2_force-vision_graph-20261025

Parent: `revo2-request-local-core`.

Fresh experiment: `experiments/revo2_readapt_20261025/force`.

Conditions and evidence hashes: `../variants/any/readapt-revo2_force-vision_graph-20261025.yaml`.

Concrete shape contract: `{"pixels": [768, 1536], "grid": [[1, 16, 16], [1, 16, 16], [1, 16, 16]], "output": [192, 2048], "metadata": "grid-dependent interpolation, rotary and cu_seqlens; owned for full Graph lifetime"}`.

Independent model gain fractions, two paired repeats: `[0.05321574089717307, 0.05466061823087709]`. Incremental fractions: `[0.06155342936129016, 0.05833487303491025]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
