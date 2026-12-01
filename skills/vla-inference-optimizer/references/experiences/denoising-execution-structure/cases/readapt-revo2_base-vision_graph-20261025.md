# readapt-revo2_base-vision_graph-20261025

Parent: `revo2-request-local-core`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/any/readapt-revo2_base-vision_graph-20261025.yaml`.

Concrete shape contract: `{"pixels": [768, 1536], "grid": [[1, 16, 16], [1, 16, 16], [1, 16, 16]], "output": [192, 2048], "metadata": "grid-dependent interpolation, rotary and cu_seqlens; owned for full Graph lifetime"}`.

Independent model gain fractions, two paired repeats: `[0.054525894016872356, 0.05096849808967863]`. Incremental fractions: `[0.0634467203710396, 0.0637982026017625]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
