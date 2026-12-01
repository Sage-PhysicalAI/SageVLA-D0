# readapt-revo2_base-vision_rope-20261025

Parent: `revo2-qknorm-partial-rope`.

Fresh experiment: `experiments/revo2_readapt_20261025/base_final_run`.

Conditions and evidence hashes: `../variants/triton/readapt-revo2_base-vision_rope-20261025.yaml`.

Concrete shape contract: `{"q_k": [768, 16, 64], "cos_sin": [768, 64], "products": "FP32, no FMA; BF16 public output"}`.

Independent model gain fractions, two paired repeats: `[0.01291840887081519, 0.013438487382455566]`. Incremental fractions: `[0.014598387090520859, 0.013925129856981022]`. Raw final six-metric independent/incremental/removal and real-service samples remain in acceptance/ablations.json. These gains are not additive.

The current input lengths358/359/360/362 were discovered anew. Native autotune choices were frozen, not retuned to match candidates. All32 output channels and all10 Euler states require bitwise identity; physical actions/force, changed-input replay, cache lifetime and real loopback service are separately checked. Observed maximum absolute difference is0 for the accepted comparisons, including physical outputs. Shared source does not establish acceptance for the other checkpoint. Historical selections/timings were not read. Operator speedup is reported against the same new structural control, not as the whole Graph speedup.
