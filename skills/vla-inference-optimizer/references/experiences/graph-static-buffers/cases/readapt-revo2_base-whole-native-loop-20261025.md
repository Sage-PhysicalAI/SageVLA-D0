# readapt-revo2_base-whole-native-loop-20261025

Fresh checkpoint-specific experiment: `experiments/revo2_readapt_20261025/base_final_run`.

The native FP32 while schedule has ten steps. One AE Graph contains all denoise_step calls and Euler updates; per-step masks, suffix conditioning, cache deepcopy and precision are unchanged. Static literal buffers, bounded prefix buckets, explicit native fallback, serial ownership and owned public outputs are tested. Vision grid.tolist and VLM CUDA scalar branches are separately probed in isolated processes and handled only in stage c. Numerical evidence includes all32 channels/all10states; a separate real graph-only service process is checked. No archived adapter or previous deployment selection was used. Evidence hashes and conditions are in the linked variant; no acceptance transfers to a different checkpoint/compiler/shape.
