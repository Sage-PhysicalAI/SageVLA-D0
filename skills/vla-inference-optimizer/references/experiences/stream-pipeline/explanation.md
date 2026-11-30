# Stream pipeline and dependency scheduling

The source places vision/prefix work on another stream and lets action
preparation proceed, waiting for each layer's K/V on the first step. It also
uses PDL for eligible Triton launches. Separate these candidates and ablate them
individually; overlapping streams can compete for compute and memory bandwidth.

Multi-stream overlap requires proof of shared-buffer lifetimes and event order.
PDL eligibility depends on platform/compiler and is not inherited by TileLang.
Measure critical path and the four full-stage latencies in the actual service.
Partition times overlap and must not be summed as a sequential decomposition.
This belongs to stage c, not graph-only adaptation b.
