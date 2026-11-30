# Fixed time conditioning

Pi0 composes action_in_proj with the action branch of action_time_mlp_in and
precomputes ten time-dependent biases. Pi05 computes time embeddings and
attention/FFN/final AdaRMSNorm modulation styles during initialization.

Trace dependencies in the target model: observation-conditioned modulation or
adaptive time schedules invalidate a simple lookup. Preserve gamma convention,
activation order, dtype casts and exact time values. Test every step and compare
intermediate style tensors plus the final denoising trajectory. Measure startup
and additional memory separately from the four steady-state metrics.

A new AE schedule is a related variant, not an extension of the original
validated range. VLM conditioning with other dependencies is a distinct case.
