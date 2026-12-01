# Prefix cache reuse

Compute each layer's prefix K/V once per request and combine it with current
AE suffix K/V at every denoising step. This uses prefix/suffix attention
independence; it is not evidence that image features can be reused across frames.

Inventory prefix valid length, action length, state tokens, padding, mask and
RoPE offsets. Separate VLM cache creation from AE cache consumption/update.
Test changed images, prompts, state, force history, request order and resets.
If native code already reuses the prefix, investigate remaining copy/layout cost
rather than claiming its existing cache as a new optimization.
