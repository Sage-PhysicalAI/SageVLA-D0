# QKV projection with RoPE

Packed QKV weights permit a projection kernel to rotate Q/K and store Q/K/V in
the desired layouts. V stays unrotated. Upstream conversion rearranges Q/K
weights to suit interleaved RoPE; copying only the kernel is insufficient.

Check target half-split versus interleaved rotation, GQA/MQA grouping, offsets,
frequency scaling, partial rotary dimensions, strides and tail masking. Validate
projection before rotation, rotated Q/K, V and final attention output. AE and VLM
have different sequence and cache write regions; test both independently.
