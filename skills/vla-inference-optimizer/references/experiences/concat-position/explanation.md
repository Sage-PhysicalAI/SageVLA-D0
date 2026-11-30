# Fuse state future action concatenation and position addition

One kernel writes [state, broadcast(future), action+position] directly to the destination. Future tokens broadcast over batch without an expanded temporary. Position indices start at zero for action tokens only. This is not the same as adding position embeddings to every concatenated token. D is tiled so widths beyond one Triton block are covered; no hidden contiguous() copies or dtype conversions are performed. Inputs must be nonempty contiguous tensors with identical dtype/device; output must not alias an input. If a model uses a different token order or positional origin, create a related variant.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
