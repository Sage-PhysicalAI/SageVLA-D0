# Compose adjacent fixed affine projections offline

For Y=(XW1+b1)W2+b2, precompute W=W1W2 and b=b1W2+b2. If a model concatenates dynamic action and fixed time features, split the following affine map by those input columns before composing the action branch; precompute the time-only branch separately. Compose in FP32, restore storage dtype, and preserve native parameters for rollback. An Euler update coefficient may be folded into the output projection only when schedule/sign are frozen, and only once. Learned adaptive styles and nonlinear time MLPs cannot be collapsed into one affine map. BF16 intermediate-rounding differences require trajectory-level validation.

Read [portable case](cases/portable.md) for a concrete shape and validation scope.
The independent arithmetic oracle lives in `src/vla_inference/ops/reference/`.
