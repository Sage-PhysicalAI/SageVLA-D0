# Triton fusion implementations

Reusable fused implementations currently live beside this directory:
`norm.py`, `linear.py`, `gated_mlp.py`, `rope.py`, `attention.py`, `position.py`
and `vision.py`. See root `docs/operator_contracts.md` for APIs. They remain
experimental; codegen checks are distinct from GPU numerics and performance.
