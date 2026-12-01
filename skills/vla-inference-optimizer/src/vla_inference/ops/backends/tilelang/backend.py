from importlib.util import find_spec


def available():
    return find_spec("tilelang") is not None


def capabilities():
    return {"backend": "tilelang", "installed": available(), "validated_operators": []}
