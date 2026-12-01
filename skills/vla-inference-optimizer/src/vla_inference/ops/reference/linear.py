def linear(x, weight, bias=None):
    """Weight layout is [input_features, output_features]."""
    value = x @ weight
    return value if bias is None else value + bias
