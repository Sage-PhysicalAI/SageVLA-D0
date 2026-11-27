"""Keep the VLM prefix immutable across independent flow-matching iterations."""

from copy import deepcopy


def independent_prefix_cache(cache):
    if cache is None:
        raise ValueError("missing_prefix_cache")
    # Installed Qwen mutates a supplied cache even with use_cache=False. Clone
    # both full-attention K/V and linear-attention recurrent/conv state; cropping
    # only K/V would leave the recurrent prefix contaminated by prior suffixes.
    return deepcopy(cache)
