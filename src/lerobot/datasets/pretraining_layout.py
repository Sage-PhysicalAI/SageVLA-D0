"""Resolve prepared asset paths and saved recipe identifiers for System 1 pretraining."""
from functools import lru_cache
import json
import os
from pathlib import Path


@lru_cache
def _layout(filename):
    return json.loads(Path(filename).read_text()) if filename else {}


def asset_name(role):
    """Return a path relative to its configured root, or an absolute site path."""
    layout = _layout(os.environ.get("D0_PRETRAIN_LAYOUT"))
    return layout.get("paths", {}).get(role, role)


def identifier(name):
    """Use the identifier recorded by the producing recipe when resuming a run."""
    layout = _layout(os.environ.get("D0_PRETRAIN_LAYOUT"))
    return layout.get("identifiers", {}).get(name, name)
