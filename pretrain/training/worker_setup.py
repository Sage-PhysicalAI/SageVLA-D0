"""Initialize the trajectory worker cache and deduplicate its import paths."""
import os
from pathlib import Path
import sys

Q = Path(os.environ["D0_TRAIN_QC_ROOT"])
B = Path(os.environ["D0_TRAIN_ADAPTER_ROOT"])


def unique_owned_paths():
    # Keep first-occurrence import precedence; never reorder foreign paths.
    owned = (str(Q) + '/', str(B) + '/')
    seen = set()
    clean = []
    for p in sys.path:
        if isinstance(p, str) and p.startswith(owned):
            if p in seen:
                continue
            seen.add(p)
        clean.append(p)
    sys.path[:] = clean
    return len(seen)


def initialize():
    from annotationlib_worker_cache import initialize_worker
    cache = initialize_worker()
    assert cache['pid'] == os.getpid() and cache['resolutions'] == 1
    unique_owned_paths()
    return cache
