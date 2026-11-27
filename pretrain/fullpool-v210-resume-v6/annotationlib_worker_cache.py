"""Independent candidate; call explicitly in each NEW worker, never in a live job.

Requires a frozen dependency environment for the worker lifetime. No schema,
validation result, annotations or exception result is cached.
"""
import os


def _resolve_annotationlib():
    import annotationlib
    return annotationlib


def make_cached_getter(resolve=_resolve_annotationlib):
    try:
        module = resolve()
    except ImportError:
        module = None

    def get_annotations(schema):
        if module is not None:
            try:
                return module.get_annotations(schema)
            except ImportError:
                pass
        return {
            name: value if value is not None else type(None)
            for name, value in schema.__dict__.get('__annotations__', {}).items()
        }
    return get_annotations, module is not None


_installed = None


def initialize_worker():
    """Idempotent within this PID; never inherit a parent's availability cache."""
    global _installed
    pid = os.getpid()
    if _installed is not None and _installed['pid'] == pid:
        return _installed
    import huggingface_hub.dataclasses as hub
    original = _installed['original'] if _installed is not None else hub._get_typed_dict_annotations
    getter, available = make_cached_getter()
    hub._get_typed_dict_annotations = getter
    _installed = dict(pid=pid, original=original, getter=getter,
                      annotationlib_available=available, resolutions=1)
    return _installed
