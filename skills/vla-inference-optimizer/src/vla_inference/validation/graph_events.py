"""Replayable timing events for diagnostic CUDA Graphs on older Torch APIs.

PyTorch 2.7 does not expose Event(external=True). CUDA's documented external
record flag creates actual replayed event nodes. Keep this instrumentation out
of uninstrumented performance runs. All event objects must outlive graph replay.
"""

from functools import lru_cache


@lru_cache(maxsize=1)
def _record_function():
    import ctypes

    library = ctypes.CDLL("libcuda.so.1")
    function = library.cuEventRecordWithFlags
    function.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
    function.restype = ctypes.c_int
    return library, function


def record_external(event):
    """Record a Torch CUDA event, preserving its timestamp on every replay."""
    import torch

    stream = torch.cuda.current_stream()
    event.record(stream)
    if torch.cuda.is_current_stream_capturing():
        _, record = _record_function()
        result = record(event.cuda_event, stream.cuda_stream, 1)  # CU_EVENT_RECORD_EXTERNAL
        if result:
            raise RuntimeError(f"cuEventRecordWithFlags failed: CUDA driver status {result}")
