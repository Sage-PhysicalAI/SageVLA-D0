"""Trajectory worker initialization and local-storage access policy."""
from lerobot.datasets.pretraining_layout import asset_name, identifier
import os
from pathlib import Path
import importlib.util as _formal_importlib

Q = Path(os.environ["D0_TRAIN_QC_ROOT"])
_formal_spec = _formal_importlib.spec_from_file_location('formal_production_setup', Q / asset_name("worker_setup/common.py"))
_formal_setup = _formal_importlib.module_from_spec(_formal_spec)
_formal_spec.loader.exec_module(_formal_setup)
_formal_setup.setup()
import sys as _formal_sys
_formal_sys.path.insert(0, str(Q / asset_name("input_runtime")))
import ast
from collections import deque
import json
import random
import re
import sys
import traceback
import torch
from importlib import import_module

window_module = import_module(identifier("sampling_windows"))
original_worker_init = window_module.worker_init
accepted_collate = window_module.collate
windows_class = identifier("SamplingWindows")
input_class = identifier("SamplingInput")
# The supplied worker definitions refer to these classes by their original names.
globals()[windows_class] = getattr(window_module, windows_class)
input_module = import_module(identifier("sampling_input"))
from import_path_bound import bounded_input
from observer_runtime import make_scope as original_make_scope
from torch.utils.data import DataLoader
from sampler import ProbabilitySampler

ORIGINAL_ROOT = Q / asset_name("trajectory_runtime") / asset_name("trajectory_workers")
ROOT = Path(os.environ['PT_M1_RELEASE'])
assert ROOT == Path(os.environ["D0_TRAIN_RELEASE_ROOT"])
HERE = ROOT / os.environ['PT_SCREEN_LANE']
WORKERS, PREFETCH = 4, 2
globals()[input_class] = bounded_input(getattr(input_module, input_class))


def load(name, path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


hook = load('formal_input_qualified_hook', Q / asset_name("worker_hooks/hook.py"))
from alignment_hook import install_worker
private_hook = install_worker
bridge = load('formal_input_meta_bridge', Q / asset_name("conditioning/bridge.py"))


def make_scope(source, destination, torch_module, windows, inputs, collate, candidate):
    # Preserve every progress publication and audit. This isolated diagnostic
    # uses its own bounded per-worker GPFS control files, separate from other workers' telemetry.
    import types
    progress = load('formal_release_private_progress', Q / asset_name("worker_progress/private_progress.py"))
    namespace = dict(original_make_scope.__globals__)
    namespace['local_directory'] = progress.bind(ROOT).local_directory
    private = types.FunctionType(original_make_scope.__code__, namespace)
    if Path(destination) != HERE or not candidate:
        raise ValueError('exact new formal candidate telemetry destination required')
    return private(source, destination, torch_module, windows, inputs, collate, candidate)


def install_native_gpfs():
    import native_owned
    from native_advice import advised_read
    from population_adapter import gpfs
    from torchcodec.decoders import VideoDecoder
    original_read = native_owned.OwnedSource.read
    def read(owner, n=-1): return advised_read(owner, n, original_read)
    native_owned.OwnedSource.read = read
    def source(path):
        path = Path(path)
        if path.suffix == '.nut':
            if path.parent != Path(os.environ['PT_FORMAL_RAM']):
                raise ValueError('foreign formal RAM segment')
            return native_owned.original_source(path)
        return native_owned.original_source(gpfs(path))
    native_owned.install_type(VideoDecoder, True, factory=source)


def definitions(text, names, label):
    nodes = [node for node in ast.parse(text).body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in nodes} != set(names):
        raise ValueError('exact original formal definitions required')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), label, 'exec'), globals())


observed = (ORIGINAL_ROOT / 'observed_input.py').read_text()
old = '            from native_advice import install\n            install(True)'
assert observed.count(old) == 1
observed = observed.replace(old, '            install_native_gpfs()')
old = '            from worker_hook import install_worker'
assert observed.count(old) == 1
observed = observed.replace(old, '            install_worker = private_hook')
close_line = '            self.original.pipeline.close()'
assert observed.count(close_line) == 1
observed = observed.replace(close_line, close_line + '\n            audit[\'gpfs_owned_closure\'] = self.original.pipeline.closed_receipt()')
audit_line = "        audit=value['audit']"
assert observed.count(audit_line) == 1
observed = observed.replace(audit_line, audit_line + "\n        audit['annotationlib_worker_cache'] = annotationlib_receipt()")
definitions(observed, ('safe_message', 'ObservedWindows', 'observed_collate'),
            '<private-formal-observer-gpfs-transport>')

original_formal = (ORIGINAL_ROOT / 'formal_input.py').read_text()
unified_formal = bridge.formal_window_source(original_formal)
def signature(source, name):
    return ast.dump(next(node for node in ast.parse(source).body
                        if isinstance(node, ast.ClassDef) and node.name == name), include_attributes=False)
assert signature(original_formal, 'OriginalDrawStream') == signature(unified_formal, 'OriginalDrawStream')
definitions(unified_formal, ('OriginalDrawStream', 'FormalWindows', 'make_loader'), '<trajectory-training-window>')


_worker_guard = None
_annotationlib_cache = None
def worker_init(worker):
    global _worker_guard
    if _worker_guard is not None:
        raise RuntimeError('production worker initializer must run exactly once')
    _worker_guard = {'pid': os.getpid(), 'worker': worker, 'object_opens': 0}
    prefixes = tuple(os.path.abspath(root).rstrip("/") + "/" for root in
                     os.environ["D0_TRAIN_OBJECT_MOUNTS"].split(os.pathsep) if root)
    if not prefixes:
        raise ValueError("Set D0_TRAIN_OBJECT_MOUNTS to the object-store mount paths")
    def deny_objects(event, args):
        if event != 'open' or not args or not isinstance(args[0], (str, bytes)):
            return
        path = os.fsdecode(args[0])
        if path.startswith(prefixes):
            _worker_guard['object_opens'] += 1
            raise ValueError('object-store open forbidden in production GPFS worker')
    sys.addaudithook(deny_objects)
    global _annotationlib_cache
    from annotationlib_worker_cache import initialize_worker
    _annotationlib_cache = initialize_worker()
    original_worker_init(worker)

def worker_guard_receipt():
    if _worker_guard is None or _worker_guard['pid'] != os.getpid():
        raise RuntimeError('missing or foreign production worker guard')
    return dict(_worker_guard)

def snapshot_progress(destination, candidate, rank, workers=4):
    progress = load('formal_node_private_progress', Q / asset_name("worker_progress/private_progress.py"))
    return progress.bind(ROOT).snapshot_progress(destination, candidate, rank, workers)

# Restore this release first after immutable input bootstrap.
_formal_sys.path.insert(0, str(Path(__file__).resolve().parent))


def annotationlib_receipt():
    import huggingface_hub.dataclasses as hub
    cache = _annotationlib_cache
    if cache is None or cache['pid'] != os.getpid() or hub._get_typed_dict_annotations is not cache['getter']:
        raise ValueError('annotationlib worker cache missing or replaced')
    return dict(pid=cache['pid'], resolutions=cache['resolutions'], available=cache['annotationlib_available'], version=identifier("worker-annotation-cache"))


_formal_sys.path.insert(0, str(Q / asset_name("trajectory_runtime") / asset_name("node_runtime")))
from batch_contract import BatchContract, BatchDrawStream
from batch_progress import snapshot as progress_snapshot, delta as progress_delta, assign_batch_progress


class BatchWindows(FormalWindows):
    def __getitem__(self, draw):
        value = super().__getitem__(draw)
        # The accepted observer establishes self.before before reading this
        # exact item. Capture it before the next item overwrites that field.
        value['_batch_progress_delta'] = progress_delta(
            self.before, progress_snapshot(self.runtime['progress_stats']))
        return value


def batch_observed_collate(values):
    dataset = torch.utils.data.get_worker_info().dataset
    try:
        item_deltas = [value.pop('_batch_progress_delta') for value in values]
        before = progress_snapshot(dataset.runtime['progress_stats'])
        result = dataset.runtime['observed_collate'](values)
        collate_delta = progress_delta(before, progress_snapshot(dataset.runtime['progress_stats']))
        rows = assign_batch_progress(item_deltas, collate_delta)
        if len(result['audits']) != len(values):
            raise ValueError('complete batch audit count required')
        for value, audit, progress in zip(values, result['audits'], rows):
            if audit['sample_index'] != value['audit']['sample_index']:
                raise ValueError('batch collate changed sample order')
            audit.update(progress)
        return result
    except BaseException as exc:
        dataset.publish_error(exc, dataset.original.draws[0])
        raise


OriginalDrawStream = BatchDrawStream


def make_loader(stream, purpose='formal', generator=None):
    if not isinstance(stream, BatchDrawStream):
        raise ValueError('versioned batch sampler required')
    if generator is None:
        generator = torch.Generator().manual_seed(42)
    return DataLoader(BatchWindows(purpose), batch_sampler=stream,
        num_workers=WORKERS, multiprocessing_context='spawn', persistent_workers=True,
        prefetch_factor=PREFETCH, pin_memory=False, timeout=30,
        worker_init_fn=worker_init, collate_fn=batch_observed_collate, generator=generator)
