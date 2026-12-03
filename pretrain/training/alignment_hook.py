"""Compose existing transport/atomic hooks with private aligned input injection."""
import os

from pathlib import Path
from alignment import conditioned_view_type


def physical_topology(env, worker):
    rank, local, world = int(env['RANK']), int(env['LOCAL_RANK']), int(env['WORLD_SIZE'])
    if world != 64 or not 0 <= rank < 64 or not 0 <= local < 8 or rank % 8 != local:
        raise ValueError('formal64 rank/local topology required')
    if type(worker) is not int or not 0 <= worker < 4:
        raise ValueError('four original workers required')
    root, ram = Path(env['PT_FORMAL_TELEMETRY']), Path(env['PT_FORMAL_RAM'])
    for path, prefix in ((root, 'pt-ego98-formal64-trace-'), (ram, 'pt-ego98-shared-segments-')):
        if path.parent != Path('/dev/shm') or not path.name.startswith(prefix):
            raise ValueError('private node-local owned root required')
    return rank, local, root, ram

Q = Path(os.environ["D0_TRAIN_QC_ROOT"])
path = Q / "phase-production-composition-v3/hook.py"
source = path.read_text()
atomic_seam = "atomic = module('formal_atomic_phase_v1', Q / 'phase-publication-atomic-v1/atomic_volatile.py')"
assert source.count(atomic_seam) == 1
source = source.replace(atomic_seam, 'import phase_initialization as atomic')
needle = "exec(compile(source, '<formal-hook-private-atomic-phase>', 'exec'))"
assert source.count(needle) == 1
replacement = """assert source.count('condition_view=ConditionedInputView') == 1
source = source.replace('condition_view=ConditionedInputView', 'condition_view=conditioned_view_type(ConditionedInputView)')
seam = "namespace['topology'] = function(path, 'topology', namespace)"
injection = "namespace['topology'] = physical_topology"
assert source.count(seam) == 1
source = source.replace(seam, injection)
exec(compile(source, '<aligned-private-atomic-phase>', 'exec'))"""
source = source.replace(needle, replacement)
private = dict(__file__=str(path), conditioned_view_type=conditioned_view_type, physical_topology=physical_topology)
exec(compile(source, "<new-private-alignment-hook>", "exec"), private)
install_worker = private["install_worker"]
