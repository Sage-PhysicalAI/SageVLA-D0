"""Training recipe, checkpoint compatibility identifiers and restart state."""
from lerobot.datasets.pretraining_layout import identifier
import os
import copy
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
M1=ROOT.parent
spec=importlib.util.spec_from_file_location('predecessor_contract',M1/'distributed_input/contract.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
Q,R,BASE=old.Q,old.R,old.BASE
PRIVATE=Path(os.environ["D0_TRAIN_RELEASE_ROOT"])
RESERVE,SLOT,CONTROL,STEPS,SAVE_EVERY=old.RESERVE,old.SLOT,old.CONTROL,600000,5000
VERSIONS=dict(old.VERSIONS,storage=identifier("packed-trajectory-and-vision-language-data"),sampler=identifier("mixed-disjoint-families-64x4"),
    trajectory=identifier("disjoint-family-sqrt-and-original-windows"),
    m1_transport=identifier("immutable-gpfs-packs"),checkpoint=identifier("mixed-training-with-packed-vision-language-data"),normalization=identifier("r1pro-training-window-moments"),calibration=identifier("hrdex-calibrated-frame"),
    media_clock=identifier("r1pro-strict-presentation-time"),source_service=identifier("trajectory-shared-queue"))
BINDING=json.loads((ROOT/'RESUME_BINDING.json').read_text()) if (ROOT/'RESUME_BINDING.json').exists() else None
FRONTIER=json.loads((ROOT/'FRONTIER_CAPTURE.json').read_text()) if (ROOT/'FRONTIER_CAPTURE.json').exists() else None
# The storage-policy label is descriptive metadata, retained when resuming a staged run.
recipe_path = ROOT / "RECIPE.json"
capacity_label = (json.loads(recipe_path.read_text())["capacity_policy"]
                  if recipe_path.is_file() else "no-byte-or-inode-reservation")
RECIPE=copy.deepcopy(old.RECIPE)
RECIPE.update(start_step=BINDING['start_step'] if BINDING else None,
    resume_checkpoint=BINDING['resume_checkpoint'] if BINDING else None,
    route_start=FRONTIER['new_route_origin'] if FRONTIER else None,versions=VERSIONS,
    initialization='complete-accepted-checkpoint-preserve-optimizer-globalstep',
    capacity_reservation_check=False,capacity_policy=capacity_label,
    phase_publication=identifier("atomic-bounded-phase-publication"),
    source_services_per_node=36,source_service_threads=1,
    source_replicas=__import__('source_service').REPLICAS,decoder_cache=True,
    decoder_cache_entries_per_service=4,json_cache_bytes_per_service=8*2**20,source_metrics=identifier("completed-phase-metrics"))
atomic=old.atomic

def require_bound():
    assert BINDING and BINDING['passed'] and BINDING['metadata_accepted']
    assert FRONTIER and FRONTIER['passed'] and FRONTIER['owned_zero'] and FRONTIER['all8_terminal']
    assert RECIPE['route_start']==FRONTIER['input_route_start']-RECIPE['start_step']
    assert 200000<=RECIPE['start_step']<600000 and RECIPE['start_step']%5000==0

def capacity(path=ROOT,remaining_saves=80):
    """Report the storage policy for the current run.

    The checkpoint writer retains its single-slot bound, complete readback,
    exclusive intent and atomic publication. Actual filesystem errors propagate.
    """
    return dict(reservation_check_enabled=False,
        policy=RECIPE['capacity_policy'],byte_reserve_enforced=False,
        inode_reserve_enforced=False,future_save_budget_enforced=False)
def require_recipe(value):
    require_bound()
    if value!=RECIPE:raise ValueError('immutable fullpool speed recipe')

def control_budget(root=ROOT):
    size=count=0
    for p in Path(root).iterdir():
        if p.name in ('slots','checkpoints','input-probes','source0','calibration'):
            assert p.is_dir() and not p.is_symlink();continue
        assert p.is_file() and not p.is_symlink()
        count+=1;size+=p.stat().st_size
    assert count<=2048 and size<=CONTROL
    return dict(files=count,bytes=size,bound_bytes=CONTROL)
