"""Training recipe, checkpoint compatibility identifiers and restart state."""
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
VERSIONS=dict(old.VERSIONS,storage='gpfs-eleven-packed-v2-shared-sharpa-raw+immutable-M1-full-pack-v2',sampler='m1-fullpool-v210-logical64x4-v1',
    trajectory='v210-disjoint20-family-sqrt+original-accepted-v19',
    m1_transport='gpfs-immutable-packs-v1',checkpoint='m1-fullpool-v210-complete-gpfs-m1-v6',normalization='r1pro-full-train-window-mask-moments-v211',calibration='hr-calibration-gpfs-exact-v1',
    media_clock='r1pro-strict-pts-bracket-v1',source_service='v210-36-shared-queue-pts-popnorm-v2')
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
    phase_publication='atomic-first-and-subsequent-4096-v4',
    source_services_per_node=36,source_service_threads=1,
    source_replicas=__import__('source_service').REPLICAS,decoder_cache=True,
    decoder_cache_entries_per_service=4,json_cache_bytes_per_service=8*2**20,source_metrics='bounded-completed-phase-audit-v2')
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
