"""Complete normal saves, atomic archive publication, no hashes or old reads."""

import gc, json, os, time
from pathlib import Path
import torch
from checkpoint_cpu import snapshot
from contract import (
    atomic,
    capacity,
    control_budget,
    RECIPE,
    VERSIONS,
    SLOT,
    SAVE_EVERY,
)


def equal(left, right):
    if isinstance(left, torch.Tensor):
        if (
            not isinstance(right, torch.Tensor)
            or left.shape != right.shape
            or left.dtype != right.dtype
            or not torch.equal(left.cpu(), right.cpu())
        ):
            raise ValueError("saved tensor mismatch")
    elif isinstance(left, dict):
        if left.keys() != right.keys():
            raise ValueError("saved keys mismatch")
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        if type(left) != type(right) or len(left) != len(right):
            raise ValueError("saved sequence mismatch")
        for a, b in zip(left, right):
            equal(a, b)
    elif left != right:
        raise ValueError("saved scalar mismatch")


def write_verified(root, payload, step, *, slot_bound=SLOT, normal=True):
    root = Path(root)
    if normal:
        if not 0 < step <= 600000 or step % SAVE_EVERY:
            raise ValueError("normal checkpoint boundary")
        capacity(root, 120 - step // SAVE_EVERY + 1)
        control_budget(root)
        if payload["recipe"] != RECIPE or payload["versions"] != VERSIONS:
            raise ValueError("checkpoint version")
        if (
            len(payload["model"]) != 951
            or len(payload["optimizer"]["state"]) != 949
            or len(payload["rank_rng"]) != 64
        ):
            raise ValueError("complete checkpoint fields")
        if payload["sampler"]["step"] != RECIPE["route_start"] + step:
            raise ValueError("consumed state required")
        assert payload["drained"] and all(s["pending"] == 0 for s in payload["rank_rng"])
        assert [s["rank"] for s in payload["rank_rng"]] == list(range(64))
    slots = root / "slots"
    archives = root / "checkpoints"
    slots.mkdir(exist_ok=True)
    archives.mkdir(exist_ok=True)
    if any(slots.iterdir()):
        raise ValueError("unknown existing save slot; no retry")
    target = slots / f"{step:06d}"
    target.mkdir()
    atomic(
        target / "INTENT.json", dict(step=step, timestamp=time.time()), exclusive=True
    )
    packed = snapshot(payload)
    if normal:
        seen = set()

        def storage_bytes(value):
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                identity = (storage.data_ptr(), storage.nbytes())
                if identity in seen:
                    return 0
                seen.add(identity)
                return storage.nbytes()
            if isinstance(value, dict):
                return sum(storage_bytes(v) for v in value.values())
            if isinstance(value, (tuple, list)):
                return sum(storage_bytes(v) for v in value)
            return 0

        if storage_bytes(packed) + 2**20 > slot_bound // 2:
            raise ValueError("prewrite single-slot budget")
    path = target / "checkpoint.pending"
    torch.save(packed, path)
    with path.open("rb") as f:
        os.fsync(f.fileno())
    size = path.stat().st_size
    if size > slot_bound // 2:
        raise ValueError("32GiB two-slot budget exceeded")
    # Only this newly written save is read back internally. Never a historical
    # checkpoint reconstruction or an external monitor weight scan.
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    equal(packed, loaded)
    path.rename(target / "checkpoint.pt")
    receipt = dict(
        passed=True,
        step=step,
        bytes=size,
        model_entries=len(packed["model"]),
        optimizer_entries=len(packed["optimizer"]["state"]),
        rank_rng=len(packed["rank_rng"]),
        physical_world=packed["recipe"]["world_size"],
        accum=packed["recipe"]["accum"],
        drained=packed["drained"],
        loader_rng=len(packed["loader_rng"]),
        versions=packed.get("versions"),
        all_saved_arrays_equal=True,
        consumed_route_step=packed["sampler"]["step"],
        consumed_trajectory=packed["sampler"]["trajectory"]["origin"],
        m1_count=packed["sampler"]["m1_count"],
        slot_bound_bytes=slot_bound,
        full_model_optimizer_scheduler_sampler_rank_rng=True,
        no_hash=True,
        timestamp=time.time(),
    )
    atomic(target / "COMPLETE.json", receipt, exclusive=True)
    destination = archives / f"{step:06d}"
    if destination.exists():
        raise FileExistsError("never replace normal lineage")
    target.rename(destination)  # Same GPFS filesystem, no second payload copy.
    atomic(
        root / f"STEP{step:06d}.json",
        dict(receipt, path=str(destination)),
        exclusive=True,
    )
    atomic(root / "LATEST.json", dict(receipt, path=str(destination)))
    del packed, loaded
    gc.collect()
    return receipt


def restore_payload(
    path, policy, opt, sched, rank, loader_generator, expected_recipe=RECIPE
):
    """Production resume branch; called only for explicit drained handoff."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    from recovery import validate_restore_recipe
    validate_restore_recipe(payload, expected_recipe, path)
    assert payload["drained"] and all(s["pending"] == 0 for s in payload["rank_rng"])
    state = policy.state_dict()
    if state.keys() != payload["model"].keys():
        raise ValueError("restore model keys")
    with torch.no_grad():
        for key, value in state.items():
            old = payload["model"][key]
            if old.shape != value.shape or old.dtype != value.dtype:
                raise ValueError("restore model shape/dtype")
            value.copy_(old)
    equal(state, payload["model"])
    opt.load_state_dict(payload["optimizer"])
    sched.load_state_dict(payload["scheduler"])
    equal(opt.state_dict(), payload["optimizer"])
    equal(sched.state_dict(), payload["scheduler"])
    world = expected_recipe["world_size"]
    lanes = [payload["rank_rng"][r] for r in range(rank, 64, world)]
    assert [s["rank"] for s in lanes] == list(range(rank, 64, world))
    loader_generator.set_state(payload["loader_rng"][rank % len(payload["loader_rng"])])
    # Model RNG is restored per logical lane immediately before its forward.
    # Worker topology can change; do not claim bitwise cross-world equivalence.
    return payload["step"], payload["sampler"], lanes, payload["totals"]
