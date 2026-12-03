"""Formal elastic logical64 training; 64 physical ranks, one BS4 microstep."""

import datetime
import gc
import json
import os
import socket
import sys
import time
import traceback
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT.parent), str(ROOT.parent / "multimodal_batches"), str(ROOT.parents[1] / "src")]
from lerobot.datasets.pretraining_layout import asset_name
from contract import RECIPE, VERSIONS, R, atomic, capacity, require_recipe

RANK = int(os.environ.get("RANK", "0"))
LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
started = time.monotonic()


def stage(name, **extra):
    atomic(
        ROOT / f"RANK{RANK}_STAGE.json",
        dict(rank=RANK, stage=name, timestamp=time.time(), seconds=time.monotonic() - started, **extra),
    )


def sequence_counts(audits):
    m = [a["sequence"] for a in audits if a["kind"] == "m1"]
    t = [a["trajectory_sequence"] for a in audits if a["kind"] == "trajectory"]
    assert all(a["protected_prefix_complete"] and not a["synthetic_eos"] for a in t)
    return [
        len(m),
        sum(a["truncated"] for a in m),
        sum(a["zero_label_due_to_truncation"] for a in m),
        sum(a["full_tokens"] for a in m),
        sum(a["supervised_tokens"] for a in m),
        len(t),
        sum(a["truncated"] for a in t),
        sum(a["full_tokens"] for a in t),
        sum(a["kept_tokens"] for a in t),
        sum(a["full_fast_tokens"] for a in t),
        sum(a["kept_fast_tokens"] for a in t),
    ]


def main():
    import torch
    import torch.distributed as dist
    from model import setup, build

    require_recipe(json.loads((ROOT / "RECIPE.json").read_text()))
    assert json.loads((ROOT / "PREPARED.json").read_text())["formal_launch_admitted"]
    world, accum = RECIPE["world_size"], RECIPE["accum"]
    assert world * accum == 64 and RECIPE["microbatch"] == 4
    capacity(remaining_saves=80)
    torch.set_num_threads(8)
    torch.cuda.set_device(LOCAL)
    setup()
    sys.path[:0] = [str(ROOT), str(R / asset_name("sampling")), str(R / asset_name("checkpoint_runtime"))]
    from stream import Stream, original
    from sampling import ProductionSampler
    from alignment import scheduler
    from checkpoint import write_verified, restore_payload
    from mixed_input64 import loader
    from source_service import SourcePool
    from source_metrics import SourceMetrics

    sys.path.insert(0, str(R / asset_name("trajectory_workers")))
    from reducer import reduce_gradients

    sys.path.insert(0, str(ROOT))
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=1800))
    assert dist.get_world_size() == world and torch.cuda.device_count() == 8
    assert "A800" in torch.cuda.get_device_name(LOCAL)
    peers = [None] * world
    dist.all_gather_object(peers, dict(rank=RANK, local=LOCAL, host=socket.gethostname()))
    assert {p["rank"] for p in peers} == set(range(world))
    assert len({p["host"] for p in peers}) == world // 8
    for host in {p["host"] for p in peers}:
        assert {p["local"] for p in peers if p["host"] == host} == set(range(8))
    if RANK == 0:
        atomic(ROOT / "TOPOLOGY.json", dict(passed=True, peers=peers, world=world), True)
    atomic(
        ROOT / f"RANK{RANK}_INTENT.json",
        dict(
            rank=RANK,
            timestamp=time.time(),
            fresh_base=RECIPE["resume_checkpoint"] is None,
            versions=VERSIONS,
        ),
        True,
    )
    policy, report = build(stage)
    assert report["ce_workspace"] == VERSIONS["ce_workspace"]
    assert report["alignment_version"] == VERSIONS["alignment"]
    assert report["cuda_complete_load"] and report["base_tensors"] == 950
    assert not report["old_project_checkpoint_loaded"] and not report["optimizer_loaded"]
    policy.train()
    named = [(n, p) for n, p in policy.named_parameters() if p.requires_grad]
    assert len(named) == 949
    opt = torch.optim.AdamW([p for _, p in named], lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    sched = scheduler(opt)
    assert not opt.state and sched.last_epoch == 0
    atomic(
        ROOT / f"RANK{RANK}_BASE_INIT.json",
        dict(
            report, rank=RANK, fresh_step0=RECIPE["resume_checkpoint"] is None, adam_entries=0, recipe=RECIPE
        ),
        True,
    )
    loader_rng = torch.Generator().manual_seed(42)
    lanes = []
    for logical_rank in range(RANK, 64, world):
        torch.manual_seed(RECIPE["seed"] + logical_rank)
        torch.cuda.manual_seed(RECIPE["seed"] + logical_rank)
        lanes.append(
            dict(
                rank=logical_rank, cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(LOCAL), pending=0
            )
        )
    start_step, totals = 0, [0] * 11
    if RECIPE["resume_checkpoint"] is not None:
        start_step, state, lanes, totals = restore_payload(
            RECIPE["resume_checkpoint"], policy, opt, sched, RANK, loader_rng
        )
        assert start_step == RECIPE["start_step"]
        from recovery import validate_handoff_state

        state = validate_handoff_state(state, ROOT)
        atomic(
            ROOT / f"RANK{RANK}_RESTORED.json",
            dict(
                passed=True,
                step=start_step,
                logical_ranks=[s["rank"] for s in lanes],
                full_state=True,
                sampler_failed_batches_skipped=json.loads((ROOT / "FRONTIER_CAPTURE.json").read_text())[
                    "failed_issued_batches"
                ],
                consumed_route=state["step"],
                model_entries=len(policy.state_dict()),
                adam_entries=len(opt.state),
                scheduler_epoch=sched.last_epoch,
                checkpoint=RECIPE["resume_checkpoint"],
            ),
            True,
        )
    else:
        state = json.loads((ROOT / "START_STATE.json").read_text())
        assert state["step"] == state["route_origin"] == RECIPE["route_start"]
        assert state["trajectory"]["origin"] == json.loads((ROOT / "PREPARED.json").read_text())["origin"]
    sampler = ProductionSampler.restore(state, original(state["trajectory"]))
    recent = deque(maxlen=32)
    source_metrics = SourceMetrics()
    train_started = time.monotonic()
    last_save_seconds = 0.0
    handoff = False
    step = start_step
    while step < RECIPE["total_steps"]:
        segment = min(
            RECIPE["checkpoint_every"] - step % RECIPE["checkpoint_every"], RECIPE["total_steps"] - step
        )
        diagnostic_root = Path(os.environ['PT_FORMAL_TELEMETRY']) / 'stall-segments' / f'S{step}'
        if LOCAL == 0:
            diagnostic_root.mkdir(mode=0o700)
        os.environ['PT_STALL_ROOT'] = str(diagnostic_root)
        pool = SourcePool(Path(os.environ["PT_FORMAL_TELEMETRY"]) / "trajectory_adapter") if LOCAL == 0 else None
        if pool is not None:
            pool.start()
        dist.barrier()
        stream = Stream(sampler, RANK, ROOT, segment, world)
        dl = loader(stream, loader_rng)
        parent_rng = torch.get_rng_state().clone()
        iterator = iter(dl)
        assert torch.equal(parent_rng, torch.get_rng_state())
        workers, closed = list(iterator._workers), {}
        try:
            for _ in range(segment):
                step += 1
                update_start = time.monotonic()
                data_seconds = compute_seconds = 0.0
                kinds, counts = [], [0] * 11
                global_loss = torch.zeros((), device="cuda", dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                for micro, lane in enumerate(lanes):
                    if step == start_step + 1 or step % 100 == 0:
                        stage("next_mixed_batch", optimizer_step=step - 1, micro=micro)
                    begin = time.monotonic()
                    value = next(iterator)
                    data_seconds += time.monotonic() - begin
                    assert value["collate_calls"] == 1
                    stream.verify(value["audits"])
                    source_metrics.observe(value["audits"])
                    assert all(
                        a["annotationlib_worker_cache"]["resolutions"] == 1
                        for a in value["audits"]
                        if a.get("adapter") != "trajectory_adapter"
                    )
                    if value["closed"] is not None:
                        assert value["closed"]["passed"] and value["worker"] not in closed
                        closed[value["worker"]] = value["closed"]
                    batch = {k: v.to(torch.device("cuda", LOCAL)) for k, v in value["batch"].items()}
                    torch.set_rng_state(lane["cpu"])
                    torch.cuda.set_rng_state(lane["cuda"], LOCAL)
                    torch.cuda.synchronize()
                    begin = time.monotonic()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss, _row = policy(batch)
                    assert torch.isfinite(loss)
                    (loss / accum).backward()
                    torch.cuda.synchronize()
                    compute_seconds += time.monotonic() - begin
                    lane["cpu"], lane["cuda"] = torch.get_rng_state(), torch.cuda.get_rng_state(LOCAL)
                    global_loss += loss.detach().float() / accum
                    counts = [a + b for a, b in zip(counts, sequence_counts(value["audits"]))]
                    kinds.extend(a["kind"] for a in value["audits"])
                    stream.finish_micro(value["audits"], step, micro)
                    del batch, value, loss, _row
                sync = reduce_gradients(named)
                assert sync["used_parameters"] == 949 and sync["reduction_cycles_per_update"] == 1
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for _, p in named)
                norm = torch.nn.utils.clip_grad_norm_([p for _, p in named], 1.0, error_if_nonfinite=True)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                dist.all_reduce(global_loss)
                global_loss /= world
                tally = torch.tensor(counts, device="cuda", dtype=torch.long)
                dist.all_reduce(tally)
                counts = tally.tolist()
                assert counts[0] + counts[5] == 256
                totals = [a + b for a, b in zip(totals, counts)]
                stream.commit(step)
                assert all(p.grad is None for p in policy.model.wan_video_model.parameters())
                torch.cuda.synchronize()
                metric = dict(
                    step=step,
                    global_loss=float(global_loss),
                    grad_norm=float(norm),
                    data_seconds=data_seconds,
                    compute_seconds=compute_seconds,
                    sync_seconds=sync["seconds"],
                    step_seconds=time.monotonic() - update_start,
                    includes_input_and_h2d=True,
                    warmup=step <= 2000,
                    save_boundary=step % 5000 == 0,
                    counts=counts,
                )
                recent.append(metric)
                if step == start_step + 1:
                    atomic(
                        ROOT / f"RANK{RANK}_FIRST_UPDATE.json",
                        dict(
                            passed=True,
                            rank=RANK,
                            metric=metric,
                            base_loaded=True,
                            fresh_step0=start_step == 0,
                            local_kinds=kinds,
                            versions=VERSIONS,
                            logical_ranks=[s["rank"] for s in lanes],
                            world=world,
                            accum=accum,
                            gbs=256,
                            optimizer_entries=len(opt.state),
                            trajectory_cursor=stream.checkpoint()["trajectory"]["origin"],
                            route_step=stream.checkpoint()["step"],
                            peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved(),
                        ),
                        True,
                    )
                if step == start_step + 1 or step % 100 == 0:
                    stage("optimizer_update", optimizer_step=step, metric=metric, source_metrics=source_metrics.snapshot())
                    if RANK == 0:
                        atomic(
                            ROOT / "CURRENT.json",
                            dict(
                                optimizer_step=step,
                                timestamp=time.time(),
                                recent32=list(recent),
                                source_metrics=source_metrics.snapshot(),
                                completed_global_sequence_counts=totals[:5],
                                completed_trajectory_sequence_counts=totals[5:],
                                world=world,
                                accum=accum,
                                consumed_route_step=stream.checkpoint()["step"],
                                consumed_trajectory=stream.checkpoint()["trajectory"]["origin"],
                                m1_count=stream.checkpoint()["m1_count"],
                                window_rank=0,
                                wall_seconds=time.monotonic() - train_started,
                                updates_this_run=step - start_step,
                                last_save_seconds=last_save_seconds,
                                peak_allocated=torch.cuda.max_memory_allocated(),
                                peak_reserved=torch.cuda.max_memory_reserved(),
                            ),
                        )
            try:
                next(iterator)
            except StopIteration:
                pass
            else:
                raise ValueError("extra batch beyond drained segment")
        finally:
            iterator._shutdown_workers()
        dist.barrier()
        if pool is not None:
            pool.close()
        dist.barrier()
        if LOCAL == 0:
            from stall_probe import retain
            retain(ROOT, Path(os.environ['PT_FORMAL_TELEMETRY']) / 'stall-segments', RANK // 8)
        assert all(not p.is_alive() and p.exitcode == 0 for p in workers)
        assert set(closed) == {0, 1, 2, 3}
        from segment_phase import retire_phase_slots

        retired = retire_phase_slots(os.environ["PT_FORMAL_TELEMETRY"], RANK, workers)
        atomic(ROOT / f"RANK{RANK}_SEGMENT_CLOSED.json", dict(retired, optimizer_step=step))
        final = stream.final()
        state = stream.checkpoint()
        reference = [state if RANK == 0 else None]
        dist.broadcast_object_list(reference, src=0)
        assert state == reference[0]
        stage("save_full_state", optimizer_step=step)
        save_start = time.monotonic()
        states, generators = [None] * world, [None] * world
        dist.all_gather_object(states, lanes)
        dist.all_gather_object(generators, loader_rng.get_state())
        states = sorted([s for group in states for s in group], key=lambda s: s["rank"])
        assert [s["rank"] for s in states] == list(range(64))
        if RANK == 0:
            write_verified(
                ROOT,
                dict(
                    step=step,
                    model=policy.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    sampler=state,
                    rank_rng=states,
                    loader_rng=generators,
                    recipe=RECIPE,
                    versions=VERSIONS,
                    names=[n for n, _ in named],
                    teacher_contract=report["teacher_contract"],
                    totals=totals,
                    drained=True,
                ),
                step,
            )
        dist.barrier()
        last_save_seconds = time.monotonic() - save_start
        del states, generators, reference, dl, iterator
        gc.collect()
    atomic(
        ROOT / f"RANK{RANK}_FINAL.json",
        dict(
            final,
            rank=RANK,
            optimizer_step=step,
            handoff=handoff,
            workers=closed,
            worker_exitcodes=[p.exitcode for p in workers],
            seconds=time.monotonic() - started,
        ),
        True,
    )
    dist.barrier()
    if RANK == 0:
        atomic(
            ROOT / ("HANDOFF_READY.json" if handoff else "TRAINING_COMPLETE.json"),
            dict(
                passed=True,
                step=step,
                drained=True,
                checkpoint=str(ROOT / f"checkpoints/{step:06d}/checkpoint.pt"),
            ),
            True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        atomic(
            ROOT / f"RANK{RANK}_PRIMARY.json",
            dict(
                error_type=type(error).__name__,
                error=str(error)[:1000],
                traceback=traceback.format_exc()[-12000:],
                no_retry=True,
                timestamp=time.time(),
            ),
            True,
        )
        raise
