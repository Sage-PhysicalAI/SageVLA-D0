"""Pretrain SageVLAD0 with online guidance from frozen SageVLA-D0-Base."""

import argparse
from contextlib import nullcontext
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from lerobot.datasets.sagevla_d0.episodes import digest
from lerobot.datasets.sagevla_d0.observation import Quantiles
from lerobot.optim.schedulers import cosine_warmup_factor
from lerobot.policies.sagevla_d0 import checkpoint
from lerobot.policies.sagevla_d0.sys0 import SageVLAD0
from lerobot.policies.sagevla_d0.sys1 import SageVLAD0Sys1
from guidance import sys0_inputs, sys1_inputs, trajectory
from quota_sampler import SourceQuotaShard
from windows import SourceWindows, read


class Examples:
    def __init__(self, config, names, sizes):
        self.cfg, self.names, self.ends = config, names, np.cumsum(sizes)
        self.data = None

    def __getitem__(self, index):
        if self.data is None:
            self.data = SourceWindows(self.cfg)
        src = int(np.searchsorted(self.ends, index, side="right"))
        return self.data.sample(self.names[src], index - (self.ends[src - 1] if src else 0))

    def __len__(self):
        return int(self.ends[-1])


def make_model(text, stats, device):
    # The frozen-student adapter supplies physical relative xyz+wxyz in slots
    # 25:32. The release module's action de-normalization must be identity here.
    args = [
        torch.as_tensor(v, device=device)
        for v in (-np.ones(7), np.full(7, 2.0), stats.low[:7], stats.span[:7])
    ]
    return SageVLAD0(text, *args).to(device)


def initialize(model, path):
    payload = checkpoint.read_payload(path)
    weights = payload["model"]
    for module, prefix in (
        (model.sys0.expert, "model.qwen3_5_with_expert.action_expert."),
        (model.sys0.time_in, "model.action_time_mlp_in."),
        (model.sys0.time_out, "model.action_time_mlp_out."),
    ):
        module.load_state_dict({key: weights[prefix + key] for key in module.state_dict()}, strict=True)
    return payload.get("step")


def export(path, model, ema, step, stats_hash):
    payload = {
        "format": "sagevla-d0-sys0-pretrain-ema-v1",
        "step": step,
        "statistics_sha256": stats_hash,
        "model": model.state_dict() | ema.parameters,
    }
    tmp = path.with_suffix(".pending")
    torch.save(payload, tmp)
    tmp.replace(path)


def reload_check(path, model, ema, text, stats, args, device, stats_hash):
    payload = checkpoint.read_payload(path)
    if payload["statistics_sha256"] != stats_hash:
        raise ValueError("Wrong normalization on export")
    # Exercise the same strict initialization used by posttrain. Compare EMA
    # against the independently reloaded model, using the same cache and noise.
    model.load_state_dict(model.state_dict() | ema.parameters, strict=True)
    other = make_model(text, stats, "cpu")
    other.load_initial_state(payload["model"])
    other.to(device)

    def outputs(policy):
        actions, cache, history, target, meta, obs, ref, age = args
        ctx = policy.condition(actions, cache, history[..., 7:], obs, ref, age)
        x = target.flatten(0, 1)
        tau = x.new_full((len(x),), 0.375)
        velocity = policy.sys0.velocity(x, tau, ctx, meta.flatten(0, 1))
        with torch.random.fork_rng(devices=[device]):
            torch.cuda.manual_seed(117)
            losses = policy.sys0.flow_losses(x, ctx, meta.flatten(0, 1))
        with torch.random.fork_rng(devices=[device]):
            torch.cuda.manual_seed(117)
            full = policy(*args)
        torch.testing.assert_close(full, losses[0] + 0.3 * losses[1], rtol=0, atol=0)
        return (velocity, *losses, ctx.mask, ctx.positions)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        a, b = outputs(model), outputs(other)
    for x, y in zip(a, b, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", type=Path)
    args = ap.parse_args()
    cfg = read(args.config)
    steps = 1 if args.smoke else cfg.get("steps")
    if steps is None or steps < 1:
        raise ValueError("Set steps to a positive update budget for Sys0 pretraining")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    if world > 1:
        dist.barrier()
    torch.manual_seed(cfg["seed"])
    torch.cuda.manual_seed(cfg["seed"])
    quant = read(cfg["statistics"])
    stats = Quantiles(quant, 13)
    shash = digest(Path(cfg["statistics"]))
    frozen = SageVLAD0Sys1(cfg["qwen"], str(device)).to(device)
    vla_step = frozen.load_student(Path(cfg["vla_checkpoint"]))
    if vla_step != 350000:
        raise ValueError(f"Expected SageVLA-D0-Base at step 350000, got step {vla_step}")
    frozen.eval().requires_grad_(False)
    proc = AutoProcessor.from_pretrained(cfg["qwen"], local_files_only=True)
    model = make_model(frozen.text_model.config, stats, device)
    ae_step = initialize(model, Path(cfg["ae_checkpoint"]))
    if rank == 0:
        print(json.dumps({"ae_checkpoint_step": ae_step}, default=str), flush=True)
    wrapped = DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    ema = checkpoint.JointEMA(model, 0.99)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    per_rank = cfg["batch_per_gpu"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(cosine_warmup_factor, warmup=1000, decay=steps, floor=0.05)
    )
    prepared = Path(cfg["prepared"])
    mf = read(prepared / "prepared.json")
    names = mf["sources"]
    sizes = [len(np.load(prepared / (n + ".npy"), mmap_mode="r")) for n in names]
    samples = Examples(cfg, names, sizes)
    ident = dict(
        stage="sys0_pretrain",
        config=cfg,
        vla_step=vla_step,
        statistics_sha256=shash,
        world=world,
        prepared={
            p.name: digest(p)
            for p in [
                prepared / "prepared.json",
                prepared / "rh_action_statistics.json",
                *(prepared / (n + ".npy") for n in names),
            ]
        },
    )
    start = 0
    if args.resume:
        start = checkpoint.load(args.resume, model, ema, opt, sched, identity=ident, device=device, rank=rank)
    else:
        torch.manual_seed(cfg["seed"] + rank)
    if args.smoke:
        if world != 1 or args.resume:
            raise ValueError("Run the smoke in a fresh single-GPU process")
        offsets = np.r_[0, np.cumsum(sizes)[:-1]]
        sampler = [int(start + j) for j in range(2) for start in offsets]
        per_rank = len(sampler)
    else:
        if world * per_rank != 48:
            raise ValueError("Formal budget is 48 observation groups per update")
        total = steps * world * per_rank
        sampler = SourceQuotaShard(
            sizes,
            [total // (2 if n == "RH20T" else 4) for n in names],
            rank,
            world,
            cfg["seed"],
            skip_global=start * world * per_rank,
        )
    micro = cfg.get("microbatch", per_rank)
    if per_rank % micro:
        raise ValueError("Microbatch must divide the per-rank batch")
    workers = 0 if args.smoke else cfg.get("workers", 2)
    loader = DataLoader(
        samples,
        batch_size=micro,
        sampler=sampler,
        collate_fn=list,
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=bool(workers),
        generator=torch.Generator().manual_seed(cfg["seed"] + rank),
    )
    accumulation = per_rank // micro
    metrics = torch.zeros(2, device=device)
    step = start
    for i, batch in enumerate(loader):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            acts, cache = frozen.rollout(sys1_inputs(proc, batch, device))
            plans = trajectory(
                acts,
                np.stack([s["mean"] for s in batch]),
                np.stack([s["std"] for s in batch]),
                [s["hz"] for s in batch],
            )
        vals = (plans, cache, *sys0_inputs(batch, stats, device))
        last = (i + 1) % accumulation == 0
        with wrapped.no_sync() if world > 1 and not last else nullcontext():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, pose, wrench = wrapped(*vals, return_components=True)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            (loss / accumulation).backward()
        metrics += torch.stack((pose, wrench)).detach() / accumulation
        if not last:
            continue
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        ema.update(model)
        step += 1
        if world > 1:
            dist.all_reduce(metrics)
        if rank == 0 and (step <= 2 or step % 20 == 0 or args.smoke):
            p, w = (metrics / world).tolist()
            record = dict(
                step=step,
                pose_loss=p,
                wrench_loss=w,
                loss=p + 0.3 * w,
                grad_norm=norm.item(),
                lr=opt.param_groups[0]["lr"],
            )
            print(json.dumps(record), flush=True)
            with (args.output / "metrics.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
        metrics.zero_()
        if args.smoke or step == steps or step % cfg.get("save_every", 5000) == 0:
            if rank == 0:
                path = args.output / f"sys0_ema_{step:06d}.pt"
                export(path, model, ema, step, shash)
            if args.smoke:
                reload_check(path, model, ema, frozen.text_model.config, stats, vals, device, shash)
                print(
                    "PASS: three-source update and strict posttrain EMA reload with identical velocity and losses",
                    flush=True,
                )
            else:
                checkpoint.save(
                    args.output / "resume.pt",
                    model,
                    ema,
                    opt,
                    sched,
                    step=step,
                    identity=ident,
                    device=device,
                    save_resume_state=True,
                )
    if step != (1 if args.smoke else steps):
        raise RuntimeError("Input stream ended before budget")
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
