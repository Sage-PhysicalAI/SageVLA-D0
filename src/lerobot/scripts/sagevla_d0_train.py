"""Train SageVLA D0 with one or eight CUDA ranks."""

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from lerobot.datasets.sagevla_d0.dataset import PreparedDataset, collate_samples
from lerobot.datasets.sagevla_d0.episodes import digest
from lerobot.datasets.utils import load_json
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.sagevla_d0 import checkpoint
from lerobot.policies.sagevla_d0.sampling import RepeatedEpochShard
from lerobot.policies.sagevla_d0.sys0 import SageVLAD0
from lerobot.policies.sagevla_d0.sys1 import SageVLAD0Sys1
from lerobot.policies.sagevla_d0.system import TrainingSystem
from lerobot.utils.random_utils import set_seed

DEFAULTS = {
    "sys1": {"steps": 60000, "batch_size": 1, "accumulation": 1},
    "sys0": {"steps": 40000, "batch_size": 6, "accumulation": 1},
    "joint": {"steps": 80000, "batch_size": 3, "accumulation": 2},
}


def _worker(_worker_id):
    torch.set_num_threads(1)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


def _loader(dataset, rank, world, recipe, start, stop):
    count = len(dataset) // world * world
    sampler = RepeatedEpochShard(
        count,
        rank,
        world,
        recipe["batch_size"] * recipe["accumulation"],
        stop,
        start=start,
        seed=recipe["seed"],
    )
    workers = recipe["workers"]
    return DataLoader(
        dataset,
        sampler=sampler,
        batch_size=recipe["batch_size"],
        num_workers=workers,
        multiprocessing_context="spawn" if workers else None,
        persistent_workers=bool(workers),
        worker_init_fn=_worker,
        generator=torch.Generator().manual_seed(recipe["seed"] + rank),
        pin_memory=True,
        collate_fn=collate_samples,
    )


def _schedule(step, *, warmup, decay, floor):
    update = step + 1
    if update <= warmup:
        return update / warmup
    fraction = min(1, (update - warmup) / max(1, decay - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * fraction))


def _optimizer(system, recipe):
    stage = system.stage
    groups, schedules = [], []
    branches = (("sys1", system.sys1), ("sys0", system.sagevla_d0))
    for name, module in branches:
        if stage not in (name, "joint"):
            continue
        frozen_stage = stage == "sys0"
        peak = 1e-4 if frozen_stage else 5e-5
        groups.append(
            {
                "name": name,
                "params": [p for p in module.parameters() if p.requires_grad],
                "lr": peak,
                "betas": (0.9, 0.95 if name == "sys1" else 0.999),
            }
        )
        floor = 1e-6 if stage == "joint" and name == "sys0" else 5e-6
        schedules.append(
            partial(
                _schedule,
                warmup=2000 if name == "sys1" else 1000,
                decay=80000 if frozen_stage else recipe["steps"],
                floor=floor / peak,
            )
        )
    optimizer = torch.optim.AdamW(groups, eps=1e-8, weight_decay=0.01)
    if stage == "sys1":
        scheduler = CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=2000,
            num_decay_steps=60000,
            peak_lr=5e-5,
            decay_lr=5e-6,
        ).build(optimizer, recipe["steps"])
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedules)
    return optimizer, scheduler


def _collective_check(value, message):
    failure = ~value
    if dist.is_initialized():
        dist.all_reduce(failure, op=dist.ReduceOp.MAX)
    if failure.item():
        raise RuntimeError(message)


def _reduce_gradients(parameters, device, world):
    complete = all(p.grad is not None for p in parameters)
    _collective_check(torch.tensor(complete, device=device), "Missing trainable gradients")
    groups = {}
    for parameter in parameters:
        groups.setdefault(parameter.grad.dtype, []).append(parameter.grad)
    for gradients in groups.values():
        batch, size = [], 0
        for gradient in gradients:
            if batch and size + gradient.numel() > 16 * 1024 * 1024:
                _reduce_bucket(batch, world)
                batch, size = [], 0
            batch.append(gradient)
            size += gradient.numel()
        _reduce_bucket(batch, world)


def _reduce_bucket(gradients, world):
    flat = torch.cat([g.reshape(-1) for g in gradients])
    _collective_check(torch.isfinite(flat).all(), "Nonfinite gradient")
    if world > 1:
        flat.div_(world)
        dist.all_reduce(flat)
        for original, reduced in zip(gradients, flat.split([g.numel() for g in gradients]), strict=True):
            original.copy_(reduced.view_as(original))


def _broadcast(value, rank):
    if not dist.is_initialized():
        return value
    values = [value if rank == 0 else None]
    dist.broadcast_object_list(values, src=0)
    return values[0]


def _build(config, stage, mode, dataset, device):
    assets = config["assets"]
    sys1 = SageVLAD0Sys1(assets["qwen"], str(device))
    source = Path(assets["trained_sys1" if stage == "sys0" else "pretrain_sys1"])
    step = sys1.load_student(source, layout=dataset.layout if stage == "sys0" else None)
    sagevla_d0 = None
    if stage != "sys1":
        quantiles = [torch.as_tensor(x, device=device) for x in dataset.pose_quantiles]
        sagevla_d0 = SageVLAD0(sys1.text_model.config, *quantiles, arm_slots=dataset.layout.arm_slots).to(
            device
        )
        if initial := assets.get("sys0_initial"):
            payload = checkpoint.read_payload(initial)
            if payload.get("format") == "sagevla-d0-sys0-pretrain-ema-v1":
                if payload["statistics_sha256"] != dataset.identity["sys0_statistics"]:
                    raise ValueError("Sys0 initialization requires its full pose and wrench statistics")
            sagevla_d0.load_initial_state(payload["model"])
        else:
            sagevla_d0.initialize_expert(sys1.state_dict())
    return TrainingSystem(sys1, sagevla_d0, stage, mode), source, step


def _training_recipe(stage, training, save_resume_state):
    recipe = {
        **DEFAULTS[stage],
        "workers": 2,
        "seed": 42,
        "save_every": 5000,
        "log_every": 100,
        "save_resume_state": True,
        **training.get(stage, {}),
    }
    if save_resume_state is not None:
        recipe["save_resume_state"] = save_resume_state
    if min(recipe[key] for key in ("steps", "batch_size", "accumulation", "save_every", "log_every")) < 1:
        raise ValueError("Training counts and periods must be positive")
    if recipe["workers"] < 0:
        raise ValueError("DataLoader workers must be nonnegative")
    return recipe


def _run_identity(stage, mode, data_identity, recipe, asset_config, *, source, step, rank, world):
    assets = {"sys1_sha256": digest(source), "sys1_step": step} if rank == 0 else None
    if rank == 0 and (initial := asset_config.get("sys0_initial")) and stage != "sys1":
        assets["sys0_initial_sha256"] = digest(Path(initial))
    return {
        "stage": stage,
        "mode": mode,
        "data": data_identity,
        "assets": _broadcast(assets, rank),
        "processor": {
            name: digest(Path(asset_config["qwen"]) / name)
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json")
        },
        "world_size": world,
        "recipe": {
            k: v
            for k, v in recipe.items()
            if k not in ("save_resume_state", "save_every", "log_every", "workers")
        },
    }


def _prepare_output(output: Path, resume: Path | None, rank: int) -> Path:
    path = output / "checkpoint.pt"
    output_error = None
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=resume is not None)
            if resume and path.exists() and not path.samefile(resume):
                raise ValueError("Output already contains a different checkpoint")
        except (OSError, ValueError) as exc:
            output_error = str(exc)
    if error := _broadcast(output_error, rank):
        raise ValueError(error)
    return path


def train(args, config, rank, world, device):
    recipe = _training_recipe(args.stage, config.get("training", {}), args.save_resume_state)
    set_seed(recipe["seed"])
    dataset = PreparedDataset(config["data"], args.stage, config["assets"]["qwen"])
    if args.check_data:
        print(
            json.dumps({"samples": len(dataset), "fields": {k: list(v.shape) for k, v in dataset[0].items()}})
        )
        return
    system, source, step = _build(config, args.stage, args.mode, dataset, device)
    if args.check_weights:
        print(
            json.dumps(
                {
                    "sys1_step": step,
                    "sys1_entries": len(system.sys1.state_dict()),
                    "sys0_entries": len(system.sagevla_d0.state_dict()) if system.sagevla_d0 else 0,
                }
            )
        )
        return
    model = system.checkpoint_model()
    optimizer, scheduler = _optimizer(system, recipe)
    ema = checkpoint.JointEMA(model, 0.99) if args.stage != "sys1" else None
    identity = _run_identity(
        args.stage,
        args.mode,
        dataset.identity,
        recipe,
        config["assets"],
        source=source,
        step=step,
        rank=rank,
        world=world,
    )
    save_path = _prepare_output(args.output, args.resume, rank)
    if args.resume:
        start = checkpoint.load(
            args.resume, model, ema, optimizer, scheduler, identity=identity, device=device, rank=rank
        )
    else:
        start = 0
        set_seed(recipe["seed"] + rank)
    stop = recipe["steps"] if args.stop_after is None else min(recipe["steps"], args.stop_after)
    if stop <= start:
        raise ValueError(f"Stop step {stop} must be greater than completed step {start}")
    iterator = iter(_loader(dataset, rank, world, recipe, start, stop))
    parameters = [p for g in optimizer.param_groups for p in g["params"]]
    accumulation = recipe["accumulation"]
    for step in range(start + 1, stop + 1):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accumulation):
            batch = {k: v.to(device, non_blocking=True) for k, v in next(iterator).items()}
            for name, loss in system.losses(batch):
                _collective_check(torch.isfinite(loss.detach()), f"Nonfinite {name} loss")
                (loss / accumulation).backward()
        _reduce_gradients(parameters, device, world)
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(model)
        if rank == 0 and (step == start + 1 or step % recipe["log_every"] == 0 or step == stop):
            print(
                json.dumps({"stage": args.stage, "step": step, "last_loss": loss.detach().item()}), flush=True
            )
        if step % recipe["save_every"] == 0 or step == stop:
            checkpoint.save(
                save_path,
                model,
                ema,
                optimizer,
                scheduler,
                step=step,
                identity=identity,
                device=device,
                save_resume_state=recipe["save_resume_state"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=tuple(DEFAULTS))
    parser.add_argument("--mode", choices=("full", "ki"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--save-resume-state", action=argparse.BooleanOptionalAction, default=None)
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--check-data", action="store_true")
    check.add_argument("--check-weights", action="store_true")
    args = parser.parse_args()
    if (args.stage == "joint") != (args.mode is not None):
        parser.error("Select --mode full or ki for joint training")
    if not (args.output or args.check_data or args.check_weights):
        parser.error("Training requires --output")
    rank, world, local = (
        int(os.environ.get(key, default))
        for key, default in (
            ("RANK", "0"),
            ("WORLD_SIZE", "1"),
            ("LOCAL_RANK", "0"),
        )
    )
    if world not in (1, 8):
        parser.error("Expected eight ranks for distributed training or one rank for smoke tests")
    if args.check_data and world != 1:
        parser.error("Use one process for --check-data")
    device = torch.device("cuda", local) if not args.check_data else torch.device("cpu")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    try:
        train(args, load_json(args.config), rank, world, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
