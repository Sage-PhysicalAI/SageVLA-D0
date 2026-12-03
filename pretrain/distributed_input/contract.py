"""Full accepted step5000 recovery to64; retain stopped issued-input cost."""
from lerobot.datasets.pretraining_layout import asset_name, identifier

from pathlib import Path
import json, os

ROOT = Path(__file__).resolve().parent
M1 = ROOT.parent
Q = Path(os.environ["D0_TRAIN_QC_ROOT"])
R = Q / asset_name("trajectory_runtime")
BASE = os.environ["D0_A15_BASE"]
RESERVE = 4334695743488
SLOT = 32 * 2**30
CONTROL = 2**30
STEPS = 600000
SAVE_EVERY = 5000
VERSIONS = dict(
    ce_workspace=identifier("tiled-fp32-cross-entropy"),
    state_action=identifier("state98-action98-rotation6d"),
    meta=identifier("trajectory-metadata-98d"),
    condition=identifier("tokenized-state"),
    m1=identifier("vision-language-224px-650-tokens"),
    data=identifier("standard-98d-samples"),
    storage=identifier("packed-trajectories-mounted-vision-language-data"),
    m1_index=identifier("vision-language-row-index"),
    sampler=identifier("mixed-64x4"),
    checkpoint=identifier("mixed-training-checkpoint"),
    alignment=identifier("aligned-state-action-cross-entropy"),
    trajectory=identifier("original-trajectory-windows"),
    teacher="strict-independent-Wan2.2-TI2V-5B",
    base=BASE,
    trajectory_truncation=identifier("protected-prefix-fast-tail-1536"),
)
RECIPE = dict(
    ce_workspace=identifier("tiled-fp32-cross-entropy"),
    world_size=64,
    microbatch=4,
    accum=1,
    gbs=256,
    vqa_fraction=[15, 100],
    total_steps=STEPS,
    checkpoint_every=SAVE_EVERY,
    start_step=5000,
    base=BASE,
    initialization="official-base-weights-only",
    resume_checkpoint=str(M1 / asset_name("checkpoints/005000/checkpoint.pt")),
    logical_rng_lanes=64,
    drained_save_boundary=True,
    optimizer=dict(
        name="AdamW", lr=5e-5, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.01
    ),
    scheduler=dict(
        kind="stock-cosine-decay",
        warmup=2000,
        decay_steps=600000,
        peak_lr=5e-5,
        decay_lr=5e-5,
    ),
    tokenize_state=True,
    gradient_checkpointing=False,
    trajectory_max_length=1536,
    m1_max_length=650,
    trajectory_truncation=identifier("protected-prefix-fast-tail-1536"),
    fast_clipping=False,
    task_loss_reduction="subset_mean_with_98d_masks",
    camera_resize="native_aspect_pad",
    route_start=39105,
    seed=2026101522,
    workers=4,
    prefetch=2,
    pending_bound=9,
    checkpoint_slot_bound_bytes=SLOT,
    control_bound_bytes=CONTROL,
    archive_count=120,
    archive_bytes_bound=120 * (SLOT // 2),
    versions=VERSIONS,
    job_timeout_seconds=3888000,
)


def atomic(path, value, exclusive=False):
    path = Path(path)
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(data) > 2**20:
        raise ValueError("small control bound")
    if exclusive:
        with path.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    else:
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(path)


def capacity(path=ROOT, remaining_saves=120):
    fs = os.statvfs(path)
    needed = RESERVE + SLOT + CONTROL + remaining_saves * (SLOT // 2)
    if fs.f_bavail * fs.f_frsize < needed or fs.f_favail < 20000 + 2048:
        raise ValueError("reserved capacity/inode admission failed")
    return dict(
        available_bytes=fs.f_bavail * fs.f_frsize,
        available_inodes=fs.f_favail,
        required_bytes=needed,
        reserve_bytes=RESERVE,
        no_source_scan=True,
    )


def require_recipe(value):
    if value != RECIPE:
        raise ValueError("formal recipe is immutable")


def control_budget(root=ROOT):
    count = 0
    size = 0
    for path in Path(root).iterdir():
        if path.name in ("slots", "checkpoints"):
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError("unexpected formal control object")
        count += 1
        size += path.stat().st_size
        if count > 2048 or size > CONTROL:
            raise ValueError("1GiB control budget")
    return dict(files=count, bytes=size, bound_bytes=CONTROL)
