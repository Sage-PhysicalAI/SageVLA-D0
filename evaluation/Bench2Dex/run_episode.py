"""Evaluate a released single-task policy with the native Bench2Dex simulator."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import yaml

HERE = Path(__file__).resolve().parent


def main():
    rows = {r["task_id"]: r for r in json.loads((HERE / "tasks.json").read_text())}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True, choices=rows)
    parser.add_argument("--channel", choices=("none", "cov_only", "inv_only", "inv_cov"), default="none")
    parser.add_argument("--port", type=int, default=19020)
    parser.add_argument("--start-episode", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--anchor-root", type=Path, help="Directory containing extracted task directories")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.start_episode <= args.start_episode + args.episodes - 1 <= 50):
        parser.error("Requested episodes must lie between 1 and 50")
    row = rows[args.task_id]
    bench = Path(os.environ["BENCH2DEX_ROOT"]).resolve(strict=True)
    scene = Path("scenes") / (row["task"] + ".yaml")
    frozen = (HERE / scene).read_bytes()
    if (bench / scene).read_bytes() != frozen:
        raise ValueError(f"Installed scene differs from the released scene: {scene}")
    budget = math.ceil(float(yaml.safe_load(frozen)["metrics"]["expert_time_step"]) * 1.5 / 3)
    runner = bench / "run_policy.py"
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cmd = [sys.executable, str(runner), "--task", str(scene), "--policy-type", "REMOTE",
           "--policy-name", "InternVLA-D0-task" + args.task_id, "--remote-host", "127.0.0.1",
           "--remote-port", str(args.port), "--robot-key", row["robot"], "--no-active-dof",
           "--state-dim", str(row["native_state_dim"]), "--enable-rgb", "--headless",
           "--enable-generalization", "--generalization-profile", args.channel,
           "--episode-steps", str(budget), "--warmup-steps", "60", "--num-episodes",
           str(args.episodes), "--start-episode", str(args.start_episode), "--seed", "100000000",
           "--output-dir", str(out)]
    if args.channel != "inv_cov":
        if not args.anchor_root:
            parser.error("--anchor-root is required for this channel")
        cmd.extend(["--anchor-dir", str((args.anchor_root / row["task"]).resolve(strict=True))])
    if row["vendor"] == "vendor_310k_completion":
        cmd[1] = str(HERE / "code/run_rpc_parallel_viewport_r4.py")
        cmd.extend(["--device", "cuda:0"])
        os.environ.setdefault("BENCH_SIM_GPU_PROOF", str(out / "gpu.json"))
        os.environ.setdefault("BENCH_VIEWPORT_REPAIR_PROOF", str(out / "viewport.jsonl"))
    os.chdir(bench)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
