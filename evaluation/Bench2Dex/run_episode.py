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
    parser.add_argument("--generalization-profile", "--channel", dest="channel", choices=("none", "cov_only", "inv_only", "inv_cov"), default="none")
    parser.add_argument("--port", type=int, default=19020)
    parser.add_argument("--start-episode", type=int, default=1)
    parser.add_argument("--episodes", type=int, default=1)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset-root", type=Path, help="Official teleopdata/dataset directory")
    source.add_argument("--anchor-root", type=Path, help="Legacy root containing one HDF5 directory per task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.start_episode <= args.start_episode + args.episodes - 1 <= 50):
        parser.error("Requested episodes must lie between 1 and 50")
    row = rows[args.task_id]
    bench = Path(os.environ["BENCH2DEX_ROOT"]).resolve(strict=True)
    scene = Path("scenes") / (row["task"] + ".yaml")
    installed = yaml.safe_load((bench / scene).read_text())
    if installed != yaml.safe_load((HERE / scene).read_text()):
        raise ValueError(f"Installed scene differs from the released scene: {scene}")
    budget = math.ceil(float(installed["metrics"]["expert_time_step"]) * 1.5 / 3)
    anchor = None
    if args.channel != "inv_cov":
        if args.dataset_root:
            anchor = args.dataset_root / row["task"] / "replay-generalization"
        elif args.anchor_root:
            anchor = args.anchor_root / row["task"]
        else:
            parser.error("--dataset-root or --anchor-root is required for this channel")
        anchor = anchor.resolve(strict=True)
    runner = HERE / "code/run_d0_policy.py"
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
    if anchor is not None:
        cmd.extend(["--anchor-dir", str(anchor)])
    if row["vendor"] == "vendor_310k_completion":
        cmd[1] = str(HERE / "code/run_rpc_parallel_viewport_r4.py")
        cmd.extend(["--device", "cuda:0"])
    os.chdir(bench)
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
