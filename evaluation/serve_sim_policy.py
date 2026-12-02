"""Launch a DexVerse or task-specific Bench2Dex policy on localhost."""
import argparse
import json
import os
from pathlib import Path
import sys

EVAL = Path(__file__).resolve().parent
ROOT = EVAL.parent
sys.path.insert(0, str(ROOT / "d0_runtime"))
from release_paths import CHECKPOINT_ROOT, QWEN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("DexVerse", "Bench2Dex"))
    parser.add_argument("--task-id", help="Two-digit Bench2Dex task ID")
    parser.add_argument("--checkpoint", type=Path, help="Override the published checkpoint")
    parser.add_argument("--port", type=int, default=19020)
    parser.add_argument("--output", type=Path, required=True, help="New directory for READY.json")
    args = parser.parse_args()
    suite = EVAL / args.benchmark
    if args.benchmark == "Bench2Dex":
        rows = json.loads((suite / "tasks.json").read_text())
        by_id = {row["task_id"]: row for row in rows}
        if args.task_id not in by_id:
            parser.error("--task-id must be one of " + ", ".join(by_id))
        row = by_id[args.task_id]
        server, vendor = suite / row["server"], suite / row["vendor"]
        checkpoint = CHECKPOINT_ROOT / row["checkpoint"]
    else:
        if args.task_id:
            parser.error("DexVerse uses one shared policy for its 19 tasks")
        server, vendor = suite / "serve98.py", suite / "vendor"
        checkpoint = CHECKPOINT_ROOT / "dexverse/checkpoint.pt"
    paths = [server.parent, vendor, suite, ROOT / "src", ROOT / "d0_runtime"]
    deps = os.environ.get("D0_POLICY_DEPS")
    if deps:
        paths += [Path(d) for d in deps.split(os.pathsep) if d]
    if os.environ.get("PYTHONPATH"):
        paths.extend(os.environ["PYTHONPATH"].split(os.pathsep))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), INTERNVLA_QWEN_PATH=str(QWEN))
    os.execve(sys.executable, [sys.executable, "-B", "-u", str(server), "--checkpoint",
              str(args.checkpoint or checkpoint), "--execute-steps", "10",
              "--port", str(args.port), "--output", str(args.output.resolve())], env)


if __name__ == "__main__":
    main()
