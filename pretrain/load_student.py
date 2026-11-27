"""Load the complete 485k pretraining student for evaluation on one GPU."""
import argparse
import json
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "fullpool-v210-resume-v6"), str(HERE.parent / "d0_runtime")]
from model import build
from release_paths import CHECKPOINT_ROOT

SCHEMA = "m1-fullpool-v210-complete-gpfs-m1-v6"


def load_student(checkpoint):
    checkpoint = Path(checkpoint)
    receipt = json.loads(checkpoint.with_name("COMPLETE.json").read_text())
    if (receipt["passed"] is not True or receipt["step"] != 485000 or
            receipt["versions"]["checkpoint"] != SCHEMA or
            receipt["bytes"] != checkpoint.stat().st_size):
        raise ValueError("Expected the complete v6 485k checkpoint")
    policy, _ = build(lambda stage, **kw: print(stage, flush=True), single_gpu_evaluation=True)
    payload = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=False)
    state, saved = policy.state_dict(), payload["model"]
    if (payload["versions"] != receipt["versions"] or payload["step"] != 485000 or
            len(state) != 951 or state.keys() != saved.keys() or
            not policy.config.tokenize_state or hasattr(policy.model, "state_proj")):
        raise ValueError("Pretraining model contract mismatch")
    with torch.no_grad():
        for name, target in state.items():
            source = saved[name]
            if source.shape != target.shape or source.dtype != target.dtype:
                raise ValueError("Student tensor mismatch: " + name)
            target.copy_(source)
            if not torch.equal(target.cpu(), source):
                raise ValueError("Student readback mismatch: " + name)
    return policy.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_ROOT / "pretrain/485000/checkpoint.pt")
    args = parser.parse_args()
    policy = load_student(args.checkpoint)
    print(json.dumps(dict(passed=True, step=485000, student_entries=len(policy.state_dict()),
                          tokenize_state=policy.config.tokenize_state, checkpoint=str(args.checkpoint))))
