import argparse
import json

from _bootstrap import ROOT
from vla_inference.validation.numerics import compare_outputs


def main():
    parser = argparse.ArgumentParser(description="Compare .npy outputs with declared tolerances.")
    parser.add_argument("reference")
    parser.add_argument("candidate")
    parser.add_argument("--atol", required=True, type=float)
    parser.add_argument("--rtol", required=True, type=float)
    args = parser.parse_args()
    import numpy as np

    result = compare_outputs(np.load(args.reference, allow_pickle=False),
                             np.load(args.candidate, allow_pickle=False),
                             atol=args.atol, rtol=args.rtol)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
