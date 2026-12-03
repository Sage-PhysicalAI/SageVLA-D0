"""Fit the release q01/q99 transform on a fixed source-stratified training sample."""

import argparse
import json
from pathlib import Path

import numpy as np

from windows import SourceWindows, read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--groups", type=int, default=2048)
    args = parser.parse_args()
    if args.groups < 4 or args.groups % 4:
        parser.error("--groups must be a positive multiple of four")
    cfg = read(args.config)
    data = SourceWindows(cfg)
    rng = np.random.default_rng(cfg["seed"])
    values = []
    for name in data.names:
        count = args.groups // (2 if name == "RH20T" else 4)
        for i in sorted(rng.choice(len(data.sources[name]["valid"]), count, replace=False)):
            values.append(data.sample(name, i, images=False).reshape(-1, 13))
        print(f"{name}: {count} groups", flush=True)
    low, high = np.quantile(np.concatenate(values), [0.01, 0.99], axis=0)
    with args.output.open("x") as f:
        json.dump(
            dict(
                format="sagevla-d0-sys0-pretrain-quantiles-v1",
                seed=cfg["seed"],
                groups=args.groups,
                windows=args.groups * 4,
                q01=low.tolist(),
                q99=high.tolist(),
            ),
            f,
        )


if __name__ == "__main__":
    main()
