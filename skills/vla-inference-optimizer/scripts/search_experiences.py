import argparse
import json

from _bootstrap import EXPERIENCES
from vla_inference.experience import load_catalog, search


def main():
    parser = argparse.ArgumentParser(description="Search recipes; matches require target validation.")
    parser.add_argument("--root", default=str(EXPERIENCES))
    parser.add_argument("--pattern")
    parser.add_argument("--component")
    parser.add_argument("--backend", choices=("triton", "tilelang", "reference"))
    parser.add_argument("--stage", choices=("b", "c", "d"))
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if args.validate:
        print(json.dumps({"valid_entries": len(load_catalog(args.root))}))
    else:
        print(json.dumps(search(args.root, pattern=args.pattern, component=args.component,
                                backend=args.backend, stage=args.stage), indent=2))


if __name__ == "__main__":
    main()
