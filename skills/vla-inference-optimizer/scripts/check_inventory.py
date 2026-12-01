import argparse
import json
from pathlib import Path

import yaml

from _bootstrap import ROOT
from vla_inference.validation.inventory import inventory_errors


def main():
    parser = argparse.ArgumentParser(description="Check observed shapes and experience coverage per operator.")
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--stage", choices=tuple("abcde"), default="a")
    args = parser.parse_args()
    errors = inventory_errors(yaml.safe_load(args.inventory.read_text()), args.stage)
    print(json.dumps({"passed": not errors, "errors": errors}, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
