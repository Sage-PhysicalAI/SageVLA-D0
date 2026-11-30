import argparse
import json
import hashlib
from pathlib import Path

import yaml

from _bootstrap import ROOT
from vla_inference.validation.reporting import report_errors
from vla_inference.validation.inventory import inventory_errors


def main():
    parser = argparse.ArgumentParser(description="Check stage evidence structure; not a scientific proof.")
    parser.add_argument("run", type=Path)
    parser.add_argument("--stage", choices=tuple("abcde"), required=True)
    args = parser.parse_args()
    report = json.loads((args.run / "results.json").read_text())
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    ledger = yaml.load((args.run / "candidates.yaml").read_text(), Loader=loader)
    errors = report_errors(report, args.stage, ledger["candidates"])
    if report.get("schema_version", 1) >= 2:
        for stage in "abcde"[:"abcde".index(args.stage) + 1]:
            for artifact in report["stages"].get(stage, {}).get("evidence_files", []):
                path = Path(artifact.get("path", ""))
                if not path.is_absolute():
                    path = args.run / path
                if not path.is_file():
                    errors.append(f"{stage}: missing evidence artifact {path}")
                elif hashlib.sha256(path.read_bytes()).hexdigest() != artifact.get("sha256"):
                    errors.append(f"{stage}: evidence fingerprint mismatch {path}")
    inventory_path = args.run / "operators.yaml"
    if inventory_path.is_file():
        errors.extend(inventory_errors(yaml.load(inventory_path.read_text(), Loader=loader), args.stage))
    else:
        errors.append("operators.yaml with observed input/output shapes is required")
    print(json.dumps({"stage": args.stage, "passed": not errors, "errors": errors}, indent=2))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
