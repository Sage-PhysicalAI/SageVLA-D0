"""Verify indexed evidence; external artifacts are read only when requested."""
import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from vla_inference.validation.evidence import audit_index


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--index', type=Path, default=ROOT/'evidence/index.json')
    p.add_argument('--verify-external', action='store_true')
    p.add_argument('--source-root', type=Path)
    p.add_argument('--history-root', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    roots = {key: str(value) for key, value in [('source', args.source_root), ('history', args.history_root)] if value}
    report = audit_index(ROOT, json.loads(args.index.read_text()), verify_external=args.verify_external, roots=roots)
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end='')
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
