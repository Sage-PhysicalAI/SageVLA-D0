"""Build a historical evidence index and bundle only small, hash-matching artifacts."""
import argparse
import json
from pathlib import Path

from _bootstrap import ROOT
from vla_inference.validation.evidence import build_index, compact, sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--history-root', type=Path, required=True)
    p.add_argument('--bundle-max-bytes', type=int, default=512 * 1024)
    args = p.parse_args()
    if args.bundle_max_bytes < 0:
        p.error('--bundle-max-bytes must be nonnegative')
    index = build_index(ROOT, args.source_root, args.history_root, bundle_max_bytes=args.bundle_max_bytes)
    destination = ROOT / 'evidence'
    summaries = {}
    for key, artifact in index['artifacts'].items():
        if artifact['status_at_index'] != 'verified':
            continue
        locator = artifact['locator']
        path = Path(index['roots'][locator['root']]) / locator['path']
        if path.suffix == '.json' and ('ablations' in path.name or 'decisions' in path.name):
            summaries[key] = dict(source_sha256=artifact['expected_sha256'], source_locator=locator,
                                  role='Derived summary; not a replacement for raw evidence',
                                  data=compact(json.loads(path.read_text())))
    (destination/'performance-summaries.json').write_text(json.dumps(summaries, indent=2) + '\n')
    index['derived_summaries'].append(dict(path='evidence/performance-summaries.json',
        sha256=sha256(destination/'performance-summaries.json'), source_artifacts=list(summaries),
        role='Derived overview, not raw measurements or new acceptance'))
    (destination/'index.json').write_text(json.dumps(index, indent=2) + '\n')
    print(json.dumps(index['summary'], indent=2))


if __name__ == '__main__':
    main()
