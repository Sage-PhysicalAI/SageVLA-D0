import argparse
import hashlib
import json
from pathlib import Path

import yaml

from _bootstrap import ROOT
from vla_inference.validation.reporting import GATES, STAGES, TIMINGS_V2


def freeze_knowledge():
    files = {}
    for resource in ('SKILL.md', 'agents', 'references', 'src', 'scripts', 'tools'):
        resource_path = ROOT / resource
        paths = [resource_path] if resource_path.is_file() else sorted(resource_path.rglob('*'))
        for path in paths:
            if (path.is_file() and not path.is_symlink() and '__pycache__' not in path.parts
                    and path.suffix in ('.py', '.md', '.yaml', '.json')):
                files[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'scope': 'Active knowledge and code only; archives and prior experiments excluded',
            'files': files}


def initialize(output, *, model, model_root, source_root, mode='optimization'):
    output = Path(output)
    if mode not in ('optimization', 'readaptation'):
        raise ValueError('Unknown experiment mode')
    if not Path(model_root).is_dir() or not Path(source_root).is_dir():
        raise ValueError("model-root and source-root must be existing directories")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite an existing experiment")
    output.mkdir(parents=True, exist_ok=True)
    config = {"schema_version": 2, "model": model, "mode": mode, "toolkit_root": str(ROOT),
              "model_root": str(Path(model_root).resolve()),
              "source_root": str(Path(source_root).resolve()),
              "provenance_status": "pending", "checkpoint_manifest": None,
              "source_manifest": None, "input_manifest": None,
              "tolerances": None, "minimum_gain_fraction": None}
    if mode == 'readaptation':
        knowledge = json.dumps(freeze_knowledge(), indent=2) + '\n'
        (output / 'knowledge_manifest.json').write_text(knowledge)
        config['knowledge_manifest'] = {
            'path': 'knowledge_manifest.json',
            'sha256': hashlib.sha256(knowledge.encode()).hexdigest(),
        }
        config['history_policy'] = 'Archived adapters, accepted selections, plans, gold and timings excluded'
        comparisons = {
            'status': 'pending', 'fresh_native_gold_required': True,
            'criteria': {'numerical_tolerance': None, 'minimum_gain': None,
                         'repeats': None, 'experiment_budget': None},
            'groups': [
                {'id': 'native', 'status': 'pending', 'purpose': 'Independent native oracle'},
                {'id': 'structural_control', 'status': 'pending',
                 'purpose': 'Freshly adapted Graph/structure, new operator recipes disabled'},
                {'id': 'candidate_library', 'status': 'pending',
                 'purpose': 'Same structural adapter, independent new-operator ablations'},
                {'id': 'integrated', 'status': 'pending',
                 'purpose': 'Newly selected combination and actual service acceptance'},
            ],
            'knowledge_control': {'status': 'not_measured', 'control_version': None,
                                  'note': 'Separate contexts and equal budgets required for search-efficiency claims'},
        }
        (output / 'comparison.yaml').write_text(yaml.safe_dump(comparisons, sort_keys=False))
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    stages = {}
    for stage in STAGES:
        stages[stage] = {"status": "pending", "baseline_ref": None, "changes": [],
                         "numerics": {"passed": False, "evidence": None},
                         "gates": {key: {"passed": False, "evidence": None}
                                   for key in GATES[stage]},
                         "timings": {key: {"method": None, "boundary": None, "samples_ms": []}
                                     for key in TIMINGS_V2},
                         "evidence_files": [], "execution": {}, "bottleneck_profile": {},
                         "optimization_outcome": {"status": "pending"}}
    (output / "results.json").write_text(json.dumps({"schema_version": 2, "model": model,
                                                   "stages": stages}, indent=2) + "\n")
    (output / "candidates.yaml").write_text("schema_version: 1\ncandidates: []\n")
    (output / "report.md").write_text(
        "# Optimization run\n\nStatus: pending. No measurements have been made.\n\n"
        "Complete architecture.md, operators.yaml, provenance, profiles, numerical "
        "reports, all stage timing boundaries, final config and rollback evidence.\n")


def main():
    parser = argparse.ArgumentParser(description="Create pending run records, without claiming a baseline.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument('--mode', choices=('optimization', 'readaptation'), default='optimization')
    args = parser.parse_args()
    initialize(args.output, model=args.model, model_root=args.model_root, source_root=args.source_root, mode=args.mode)
    print(args.output)


if __name__ == "__main__":
    main()
