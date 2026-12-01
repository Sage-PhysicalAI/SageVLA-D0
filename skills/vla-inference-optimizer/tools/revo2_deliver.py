"""Freeze the final active knowledge and index independently accepted runs."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from _revo2_cli import ROOT, digest, save, stats, file_path, output_path, parse_runs
from vla_inference.validation.run_context import collect_context, render_context, sampling, read_json


def verify(parent, runs):
    commands = [[sys.executable, 'scripts/search_experiences.py', '--validate'],
                [sys.executable, '-m', 'pytest', 'tests/skill', '-q']]
    for run in runs:
        out = run.output
        commands.extend(([sys.executable, 'scripts/check_inventory.py', str(out/'operators.yaml'), '--stage', 'e'],
                         [sys.executable, 'scripts/check_report.py', str(out), '--stage', 'e'],
                         [sys.executable, 'scripts/summarize_experiment.py', str(out)]))
    records = []
    for command in commands:
        print('VERIFY_START', ' '.join(command), flush=True)
        started = datetime.now(timezone.utc).isoformat()
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                                env={**os.environ, 'PYTHONPATH': str(ROOT/'src'), 'PYTHONDONTWRITEBYTECODE': '1'})
        records.append(dict(command=command, started_utc=started,
                            finished_utc=datetime.now(timezone.utc).isoformat(), exit_code=result.returncode,
                            stdout=result.stdout, stderr=result.stderr))
        save(parent/'verification.json', dict(passed=all(row['exit_code']==0 for row in records), commands=records))
        print('VERIFY_END', command[1], result.returncode, flush=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)


def identity(out):
    original = json.loads((out/'provenance.json').read_text())
    final = json.loads((out/'acceptance/provenance.json').read_text())
    checks = {}
    for field in ('checkpoint', 'fixtures', 'noise', 'config', 'source_root', 'target', 'python'):
        checks[field] = original[field] == final[field]
    imported = {}
    for name, entry in original['imported_modules'].items():
        if name.startswith(('lerobot', 'transformers', 'fla.', 'causal_conv1d', 'vla_readaptation_native_service')):
            other = final['imported_modules'].get(name)
            imported[name] = bool(other and entry['path'] == other['path'] and entry['sha256'] == other['sha256']
                                  and digest(Path(entry['path'])) == entry['sha256'])
    checks['native_imported_files'] = bool(imported) and all(imported.values())
    checks['checkpoint_files_still_unchanged'] = all(digest(Path(path)) == sha for path, sha in final['checkpoint'].items())
    result = dict(passed=all(checks.values()), checks=checks, native_imported_files=imported,
                  baseline_manifest='provenance.json', final_manifest='acceptance/provenance.json')
    save(out/'native_identity_check.json', result)
    if not result['passed']:
        raise RuntimeError(f'Native identity changed: {out}')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=file_path, required=True, help='JSON run manifest; only model/output are needed')
    p.add_argument('--output', type=output_path, required=True, help='Delivery index and verification directory')
    args = p.parse_args()
    runs = parse_runs(p, args, resources=False)
    parent = args.output
    if any(parent == run.output for run in runs):
        p.error('--output must be distinct from individual run directories')
    parent.mkdir(parents=True, exist_ok=True)
    verify(parent, runs)
    spec = importlib.util.spec_from_file_location('readapt_initializer', ROOT/'scripts/init_experiment.py')
    sys.path.insert(0, str(ROOT/'scripts'))
    initializer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(initializer)
    knowledge = initializer.freeze_knowledge()
    knowledge['frozen_utc'] = datetime.now(timezone.utc).isoformat()
    knowledge['role'] = 'Final implementation and published evidence; initial knowledge_manifest.json remains unchanged'
    save(parent/'final_knowledge_manifest.json', knowledge)
    manifest_sha = digest(parent/'final_knowledge_manifest.json')
    rows = []
    details = {}
    for run in runs:
        model, out = run.model, run.output
        folder = os.path.relpath(out, parent)
        report = json.loads((out/'results.json').read_text())
        if not all(report['stages'][stage]['status'] == 'complete' for stage in 'abcde'):
            raise RuntimeError(f'Incomplete stages: {model}')
        identity(out)
        evidence = json.loads((out/'acceptance/witness_measurements.json').read_text())
        summary = {}
        for stage in ('a', 'e'):
            summary[stage] = {
                'model': stats([v for row in evidence[stage] for v in row['model']['wall']['samples_ms']]),
                'service': stats([v for row in evidence[stage] for v in row['service']['timing']['samples_ms']]),
            }
        if any(not value.get('samples_ms') for stage in summary.values() for value in stage.values()):
            raise ValueError(f'Missing native/final witness samples: {model}')
        speedups = {key: summary['a'][key]['p50']/summary['e'][key]['p50'] for key in ('model', 'service')}
        details[model] = dict(summary=summary, speedups=speedups, final_knowledge_manifest_sha256=manifest_sha,
                              run=folder, stage_e_source_sha256=report['stages']['e']['execution']['source_fingerprint'],
                              context=collect_context(out, model, read_json(out/'criteria.json', {})),
                              sampling={stage: sampling(evidence.get(stage, [])) for stage in ('a', 'e')})
        rows.append(f'| {model} | {summary["a"]["model"]["p50"]:.3f} | {summary["e"]["model"]["p50"]:.3f} | '
                    f'{speedups["model"]:.2f}x | {summary["a"]["service"]["p50"]:.3f} | '
                    f'{summary["e"]["service"]["p50"]:.3f} | {speedups["service"]:.2f}x |')
        save(out/'final_knowledge_manifest_ref.json', dict(path=os.path.relpath(parent/'final_knowledge_manifest.json', out), sha256=manifest_sha,
                                                         initial_manifest_sha256=digest(out/'knowledge_manifest.json')))
    save(parent/'final_summary.json', details)
    text = [
        '# Revo2: recorded delivery', '',
        'The supplied reports passed structural checks and native identity verification. '
        'The table pools the available witness samples; repeat counts and recorded warmups are shown per run.', '',
        '| Model | Native model ms | Final model ms | Speedup | Native service ms | Final service ms | Speedup |',
        '|---|---:|---:|---:|---:|---:|---:|', *rows, '',
        *[f'- [{run.model} report](<{os.path.relpath(run.output / "report.md", parent)}>)' for run in runs],
        '- [Raw-sample statistics and context](final_summary.json)', '',
    ]
    for run in runs:
        info = details[run.model]
        text += [f'## {run.model}', '', render_context(info['context']), '',
                 'Observed witness sampling: `' + json.dumps(info['sampling']) + '`.',
                 'Validation applies to the recorded run. Missing observations stay unmeasured; '
                 'no additional shape coverage, hardware motion or task success is inferred.', '']
    (parent/'README.md').write_text('\n'.join(text))
    print(json.dumps({model: item['speedups'] for model, item in details.items()}, indent=2))


if __name__ == '__main__':
    main()
