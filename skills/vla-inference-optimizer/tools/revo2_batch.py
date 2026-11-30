"""Run explicitly configured Revo2 jobs serially on the shared GPU."""

import argparse
from datetime import datetime, timezone
import json
import subprocess
import sys

from _revo2_cli import ROOT, file_path, output_path, parse_runs, model_arguments, save, validate_execution_arguments


def build_commands(args, runs):
    commands = []
    for run in runs:
        common = [*model_arguments(run), '--output', str(run.output),
                  '--samples', str(args.samples), '--warmups', str(args.warmups),
                  '--port', str(args.port)]
        if args.phase == 'probes':
            for partition in ('vision', 'vlm', 'loop'):
                commands.append((run.model, partition, [sys.executable,
                    str(ROOT / 'tools/revo2_trials.py'), *common,
                    '--capture-attempt', partition]))
        else:
            part = {'final': 'all', 'witness': 'witness', 'shapes': 'shapes',
                    'services': 'process-service'}[args.phase]
            commands.append((run.model, args.phase, [sys.executable,
                str(ROOT / 'tools/revo2_accept.py'), *common, '--part', part]))
    return commands


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', type=file_path, required=True, help='JSON run manifest; paths relative to this file')
    p.add_argument('--output', type=output_path, required=True, help='Batch logs and command records directory')
    p.add_argument('--phase', choices=('final', 'witness', 'shapes', 'probes', 'services'), required=True)
    p.add_argument('--samples', type=int, default=50)
    p.add_argument('--warmups', type=int, default=10)
    p.add_argument('--port', type=int, default=18851)
    p.add_argument('--dry-run', action='store_true', help='Print commands without creating files or launching jobs')
    args = p.parse_args()
    validate_execution_arguments(p, args)
    runs = parse_runs(p, args, resources=True)
    commands = build_commands(args, runs)
    if args.dry_run:
        print(json.dumps([dict(model=model, phase=name, command=cmd)
                          for model, name, cmd in commands], indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for model, name, cmd in commands:
        row = dict(model=model, phase=name, command=cmd, started=datetime.now(timezone.utc).isoformat())
        path = args.output / f'{args.phase}_{model}_{name}.log'
        print('BATCH_START', model, name, str(path), flush=True)
        with path.open('w') as log:
            result = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        row.update(exit_code=result.returncode, finished=datetime.now(timezone.utc).isoformat(), log=str(path))
        records.append(row)
        save(args.output / f'{args.phase}_commands.json', records)
        print('BATCH_END', model, name, result.returncode, flush=True)
    if any(row['exit_code'] for row in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
