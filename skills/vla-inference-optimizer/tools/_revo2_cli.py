"""Explicit resource bindings for Revo2 tools; no model or GPU imports."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MODELS = ("revo2_base", "revo2_force")
RESOURCE_FIELDS = ("target", "source", "checkpoint", "vlm_path")
SERVICE_ENTRY = Path("EmbodiedDeployment/playground/policy/internvla_a15_server.py")


def directory(value):
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise argparse.ArgumentTypeError(f"directory does not exist: {path}")
    return path


def file_path(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"file does not exist: {path}")
    return path


def output_path(value):
    path = Path(value).expanduser().resolve()
    if path.exists() and not path.is_dir():
        raise argparse.ArgumentTypeError(f"output must be a directory: {path}")
    return path


def add_model_arguments(parser):
    parser.add_argument('--model', choices=MODELS, required=True)
    for name, help_text in (
        ('target', 'External deployment checkout containing the Revo2 service entry'),
        ('source', 'Checkpoint-matched Python source directory actually imported'),
        ('checkpoint', 'Checkpoint directory passed to the native policy loader'),
        ('vlm-path', 'Local VLM config, processor and tokenizer resource directory'),
    ):
        parser.add_argument('--' + name, type=directory, required=True, help=help_text)


def parse_model_arguments(parser, argv=None):
    args = parser.parse_args(argv)
    validate_execution_arguments(parser, args)
    if not (args.target / SERVICE_ENTRY).is_file():
        parser.error(f'--target is missing the Revo2 service entry: {args.target / SERVICE_ENTRY}')
    return args


def validate_execution_arguments(parser, args):
    for name, minimum, maximum in (('samples', 1, None), ('warmups', 0, None), ('port', 1, 65535)):
        value = getattr(args, name, None)
        if value is not None and (value < minimum or (maximum is not None and value > maximum)):
            parser.error(f'--{name} must be >= {minimum}' + (f' and <= {maximum}' if maximum else ''))


def model_arguments(args):
    """Forward every model binding to a fresh subprocess, including its assets."""
    result = ['--model', args.model]
    for name in RESOURCE_FIELDS:
        result.extend(('--' + name.replace('_', '-'), str(getattr(args, name))))
    return result


def load_runs(path, *, resources):
    """Paths in a batch/delivery manifest are relative to that manifest."""
    path = file_path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or set(data) != {'runs'}:
        raise ValueError('run manifest must be an object containing only "runs"')
    if not isinstance(data['runs'], list) or not data['runs']:
        raise ValueError('run manifest must contain a nonempty runs list')
    runs = []
    models, outputs = set(), set()
    for index, entry in enumerate(data['runs']):
        label = f'runs[{index}]'
        required = {'model', 'output'} | (set(RESOURCE_FIELDS) if resources else set())
        allowed = {'model', 'output', *RESOURCE_FIELDS}
        if not isinstance(entry, dict) or not required <= entry.keys():
            raise ValueError(f'{label} requires: {", ".join(sorted(required))}')
        if entry.keys() - allowed:
            raise ValueError(f'{label} unknown fields: {sorted(entry.keys() - allowed)}')
        if entry['model'] not in MODELS or entry['model'] in models:
            raise ValueError(f'{label} requires a distinct model from {MODELS}')
        values = {'model': entry['model']}
        for name in ('output', *RESOURCE_FIELDS):
            if name not in entry or (not resources and name != 'output'):
                continue
            if not isinstance(entry[name], str) or not entry[name].strip():
                raise ValueError(f'{label}.{name} must be a nonempty path string')
            candidate = Path(entry[name]).expanduser()
            try:
                values[name] = directory(candidate if candidate.is_absolute() else path.parent / candidate)
            except argparse.ArgumentTypeError as error:
                raise ValueError(f'{label}.{name}: {error}') from error
        if values['output'] in outputs:
            raise ValueError(f'{label}.output duplicates another run directory')
        if resources and not (values['target'] / SERVICE_ENTRY).is_file():
            raise ValueError(f'{label}.target is missing {SERVICE_ENTRY}')
        models.add(values['model'])
        outputs.add(values['output'])
        runs.append(argparse.Namespace(**values))
    return runs


def parse_runs(parser, args, *, resources):
    try:
        return load_runs(args.runs, resources=resources)
    except (ValueError, OSError, argparse.ArgumentTypeError) as error:
        parser.error(str(error))


def artifact_path(path):
    """Keep local references relative; retain explicit paths for external runs."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stats(samples):
    import numpy as np

    return dict(samples_ms=samples, n=len(samples), p50=float(np.median(samples)),
                p95=float(np.percentile(samples, 95)), max=float(np.max(samples))) if samples else {}
