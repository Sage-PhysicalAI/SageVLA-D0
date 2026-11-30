"""Read run facts from artifacts; unknown facts stay unknown."""

import json
from pathlib import Path
import re

from .evidence import sha256


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def versions(packages):
    if not isinstance(packages, dict):
        return {}
    if 'stdout' not in packages:
        return {k: v for k, v in packages.items() if isinstance(v, str)}
    if packages.get('code') != 0:
        return {}
    return {name.lower().replace('_', '-'): version for name, version in
            re.findall(r'^([\w.-]+)==([^\s]+)$', packages['stdout'], re.M)}


def hardware(provenance):
    if provenance.get('gpu_devices'):
        return provenance['gpu_devices']
    gpu = provenance.get('gpu', {})
    if not isinstance(gpu, dict) or gpu.get('code') != 0:
        return None
    names = re.findall(r'^\|\s*\d+\s+(.+?)\s+(?:On|Off|N/A)\s*\|', gpu.get('stdout', ''), re.M)
    return [{'name': name.strip(), 'compute_capability': None} for name in names] or None


def numeric_checks(value):
    if isinstance(value, dict):
        if 'max_abs' in value and 'passed' in value:
            yield {key: value.get(key) for key in ('passed', 'max_abs', 'atol', 'rtol', 'shape')}
        for item in value.values():
            yield from numeric_checks(item)
    elif isinstance(value, list):
        for item in value:
            yield from numeric_checks(item)


def sampling(records):
    rows = []
    for record in records:
        row = {'repeat': record.get('repeat'), 'warmups_recorded': record.get('warmups'), 'sample_counts': {}}
        for metric, measurement in [('model', record.get('model', {}).get('wall', {})),
                                    ('service', record.get('service', {}).get('timing', {})),
                                    *record.get('partitions', {}).items()]:
            samples = measurement.get('samples_ms') if isinstance(measurement, dict) else None
            row['sample_counts'][metric] = len(samples) if isinstance(samples, list) and samples else None
        rows.append(row)
    return {'repeats_observed': len(rows) if rows else None, 'per_repeat': rows,
            'status': 'recorded' if rows else 'not_measured'}


def collect_context(out, model, criteria=None):
    out = Path(out)
    provenance_name = next((name for name in ('acceptance/provenance.json', 'provenance.json')
                            if (out/name).is_file()), None)
    provenance = read_json(out/provenance_name, {}) if provenance_name else {}
    config = provenance.get('config', {})
    inputs = read_json(out/'inputs.json', [])
    numeric = read_json(out/'acceptance/numerics.json', {})
    shapes = read_json(out/'acceptance/shape_measurements.json', {})
    prefix_lengths, batches = set(), set()
    for item in inputs:
        tokens = item.get('observation.input_ids', {}).get('shape', [])
        state = item.get('observation.state', {}).get('shape', [])
        if len(tokens) == 2:
            batches.add(tokens[0]); prefix_lengths.add(tokens[1])
        elif state:
            batches.add(state[0])
    prefix_lengths.update(row['prefix_length'] for row in shapes.values() if row.get('prefix_length') is not None)
    checks = list(numeric_checks(numeric))
    actual_shapes = [row.get('output', {}).get('shape') for row in numeric.get('combined_checks', [])]
    if not actual_shapes:
        actual_shapes = [row.get('shape') for row in numeric.get('native_fresh_process', [])]
    actual_shapes = sorted({tuple(shape) for shape in actual_shapes if shape})
    trajectories = sorted({len(row['trajectory']) for row in numeric.get('combined_checks', []) if row.get('trajectory')})
    package_versions = versions(provenance.get('packages'))
    package_versions = {name: value for name, value in package_versions.items()
                        if name in ('torch', 'triton', 'transformers', 'flash-linear-attention', 'fla-core',
                                    'causal-conv1d', 'numpy')}
    facts = dict(model=model, hardware=hardware(provenance), packages=package_versions,
                 batch_sizes=sorted(batches) or None, prefix_lengths=sorted(prefix_lengths) or None,
                 configured_horizon=config.get('chunk_size'), configured_steps=config.get('num_inference_steps'),
                 configured_dtype=config.get('dtype'), observed_output_shapes=[list(v) for v in actual_shapes] or None,
                 observed_trajectory_lengths=trajectories or None,
                 checkpoint=provenance.get('checkpoint') or None, source_root=provenance.get('source_root'),
                 imported_source_manifest=provenance_name)
    numeric_summary = dict(status='recorded' if checks else 'not_measured',
                           passed=numeric.get('passed'), check_count=len(checks),
                           max_abs=max((r['max_abs'] for r in checks if isinstance(r['max_abs'], (int, float))), default=None),
                           atol_values=sorted({r['atol'] for r in checks if isinstance(r['atol'], (int, float))}),
                           rtol_values=sorted({r['rtol'] for r in checks if isinstance(r['rtol'], (int, float))}))
    missing = [name for name in ('hardware', 'packages', 'batch_sizes', 'configured_horizon', 'configured_steps',
                                'configured_dtype', 'observed_output_shapes', 'checkpoint', 'source_root') if facts[name] is None or facts[name] == {}]
    names = [provenance_name, 'inputs.json', 'acceptance/numerics.json', 'acceptance/shape_measurements.json',
             'isolated_operators.json', 'acceptance/witness_measurements.json', 'acceptance/ablations.json']
    sources = [{'path': name, 'sha256': sha256(out/name)} for name in names if name and (out/name).is_file()]
    return dict(schema_version=1, facts=facts, numerics=numeric_summary,
                declared_criteria=criteria or {}, missing_fields=missing, sources=sources,
                scope='This run only; configured values are separate from observations')


def feature_shapes(out, feature, component):
    probes = read_json(Path(out)/'isolated_operators.json', {})
    keys = [key for key in probes if key == feature or
            (feature == 'rms_ae' and key.startswith('ae_rms_')) or
            (feature in ('rms_vlm', 'rms_vlm_expanded') and key.startswith('vlm_rms_'))]
    observed = {key: probes[key]['shape'] for key in keys if probes[key].get('shape') is not None}
    return dict(status='recorded' if observed else 'not_measured', component=component,
                observed=observed, evidence='isolated_operators.json' if observed else None,
                scope='Measured probe operands only; no inferred model-specific dimensions')


def render_context(context):
    facts = context['facts']
    lines = ['| Recorded field | Value |', '|---|---|']
    for key in ('hardware', 'packages', 'batch_sizes', 'prefix_lengths', 'configured_horizon', 'configured_steps',
                'configured_dtype', 'observed_output_shapes', 'observed_trajectory_lengths'):
        value = facts[key]
        lines.append(f'| {key} | ' + (json.dumps(value, ensure_ascii=False) if value is not None and value != {} else 'unmeasured') + ' |')
    lines += ['', 'Numerical observations: `' + json.dumps(context['numerics']) + '`.',
              'Declared criteria: `' + json.dumps(context['declared_criteria']) + '`.',
              'Missing facts: `' + json.dumps(context['missing_fields']) + '`.']
    return '\n'.join(lines)
