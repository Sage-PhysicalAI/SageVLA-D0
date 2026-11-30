"""Assemble fresh readaptation evidence without substituting missing measurements."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
import statistics

from _revo2_cli import ROOT, MODELS, directory, file_path, artifact_path, digest, save, stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--output', type=directory, required=True, help='Existing run directory to report')
    p.add_argument('--architecture', type=file_path, required=True, help='Inspected model architecture document')
    p.add_argument('--criteria', type=file_path, required=True, help='JSON acceptance criteria for this run')
    p.add_argument('--run-id', required=True, help='Distinct run identifier used in generated experience IDs')
    p.add_argument('--publish', action='store_true')
    args = p.parse_args(argv)
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', args.run_id):
        p.error('--run-id must use letters, digits, underscores or hyphens')
    try:
        args.criteria_data = json.loads(args.criteria.read_text())
        if not isinstance(args.criteria_data, dict) or not args.criteria_data:
            p.error('--criteria must contain a nonempty JSON object')
    except ValueError as error:
        p.error(f'invalid --criteria: {error}')
    return args


_CLI_ARGS = parse_args() if __name__ == '__main__' else None

import yaml
from copy import deepcopy
from vla_inference.validation.reporting import GATES, report_errors
from vla_inference.validation.inventory import inventory_errors
from vla_inference.validation.run_context import (
    collect_context, feature_shapes, render_context, sampling, read_json,
)

CATALOG = ROOT/'references/experiences'
FAMILIES = {
    'cache_containers':('prefix-kv-reuse','prefix-kv-reuse-any-source','ae'),
    'learnable_projection':('denoising-execution-structure','revo2-request-local-core','ae'),
    'vision_graph':('denoising-execution-structure','revo2-request-local-core','vision'),
    'vlm_graph':('denoising-execution-structure','revo2-request-local-core','vlm'),
    'skip_ae_state':('denoising-execution-structure','revo2-request-local-core','ae'),
    'gdn_constant':('denoising-execution-structure','revo2-request-local-core','ae'),
    'rms_ae':('adaptive-norm','revo2-native-order-rms-ae','ae'),
    'rms_vlm':('adaptive-norm','revo2-native-order-rms-vlm','vlm'),
    'rms_vlm_expanded':('adaptive-norm','revo2-native-order-rms-vlm','vlm'),
    'dual_mlp':('packed-gated-mlp','revo2-dual-mlp-ae-rounded','ae'),
    'qknorm_rope_ae':('qkv-rope','revo2-qknorm-partial-rope','ae'),
    'vision_rope':('qkv-rope','revo2-qknorm-partial-rope','vision'),
    'dual_ab':('gated-delta-short-sequence','revo2-gdn-short-native-rounded','ae'),
    'split_l2':('gated-delta-short-sequence','revo2-gdn-short-native-rounded','ae'),
    'short_gdn':('gated-delta-short-sequence','revo2-gdn-short-native-rounded','ae'),
    'force_down16':('shape-aware-gemm','revo2-force-d-force-down16-sm120-20261025','ae'),
}
BOUNDARIES = dict(
    vision='Recorded complete Vision forward; excludes preprocessing',
    vlm='Recorded language-model prefix forward; excludes Vision',
    ae_forward='Recorded per-step Action Expert forward samples',
    ae_denoise='Recorded complete AE denoising boundary; never extrapolated from a step',
    model='Prepared-input model dispatch through synchronized completion',
    service='Recorded loopback client request through decoded response')


def read(path, default=None):
    return read_json(path, default)


def load_yaml(path, default=None):
    return yaml.load(path.read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader)) if path.is_file() else default


def write_yaml(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def conditions(context, feature, component):
    return {**context['facts'], 'feature': feature, 'component': component,
            'validation_scope': 'This run and its recorded checkpoint/source only',
            'missing_fields': context['missing_fields'], 'evidence': 'run_context.json'}


def metrics(records):
    result = {}
    for key, boundary in BOUNDARIES.items():
        samples = []
        for item in records:
            measurement = (item.get('model', {}).get('wall', {}) if key == 'model' else
                           item.get('service', {}).get('timing', {}) if key == 'service' else
                           item.get('partitions', {}).get(key, {}))
            samples.extend(measurement.get('samples_ms', []))
        result[key] = dict(status='measured' if samples else 'not_measured',
                           method='synchronized wall' if key in ('model', 'service') else 'recorded CUDA events',
                           boundary=boundary, **(stats(samples) if samples else {'samples_ms': []}))
    return result


def table(timings):
    lines = ['| Metric | n | p50 ms | p95 ms | max ms |', '|---|---:|---:|---:|---:|']
    for key in BOUNDARIES:
        value = timings.get(key, {})
        if not value.get('samples_ms'):
            lines.append(f'| {key} | unmeasured | unmeasured | unmeasured | unmeasured |')
        else:
            lines.append(f'| {key} | {value["n"]} | {value["p50"]:.4f} | {value["p95"]:.4f} | {value["max"]:.4f} |')
    return '\n'.join(lines)


def candidates(out, model, selected, run_id, context, criteria):
    ledger = []
    files = ('candidate_trials.json', 'candidate_trials_refined.json', 'candidate_trials_short.json',
             'candidate_trials_verified_dual_mlp.json')
    attempts = [(name, item) for name in files for item in read(out/name, [])]
    latest = {item['id']: index for index, (_, item) in enumerate(attempts)}
    minimum = criteria.get('performance', {}).get('model_minimum_gain_fraction')
    for index, (name, item) in enumerate(attempts):
        feature = item['id']
        if feature not in FAMILIES:
            raise ValueError(f'No experience mapping for recorded candidate {feature}')
        family, parent, component = FAMILIES[feature]
        stage = item['stage']
        variant_id = f'readapt-{model}-{feature}-{run_id}'
        backend = 'any' if stage == 'c' else 'triton'
        variant = CATALOG/family/'variants'/backend/(variant_id+'.yaml')
        case = CATALOG/family/'cases'/(variant_id+'.md')
        retained = feature in selected and index == latest[feature] and item.get('status') == 'retained'
        decision = 'retained' if retained else 'rejected' if item.get('status') == 'rejected' else 'deferred'
        checks = item.get('numerics', [])
        numerical_pass = bool(checks) and all(
            x.get('output', {}).get('passed') is True and bool(x.get('trajectory')) and
            x.get('steps') == len(x['trajectory']) and all(v.get('passed') is True for v in x['trajectory'])
            for x in checks)
        row = dict(id=f'{name.removesuffix(".json")}:{feature}', stage=stage, component=component,
                   operator=feature, conditions=conditions(context, feature, component),
                   shapes=feature_shapes(out, feature, component), backend=backend,
                   origin='matched_variant', parent_variant=parent, decision=decision,
                   recorded_decision=item.get('status'), reason=item.get('reason') or 'Reason not recorded',
                   experience_search=item.get('experience_search') or dict(patterns=[feature, family], matched=[family],
                       scope='Catalog mapping only; full search coverage requires the operator review records'),
                   numerics=dict(passed=numerical_pass, evidence=f'{name}#{feature}.numerics'),
                   raw_evidence=name, independent_repeats=item.get('independent_repeats', []),
                   incremental_repeats=item.get('incremental_repeats', []), dispatch_audit=item.get('dispatch_audit', {}),
                   implementation_ref='src/vla_inference/adapters/internvla_a15/readaptation.py:' +
                       ('StructuralChanges' if stage == 'c' else 'OperatorChanges'),
                   experience_ref=str(variant.relative_to(ROOT)), case_ref=str(case.relative_to(ROOT)))
        if decision == 'rejected':
            row['mismatch_analysis'] = item.get('mismatch_analysis') or item.get('error') or item.get('reason') or 'not_recorded'
            row['followup'] = item.get('followup') or 'not_recorded'
        if retained:
            row['performance'] = dict(scope='complete prepared-input model', boundary=BOUNDARIES['model'],
                evidence=name, min_gain_fraction=minimum,
                repeats=[dict(baseline_ms=r.get('baseline', {}).get('wall', {}).get('samples_ms', []),
                              candidate_ms=r.get('candidate', {}).get('wall', {}).get('samples_ms', []))
                         for r in item.get('incremental_repeats', [])])
        ledger.append(row)
    return ledger


def check_existing_evidence(out, report):
    issues = []
    for stage, record in report.get('stages', {}).items():
        for artifact in record.get('evidence_files', []):
            path = Path(artifact.get('path', ''))
            path = path if path.is_absolute() else out/path
            if not path.is_file() or digest(path) != artifact.get('sha256'):
                issues.append(f'{stage}: previously recorded evidence missing or changed: {artifact.get("path")}')
    return issues


def numerical_acceptance(out, criteria, context):
    """Check recorded comparisons against the declared per-output tolerances.

    A summary pass alone is insufficient. Without raw arrays, stricter relative
    tolerances can only be established by a stronger recorded comparison or by
    a maximum absolute error already below the new absolute tolerance.
    """
    policy = criteria.get('numerics', {})
    errors = []
    fields = ('normalized_all32_atol', 'normalized_all32_rtol', 'all10_trajectory_atol',
              'all10_trajectory_rtol', 'physical_actions_atol', 'force_atol')
    for field in fields:
        value = policy.get(field)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            errors.append(f'numerical criterion {field} is missing or invalid')
    if policy.get('finite_required') is not True:
        errors.append('numerical criterion finite_required must be true')
    if errors:
        return dict(passed=False, errors=errors, criteria=policy)
    numerical = read(out/'acceptance/numerics.json', {})
    if numerical.get('passed') is not True:
        errors.append('numerical acceptance summary did not pass')

    def check(row, label, atol, rtol):
        values = [row.get(key) for key in ('max_abs', 'atol', 'rtol')]
        if (row.get('passed') is not True or row.get('finite') is False or
                any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values)):
            errors.append(f'{label}: missing or failed finite numerical comparison')
            return
        maximum, recorded_atol, recorded_rtol = values
        if maximum > atol and (recorded_atol > atol or recorded_rtol > rtol):
            errors.append(f'{label}: recorded comparison does not establish declared tolerances')
        if recorded_rtol == 0 and maximum > recorded_atol:
            errors.append(f'{label}: numerical pass contradicts recorded maximum error')

    def group(name):
        rows = numerical.get(name, [])
        if not isinstance(rows, list) or not rows:
            errors.append(f'{name}: numerical comparisons missing')
            return []
        return rows

    for row in group('native_fresh_process'):
        check(row, 'native output', policy['normalized_all32_atol'], policy['normalized_all32_rtol'])
    steps = context['facts'].get('configured_steps')
    for row in group('combined_checks'):
        check(row.get('output', {}), 'combined output', policy['normalized_all32_atol'], policy['normalized_all32_rtol'])
        trajectory = row.get('trajectory', [])
        if type(steps) is not int or steps < 1 or len(trajectory) != steps:
            errors.append('combined trajectory does not cover the configured step count')
        for state in trajectory:
            check(state, 'trajectory', policy['all10_trajectory_atol'], policy['all10_trajectory_rtol'])
        cache = row.get('cache', {})
        if cache.get('passed') is not True or not cache.get('checks'):
            errors.append('combined cache comparison missing or failed')
        for state in cache.get('checks', []):
            check(state, 'cache', 0, 0)
    for row in group('service_checks'):
        if row.get('passed') is not True:
            errors.append('service numerical comparison did not pass')
        outputs = row.get('outputs', {})
        check(outputs.get('actions', {}), 'physical actions', policy['physical_actions_atol'], 0)
        if context['facts'].get('model') == 'revo2_force' or 'predicted_force' in outputs:
            check(outputs.get('predicted_force', {}), 'physical force', policy['force_atol'], 0)
    # Final combined acceptance cannot certify the independent stage-b route.
    graph_checks = read(out/'b_numerics.json', [])
    if not graph_checks:
        errors.append('stage-b numerical comparisons missing')
    for row in graph_checks:
        check(row.get('output', {}), 'stage-b output', policy['normalized_all32_atol'], policy['normalized_all32_rtol'])
        trajectory = row.get('trajectory', [])
        if type(steps) is not int or steps < 1 or len(trajectory) != steps or row.get('steps') != steps:
            errors.append('stage-b trajectory does not cover the configured step count')
        for state in trajectory:
            check(state, 'stage-b trajectory', policy['all10_trajectory_atol'], policy['all10_trajectory_rtol'])
    lifecycle = read(out/'b_lifecycle.json', {})
    check(lifecycle.get('ownership', {}), 'stage-b output ownership', 0, 0)
    check(lifecycle.get('native_switch', {}), 'stage-b native rollback', policy['normalized_all32_atol'], policy['normalized_all32_rtol'])
    service = read(out/'b_service_numerics.json', [])
    if not service:
        errors.append('stage-b service numerical comparisons missing')
    for row in service:
        check(row, 'stage-b service', min(policy['physical_actions_atol'], policy['force_atol']), 0)
    return dict(passed=not errors, errors=errors, criteria=policy,
                evidence=['acceptance/numerics.json', 'b_numerics.json', 'b_lifecycle.json', 'b_service_numerics.json'])


def selection_errors(selection, ledger):
    errors = []
    for field, stage in (('structures', 'c'), ('operators', 'd')):
        features = selection.get(field, [])
        if len(features) != len(set(features)):
            errors.append(f'{field}: duplicate selected candidates')
        for feature in features:
            if not any(row['operator'] == feature and row['stage'] == stage and
                       row['decision'] == 'retained' for row in ledger):
                errors.append(f'{field}: selected {feature} lacks a retained candidate record')
    return errors


def performance_acceptance(out, criteria, selection):
    """Recompute acceptance using declared thresholds and actual raw samples."""
    policy = criteria.get('performance', {})
    errors = []
    for name in ('model_minimum_gain_fraction', 'operator_minimum_gain_fraction',
                 'service_maximum_regression_fraction', 'repeats', 'samples_per_repeat'):
        value = policy.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            errors.append(f'performance criterion {name} is missing or invalid')
    for name in ('repeats', 'samples_per_repeat'):
        if type(policy.get(name)) is not int or policy[name] < (2 if name == 'repeats' else 1):
            errors.append(f'performance criterion {name} must be a valid positive count')
    if errors:
        return dict(passed=False, errors=errors, criteria=policy)

    def median(measurement):
        values = measurement.get('samples_ms', [])
        if len(values) < policy['samples_per_repeat'] or any(
                type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('missing, insufficient or invalid raw samples')
        return statistics.median(values)

    def paired(before, after, label, *, service=False, threshold=None):
        if len(before) != policy['repeats'] or len(after) != policy['repeats']:
            errors.append(f'{label}: measured repeat count does not match criteria')
            return
        for a, b in zip(before, after):
            try:
                gain = 1 - median(b['model']['wall']) / median(a['model']['wall'])
                if gain < (policy['model_minimum_gain_fraction'] if threshold is None else threshold):
                    errors.append(f'{label}: model gain fails declared threshold')
                if service and median(b['service']['timing']) / median(a['service']['timing']) > 1 + policy['service_maximum_regression_fraction']:
                    errors.append(f'{label}: service regression exceeds declared threshold')
            except (KeyError, ValueError, TypeError) as error:
                errors.append(f'{label}: {error}')
    witness = read(out/'acceptance/witness_measurements.json', {})
    paired(witness.get('a', []), witness.get('e', []), 'witness', service=True)
    ablations = read(out/'acceptance/ablations.json', {})
    for stage, features in (('c', selection.get('structures', [])), ('d', selection.get('operators', []))):
        for feature in features:
            paired(ablations.get(f'{stage}_remove_{feature}', []), ablations.get('e', []), 'removal:' + feature)
            control = 'b' if stage == 'c' else 'c'
            paired(ablations.get(control, []), ablations.get(f'{stage}_independent_{feature}', []), 'independent:' + feature)
    probes = read(out/'isolated_operators.json', {})
    for feature in selection.get('operators', []):
        keys = list(feature_shapes(out, feature, FAMILIES.get(feature, ('', '', 'unknown'))[2])['observed'])
        if not keys:
            errors.append(f'{feature}: isolated operator measurements missing')
        for key in keys:
            probe = probes[key]
            repeats = probe.get('repeats', [])
            if probe.get('numerics', {}).get('passed') is not True or len(repeats) != policy['repeats']:
                errors.append(f'{key}: isolated numerical acceptance or repetitions missing')
            for row in repeats:
                try:
                    if 1 - median(row['candidate']) / median(row['native']) < policy['operator_minimum_gain_fraction']:
                        errors.append(f'{key}: isolated gain fails declared threshold')
                except (KeyError, ValueError, TypeError) as error:
                    errors.append(f'{key}: {error}')
    return dict(passed=not errors, errors=errors, criteria=policy,
                evidence=['acceptance/witness_measurements.json', 'acceptance/ablations.json'])


def publish_variants(out, model, run_id, context, ledger):
    coverage = read(out/'results.json', {}).get('stages', {}).get('b', {}).get('execution', {}).get('partitions', {}).get('ae', {})
    if coverage.get('scope') != 'whole' or any(type(coverage.get(k)) is not int or coverage[k] < 1 for k in ('graphs', 'replays')):
        raise ValueError('Whole-loop Graph publication requires observed whole stage-b AE coverage')
    planned = []
    for row in ledger:
        if row['decision'] != 'retained':
            continue
        # Keep a missing candidate-specific shape contract explicit, never substitute
        # old model dimensions. Structure recipes use the run input/output scope.
        if row['stage'] == 'd' and row['shapes']['status'] != 'recorded':
            raise ValueError(f'Cannot publish {row["operator"]}: operand shapes not measured')
        variant = ROOT/row['experience_ref']
        case = ROOT/row['case_ref']
        if variant.exists() or case.exists():
            raise FileExistsError(f'Choose a new --run-id; refusing to overwrite {variant}')
        files = [row['raw_evidence'], 'acceptance/numerics.json', 'acceptance/ablations.json', 'run_context.json']
        if not all((out/name).is_file() for name in files):
            raise ValueError('Cannot publish without numerical, ablation and context artifacts')
        data = dict(id=variant.stem, parent_variant=row['parent_variant'], backend=row['backend'],
                    status='target_validated', conditions={**row['conditions'], 'shape_contract': row['shapes']},
                    implementation_ref=row['implementation_ref'],
                    validation_context=dict(scope='recorded_run', run_id=run_id,
                        current_target_validation='requires_separate_acceptance', context=artifact_path(out/'run_context.json')),
                    numerical_evidence=[dict(path=artifact_path(out/name), sha256=digest(out/name)) for name in files[:2]],
                    performance_evidence=[dict(path=artifact_path(out/files[2]), sha256=digest(out/files[2]))],
                    context_evidence=[dict(path=artifact_path(out/files[3]), sha256=digest(out/files[3]))])
        planned.append((variant, case, data, row))
    family = CATALOG/'graph-static-buffers'
    graph_id = f'readapt-{model}-whole-native-loop-{run_id}'
    variant, case = family/'variants/any'/(graph_id+'.yaml'), family/'cases'/(graph_id+'.md')
    if variant.exists() or case.exists():
        raise FileExistsError(f'Choose a new --run-id; refusing to overwrite {variant}')
    graph_files = ['b_numerics.json', 'b_lifecycle.json', 'acceptance/process_service.json']
    if not all((out/name).is_file() for name in graph_files):
        raise ValueError('Cannot publish whole-loop Graph without its numerical and lifecycle artifacts')
    shapes = dict(status='recorded', observed_output_shapes=context['facts']['observed_output_shapes'],
                  observed_trajectory_lengths=context['facts']['observed_trajectory_lengths'],
                  scope='Run output/trajectory observations; graph coverage remains in stage-b evidence')
    data = dict(id=graph_id, parent_variant='revo2-whole-loop-capture', backend='any', status='target_validated',
                conditions={**conditions(context, 'whole_native_loop', 'ae'), 'shape_contract': shapes},
                implementation_ref='src/vla_inference/adapters/internvla_a15/readaptation.py:NativeLoopGraphs',
                validation_context=dict(scope='recorded_run', run_id=run_id,
                    current_target_validation='requires_separate_acceptance'),
                numerical_evidence=[dict(path=artifact_path(out/name), sha256=digest(out/name)) for name in graph_files],
                performance_evidence=[dict(path=artifact_path(out/'acceptance/ablations.json'), sha256=digest(out/'acceptance/ablations.json'))],
                context_evidence=[dict(path=artifact_path(out/'run_context.json'), sha256=digest(out/'run_context.json'))])
    planned.append((variant, case, data, {'shapes': shapes}))
    for variant, case, data, row in planned:
        write_yaml(variant, data)
        case.parent.mkdir(parents=True, exist_ok=True)
        case.write_text(f'# {variant.stem}\n\nRun: `{artifact_path(out)}`.\n\n' + render_context(context) +
                        '\n\nObserved operands: `' + json.dumps(row['shapes']) + '`.\n' +
                        'Raw numerical and performance evidence and hashes are recorded in the variant. '
                        'This acceptance does not transfer to other checkpoints, shapes or platforms.\n')
        family = variant.parents[2]
        entry = load_yaml(family/'experience.yaml')
        entry['variants'].append(str(variant.relative_to(family)))
        write_yaml(family/'experience.yaml', entry)


def assemble(args):
    out = args.output.resolve()
    previous = read(out/'results.json', {'schema_version': 2, 'model': args.model, 'stages': {}})
    if previous.get('model') not in (None, args.model):
        raise ValueError('run/model mismatch')
    integrity = check_existing_evidence(out, previous)
    if integrity:
        # Do not re-pin changed raw artifacts: a second invocation must not turn
        # the first invocation's detected corruption into accepted provenance.
        raise ValueError('; '.join(integrity))
    selection = read(out/'acceptance/config.json', read(out/'selection.json', {}))
    if selection.get('model') not in (None, args.model):
        raise ValueError('selection/model mismatch')
    context = collect_context(out, args.model, args.criteria_data)
    performance = performance_acceptance(out, args.criteria_data, selection)
    numerical_review = numerical_acceptance(out, args.criteria_data, context)
    save(out/'performance_acceptance.json', performance)
    save(out/'numerical_acceptance.json', numerical_review)
    save(out/'run_context.json', context)
    save(out/'criteria.json', args.criteria_data)
    architecture_text = args.architecture.read_text()
    (out/'architecture.md').write_text(architecture_text)
    selected = selection.get('structures', []) + selection.get('operators', [])
    ledger = candidates(out, args.model, selected, args.run_id, context, args.criteria_data)
    write_yaml(out/'candidates.yaml', dict(schema_version=1, candidates=ledger))
    ablations = read(out/'acceptance/ablations.json', {})
    witness = read(out/'acceptance/witness_measurements.json', {})
    inventory = load_yaml(out/'operators.yaml', {'operators': []})
    context_issues = [f'unmeasured run fact: {name}' for name in context['missing_fields']]
    context_issues += performance['errors']
    context_issues += numerical_review['errors'] + selection_errors(selection, ledger)
    counts = dict(Counter(row.get('component', 'unknown') for row in inventory.get('operators', [])))
    report = dict(schema_version=2, model=args.model, run_context='run_context.json', stages={})
    names = ['architecture.md', 'operators.yaml', 'criteria.json', 'run_context.json', 'candidates.yaml',
             'selection.json', 'b_numerics.json', 'b_lifecycle.json', 'b_service_numerics.json',
             'performance_acceptance.json', 'numerical_acceptance.json',
             'acceptance/numerics.json', 'acceptance/config.json', 'acceptance/ablations.json',
             'acceptance/witness_measurements.json', 'acceptance/process_service.json',
             'acceptance/shape_measurements.json', 'acceptance/shape_release.json', 'isolated_operators.json']
    names += [source['path'] for source in context['sources']]
    names += [row['raw_evidence'] for row in ledger]
    evidence = [dict(path=name, sha256=digest(out/name)) for name in sorted(set(names)) if (out/name).is_file()]
    for stage in 'abcde':
        old = previous.get('stages', {}).get(stage, {})
        record = deepcopy(old)
        timing_name = ('acceptance/witness_measurements.json' if stage == 'e' and witness.get(stage)
                       else 'acceptance/ablations.json')
        records = witness.get(stage, []) if timing_name.endswith('witness_measurements.json') else ablations.get(stage, [])
        record.update(status='complete', timings=metrics(records), sampling=sampling(records),
                      numerics=dict(passed=numerical_review['passed'], evidence='numerical_acceptance.json'),
                      evidence_files=evidence)
        record.setdefault('baseline_ref', None if stage == 'a' else 'a')
        record.setdefault('changes', [])
        # Workflow gates, Graph coverage, bottleneck classifications and stopping
        # reasons require explicit records. Successful arithmetic cannot prove them.
        record['gates'] = old.get('gates', {name: dict(passed=False, evidence=None) for name in GATES[stage]})
        record.setdefault('execution', {})
        record['execution'].update(runtime_evidence=timing_name)
        source_name = context['facts']['imported_source_manifest']
        if source_name:
            record['execution'].update(source_manifest=source_name, source_fingerprint=digest(out/source_name))
        record.setdefault('bottleneck_profile', {})
        record.setdefault('optimization_outcome', {'status': 'pending'})
        report['stages'][stage] = record
        issues = integrity + context_issues + report_errors(report, stage, ledger) + inventory_errors(inventory, stage)
        record['validation_errors'] = list(dict.fromkeys(issues))
        if issues:
            record['status'] = 'pending'
        lines = [f'# Stage {stage}: {args.model}', '', f'Status: {record["status"]}', '', table(record['timings']), '',
                 'Observed sampling: `' + json.dumps(record['sampling']) + '`.',
                 'Declared sampling is in criteria.json; missing recorded warmups remain unmeasured.', '',
                 f'Raw timing evidence: `{timing_name}`. Numerical evidence: `acceptance/numerics.json`.', '',
                 'Graph coverage: `' + json.dumps(record['execution'].get('partitions') or 'unmeasured') + '`.',
                 'Bottleneck observations: `' + json.dumps(record['bottleneck_profile'] or 'unmeasured') + '`.', '',
                 'Unresolved checks:', *('- ' + value for value in record['validation_errors'])]
        (out/f'stage_{stage}.md').write_text('\n'.join(lines)+'\n')
    accepted = all(record['status'] == 'complete' for record in report['stages'].values())
    save(out/'results.json', report)
    shape_records = read(out/'acceptance/shape_measurements.json', {})
    shape_lines = ['# Recorded shape measurements', '', f'Observed fixture families: {len(shape_records)}.', '']
    for fixture, rows in shape_records.items():
        shape_lines += [f'## Fixture {fixture}, prefix {rows.get("prefix_length", "unmeasured")}', '']
        for label in ('a', 'e'):
            records = rows.get(label, [])
            shape_lines += [f'Configuration: {label}', '', table(metrics(records)), '',
                            'Observed sampling: `' + json.dumps(sampling(records)) + '`.', '']
    (out/'shape_report.md').write_text('\n'.join(shape_lines)+'\n')
    outcome = report['stages']['e'].get('optimization_outcome', {})
    (out/'residual_review.md').write_text('# Recorded residual work\n\n' +
        json.dumps(outcome or {'status': 'not_measured'}, indent=2) +
        '\n\nCandidate decisions and their recorded reasons are in candidates.yaml. Missing reviews are not inferred.\n')
    provenance = read(out/context['facts']['imported_source_manifest'], {}) if context['facts']['imported_source_manifest'] else {}
    save(out/'environment.json', {key: provenance.get(key) for key in ('python', 'platform', 'packages', 'gpu', 'environment')})
    config = load_yaml(out/'config.yaml', {})
    config.update(tolerances=args.criteria_data.get('numerics'),
                  minimum_gain_fraction=args.criteria_data.get('performance', {}).get('model_minimum_gain_fraction'),
                  acceptance_status='complete' if accepted else 'pending', run_context='run_context.json')
    write_yaml(out/'config.yaml', config)
    write_yaml(out/'final_config.yaml', selection)
    comparison = load_yaml(out/'comparison.yaml', {})
    comparison.update(status='complete' if accepted else 'pending', criteria=args.criteria_data)
    write_yaml(out/'comparison.yaml', comparison)
    (out/'rollback.md').write_text('# Native rollback\n\nUse the explicit resource bindings in acceptance/process_service.json. '
        'Select --backend native without --config. Whether rollback was tested is recorded in the stage gates; '
        'this document does not establish acceptance.\n')
    summary = [f'# {args.model}: recorded run', '', f'Status: {"complete" if accepted else "pending"}.', '',
               render_context(context), '', 'Stage timing and unresolved gates:']
    summary += [f'- [Stage {stage}](stage_{stage}.md): {record["status"]}' for stage, record in report['stages'].items()]
    summary += ['', 'Selected configuration: `' + json.dumps(selection) + '`.',
                'Evidence scope is the supplied run. Historical results, hardware motion and task success are not inferred.']
    (out/'report.md').write_text('\n'.join(summary)+'\n')
    if args.publish:
        if not accepted:
            raise ValueError('Refusing to publish incomplete or unsupported run acceptance')
        publish_variants(out, args.model, args.run_id, context, ledger)
    return dict(model=args.model, accepted=accepted, rows=counts, candidates=len(ledger))


def main():
    args = _CLI_ARGS or parse_args()
    print(json.dumps(assemble(args), indent=2))


if __name__ == '__main__':
    main()
