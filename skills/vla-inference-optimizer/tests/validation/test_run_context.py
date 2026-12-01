import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from copy import deepcopy

from vla_inference.validation.run_context import collect_context, feature_shapes, sampling


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def measured_run(tmp_path):
    run = tmp_path/'run'
    run.mkdir()
    write(run/'acceptance/provenance.json', dict(
        config=dict(chunk_size=17, num_inference_steps=6, dtype='float16'),
        gpu_devices=[dict(name='Different GPU', compute_capability='9.0')],
        packages={'torch': '9.1', 'triton': '8.2'}, checkpoint={'checkpoint.bin': 'a'*64}, source_root='/different/source'))
    write(run/'inputs.json', [{'observation.input_ids': {'shape': [2, 123]}}])
    write(run/'acceptance/numerics.json', dict(passed=True, combined_checks=[dict(
        output=dict(passed=True, shape=[2, 17, 8], max_abs=0.002, atol=0.01, rtol=0.03),
        trajectory=[dict(passed=True, max_abs=0.001, atol=0.01, rtol=0.03)]*6)]))
    records = [dict(repeat=i, model={'wall': {'samples_ms': [10, 12, 14]}},
                    service={'timing': {'samples_ms': [15, 16, 17]}}, partitions={}) for i in range(3)]
    write(run/'acceptance/ablations.json', {'a': records})
    return run, records


def test_context_uses_actual_hardware_shapes_versions_and_sampling(tmp_path):
    run, records = measured_run(tmp_path)
    result = collect_context(run, 'revo2_base', {'performance': {'warmups': 99}})
    facts = result['facts']
    assert facts['hardware'][0]['name'] == 'Different GPU'
    assert facts['packages']['torch'] == '9.1'
    assert facts['observed_output_shapes'] == [[2, 17, 8]]
    assert facts['observed_trajectory_lengths'] == [6]
    assert facts['batch_sizes'] == [2] and facts['prefix_lengths'] == [123]
    assert result['numerics']['max_abs'] == 0.002
    assert sampling(records)['repeats_observed'] == 3
    assert sampling(records)['per_repeat'][0]['sample_counts']['model'] == 3
    assert sampling(records)['per_repeat'][0]['warmups_recorded'] is None
    assert feature_shapes(run, 'dual_mlp', 'ae')['status'] == 'not_measured'


def test_unknown_context_does_not_inherit_historical_defaults(tmp_path):
    result = collect_context(tmp_path, 'revo2_force')
    assert result['facts']['hardware'] is None and result['facts']['configured_steps'] is None
    assert result['facts']['prefix_lengths'] is None
    assert result['numerics']['status'] == 'not_measured'
    assert result['missing_fields']


def test_report_renders_partial_measurements_without_inventing_gates(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    run, records = measured_run(tmp_path)
    architecture = tmp_path/'architecture.md'
    architecture.write_text('Inspected test model.')
    args = SimpleNamespace(output=run, model='revo2_base', run_id='test-001', publish=False,
                           criteria_data={'performance': {'warmups': 99}}, architecture=architecture)
    result = report.assemble(args)
    assert not result['accepted']
    stages = json.loads((run/'results.json').read_text())['stages']
    assert stages['a']['timings']['model']['n'] == 9
    assert stages['a']['timings']['vision']['status'] == 'not_measured'
    assert all(row['status'] == 'pending' for row in stages.values())
    text = (run/'report.md').read_text()+(run/'stage_a.md').read_text()
    assert 'Different GPU' in text and 'unmeasured' in text
    assert '5090' not in text and '358' not in text
    # Legacy criterion keys may contain "all10"; observed steps remain six.
    context = json.loads((run/'run_context.json').read_text())
    assert context['facts']['configured_steps'] == 6
    assert context['facts']['observed_trajectory_lengths'] == [6]
    assert '50 samples' not in text and '10 warmups' not in text


def test_performance_acceptance_uses_declared_thresholds_and_raw_samples(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    before = dict(model={'wall': {'samples_ms': [10, 10]}}, service={'timing': {'samples_ms': [20, 20]}})
    after = dict(model={'wall': {'samples_ms': [8, 8]}}, service={'timing': {'samples_ms': [20, 20]}})
    write(tmp_path/'acceptance/witness_measurements.json', {'a': [before]*3, 'e': [after]*3})
    criteria = {'performance': dict(model_minimum_gain_fraction=0.1, operator_minimum_gain_fraction=0.2,
                 service_maximum_regression_fraction=0.05, repeats=3, samples_per_repeat=2)}
    assert report.performance_acceptance(tmp_path, criteria, {})['passed']
    criteria['performance']['model_minimum_gain_fraction'] = 0.3
    assert not report.performance_acceptance(tmp_path, criteria, {})['passed']


def test_rebuilding_report_cannot_replace_changed_evidence_fingerprints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    run, _ = measured_run(tmp_path)
    architecture = tmp_path/'architecture.md'
    architecture.write_text('Inspected test model.')
    args = SimpleNamespace(output=run, model='revo2_base', run_id='test-001', publish=False,
                           criteria_data={'performance': {'warmups': 99}}, architecture=architecture)
    report.assemble(args)
    frozen_report = (run/'results.json').read_bytes()
    write(run/'acceptance/ablations.json', {})
    for _ in range(2):
        with pytest.raises(ValueError, match='previously recorded evidence'):
            report.assemble(args)
        assert (run/'results.json').read_bytes() == frozen_report


def test_numerical_acceptance_checks_children_and_declared_tolerances(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    policy = dict(normalized_all32_atol=0, normalized_all32_rtol=0, all10_trajectory_atol=0,
                  all10_trajectory_rtol=0, physical_actions_atol=0, force_atol=0, finite_required=True)
    check = dict(passed=True, max_abs=0., atol=0., rtol=0.)
    raw = dict(passed=True, native_fresh_process=[deepcopy(check)],
               combined_checks=[dict(output=deepcopy(check), trajectory=[deepcopy(check)],
                                     cache=dict(passed=True, checks=[deepcopy(check)]))],
               service_checks=[dict(passed=True, outputs={'actions': deepcopy(check)})])
    context = {'facts': dict(configured_steps=1, model='revo2_base')}
    graph = [dict(output=check, trajectory=[check], steps=1)]
    write(tmp_path/'b_numerics.json', graph)
    write(tmp_path/'b_lifecycle.json', dict(ownership=check, native_switch=check))
    write(tmp_path/'b_service_numerics.json', [check])
    def audit(value):
        write(tmp_path/'acceptance/numerics.json', value)
        return report.numerical_acceptance(tmp_path, {'numerics': policy}, context)
    assert audit(raw)['passed']
    loose = deepcopy(raw)
    loose['combined_checks'][0]['output'].update(max_abs=.01, atol=.1)
    assert not audit(loose)['passed']
    failed_child = deepcopy(raw)
    failed_child['service_checks'][0]['outputs']['actions']['passed'] = False
    assert not audit(failed_child)['passed']
    assert not audit({'passed': True})['passed']
    incomplete = deepcopy(raw)
    incomplete['combined_checks'][0]['trajectory'] = []
    assert not audit(incomplete)['passed']
    contradictory = deepcopy(raw)
    contradictory['native_fresh_process'][0]['max_abs'] = .01
    assert not audit(contradictory)['passed']
    policy['normalized_all32_atol'] = .1
    assert audit(loose)['passed']
    graph[0]['output'] = {**check, 'passed': False}
    write(tmp_path/'b_numerics.json', graph)
    assert not audit(raw)['passed']


def test_selected_features_need_retained_records_in_correct_stage(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    selection = dict(structures=['vlm_graph'], operators=[])
    assert report.selection_errors(selection, [])
    row = dict(operator='vlm_graph', stage='c', decision='rejected')
    assert report.selection_errors(selection, [row])
    row['decision'] = 'retained'
    assert not report.selection_errors(selection, [row])
    row['stage'] = 'd'
    assert report.selection_errors(selection, [row])


def test_partial_graph_cannot_be_published_as_whole_loop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    write(tmp_path/'results.json', {'stages': {'b': {'execution': {'partitions': {
        'ae': {'scope': 'partial', 'graphs': 10, 'replays': 100}}}}}})
    with pytest.raises(ValueError, match='observed whole'):
        report.publish_variants(tmp_path, 'revo2_base', 'test', {}, [])


def test_complete_synthetic_report_remains_accepted_on_reassembly(tmp_path, monkeypatch):
    """Synthetic records exercise acceptance plumbing, never model performance."""
    import yaml
    from vla_inference.validation.reporting import GATES
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'tools'))
    report = importlib.import_module('revo2_report')
    run, _ = measured_run(tmp_path)
    check = dict(passed=True, max_abs=0., atol=0., rtol=0., shape=[2, 17, 8])
    write(run/'acceptance/numerics.json', dict(passed=True, native_fresh_process=[check],
        combined_checks=[dict(output=check, trajectory=[check]*6, cache=dict(passed=True, checks=[check]))],
        service_checks=[dict(passed=True, outputs={'actions': check})]))
    write(run/'b_numerics.json', [dict(output=check, trajectory=[check]*6, steps=6)])
    write(run/'b_lifecycle.json', dict(ownership=check, native_switch=check))
    write(run/'b_service_numerics.json', [check])
    def measurements(latency):
        return [dict(repeat=i, model={'wall': {'samples_ms': [latency]*2}},
                     service={'timing': {'samples_ms': [20]*2}},
                     partitions={name: {'samples_ms': [1, 1]} for name in
                                 ('vision', 'vlm', 'ae_forward', 'ae_denoise')}) for i in range(2)]
    write(run/'acceptance/ablations.json', {stage: measurements(10 if stage == 'a' else 8) for stage in 'abcde'})
    write(run/'acceptance/witness_measurements.json', {'a': measurements(10), 'e': measurements(8)})
    write(run/'acceptance/config.json', dict(model='revo2_base', structures=[], operators=[]))
    inventory = {'operators': [dict(id='synthetic-op', component='ae', source='synthetic model',
        semantics='unit test only', cache='none', repeats=1,
        inputs={'x': dict(shape=[2, 17, 8], dtype='float16', device='cpu', layout='contiguous')},
        outputs={'y': dict(shape=[2, 17, 8], dtype='float16', device='cpu', layout='contiguous')},
        reviews={stage: dict(experience_search={'patterns': ['test'], 'matched': []},
                             decision='not_applicable', reason='synthetic no-optimization case') for stage in 'cd'})]}
    (run/'operators.yaml').write_text(yaml.safe_dump(inventory))
    stages = {}
    for stage in 'abcde':
        stages[stage] = dict(gates={key: dict(passed=True, evidence='acceptance/numerics.json') for key in GATES[stage]},
            changes=['static_buffers'] if stage == 'b' else [],
            existing_backends=[dict(role=role, evidence='acceptance/ablations.json') for role in ('native_reference', 'strongest_relevant')],
            bottleneck_profile=dict(classification='launch', evidence='acceptance/ablations.json',
                                    boundary='test', overlap_policy='none', critical_path='test', kernel_count=1),
            execution=dict(plan_id='synthetic', fallback_evidence='b_lifecycle.json',
                           partitions={name: dict(scope='whole', graphs=1, replays=2) for name in ('vision', 'vlm', 'ae')}),
            optimization_outcome=dict(status='target_met', targets_ms={'model': 9}))
    write(run/'results.json', dict(schema_version=2, model='revo2_base', stages=stages))
    architecture = tmp_path/'architecture.md'
    architecture.write_text('Synthetic fixture; not model evidence.')
    criteria = dict(numerics=dict(normalized_all32_atol=0, normalized_all32_rtol=0,
        all10_trajectory_atol=0, all10_trajectory_rtol=0, physical_actions_atol=0, force_atol=0, finite_required=True),
        performance=dict(model_minimum_gain_fraction=.1, operator_minimum_gain_fraction=.1,
                         service_maximum_regression_fraction=.02, repeats=2, samples_per_repeat=2))
    args = SimpleNamespace(output=run, model='revo2_base', run_id='synthetic', publish=False,
                           criteria_data=criteria, architecture=architecture)
    for _ in range(2):
        result = report.assemble(args)
        assert result['accepted'], (run/'results.json').read_text()
