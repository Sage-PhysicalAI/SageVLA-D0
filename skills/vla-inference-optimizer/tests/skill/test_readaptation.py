import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from vla_inference.experience import load_catalog


ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'references/experiences'


def test_retained_history_is_not_active_model_acceptance():
    operators, recipes = 0, 0
    for path, family in load_catalog(CATALOG):
        for relative in family['variants']:
            variant = yaml.safe_load((path.parent / relative).read_text())
            history = variant.get('historical_validation')
            if not history:
                continue
            assert history['status'] == 'target_validated'
            assert len(history['sha256']) == 64
            assert variant['status'] == 'experimental'
            assert not variant.get('numerical_evidence')
            assert not variant.get('performance_evidence')
            assert not variant.get('integration_evidence')
            if 'recipe_ref' in variant:
                recipes += 1
            else:
                operators += 1
                assert 'ops/recipes/revo2/' in variant['implementation_ref']
    assert operators and recipes


def test_readaptation_initializer_freezes_active_knowledge_without_measurements(tmp_path):
    output = tmp_path / 'run'
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/init_experiment.py'),
        '--mode', 'readaptation', '--model', 'revo2_base', '--output', str(output),
        '--model-root', str(tmp_path), '--source-root', str(tmp_path)],
        text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    config = yaml.safe_load((output / 'config.yaml').read_text())
    manifest_path = output / config['knowledge_manifest']['path']
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == config['knowledge_manifest']['sha256']
    files = json.loads(manifest_path.read_text())['files']
    assert 'SKILL.md' in files
    assert 'agents/openai.yaml' in files
    assert 'references/readaptation.md' in files
    assert any('ops/recipes/revo2/' in name for name in files)
    assert any(name.endswith('readaptation.md') for name in files)
    assert not any('experiments/' in name or 'vla-inference-history' in name or name.startswith('evidence/') for name in files)
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in files.items())
    comparisons = yaml.safe_load((output / 'comparison.yaml').read_text())
    assert {row['id'] for row in comparisons['groups']} == {
        'native', 'structural_control', 'candidate_library', 'integrated'}
    assert comparisons['status'] == 'pending'
    stages = json.loads((output / 'results.json').read_text())['stages']
    assert all(stage['status'] == 'pending' and not stage['numerics']['passed'] for stage in stages.values())
    assert all(not metric['samples_ms'] for stage in stages.values() for metric in stage['timings'].values())


def test_recipe_reference_is_safe_and_not_misrepresented_as_implemented(tmp_path):
    family = tmp_path / 'fixture'
    (family / 'variants/any').mkdir(parents=True)
    (family / 'cases').mkdir()
    (family / 'cases/recipe.md').write_text('Inspect state dependencies before implementation.\n')
    metadata = {'id': 'fixture', 'title': 'Fixture', 'stage': 'c', 'patterns': ['cache'],
        'components': ['ae'], 'preconditions': ['read only'], 'source': 'unit',
        'validation_status': 'experimental', 'variants': ['variants/any/recipe.yaml']}
    (family / 'experience.yaml').write_text(yaml.safe_dump(metadata))
    variant = {'id': 'fixture-recipe', 'backend': 'any', 'status': 'experimental',
        'conditions': {'component': 'ae'}, 'recipe_ref': '../../cases/recipe.md'}
    path = family / metadata['variants'][0]
    path.write_text(yaml.safe_dump(variant))
    assert load_catalog(tmp_path)
    variant['recipe_ref'] = '../../../../outside.md'
    path.write_text(yaml.safe_dump(variant))
    with pytest.raises(ValueError, match='unsafe local recipe'):
        load_catalog(tmp_path)
    variant.update(recipe_ref='../../cases/recipe.md', status='target_validated',
                   numerical_evidence=['old'], performance_evidence=['old'])
    path.write_text(yaml.safe_dump(variant))
    with pytest.raises(ValueError, match='cannot be target_validated'):
        load_catalog(tmp_path)


def test_native_cli_has_no_archive_plan_or_release_config_switch():
    result = subprocess.run([sys.executable, str(ROOT / 'tools/a15_native.py'), '--help'],
                            text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert '--validation-noise' in result.stdout
    result = subprocess.run([sys.executable, str(ROOT / 'tools/a15_native.py'),
        '--target', str(ROOT), '--model', 'revo2_base', '--source', str(ROOT),
        '--checkpoint', str(ROOT), '--vlm-path', str(ROOT), '--plan', 'fused'],
        text=True, capture_output=True)
    assert result.returncode != 0 and 'unrecognized arguments' in result.stderr
