import json
from pathlib import Path

import pytest
import yaml

from vla_inference.validation.evidence import audit_index, build_index, pointer_value, sha256


def fixture(tmp_path, *, expected=None, pointer='/checks/0', limit=1024):
    root, source, history = [tmp_path/name for name in ('skill', 'original', 'history')]
    family = root/'references/experiences/example'
    family.mkdir(parents=True)
    source.mkdir()
    history.mkdir()
    artifact = source/'result.json'
    artifact.write_text(json.dumps({'checks': [dict(passed=True)]}))
    (family/'experience.yaml').write_text(yaml.safe_dump({'variants': ['variant.yaml']}))
    (family/'variant.yaml').write_text(yaml.safe_dump(dict(id='example', status='target_validated',
        conditions={'model': 'historical-model'},
        numerical_evidence=[dict(path='result.json#'+pointer, sha256=expected or sha256(artifact))])))
    index = build_index(root, source, history, bundle_max_bytes=limit)
    return root, source, history, artifact, index


def test_bundled_evidence_remains_verifiable_without_original_and_never_accepts_current_target(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path)
    artifact.unlink()
    report = audit_index(root, index)
    assert report['passed'] and report['integrity'] == {'verified': 1}
    assert report['current_target_validation'] == 'not_run'
    assert index['variants']['example']['recorded_status'] == 'target_validated'
    assert index['variants']['example']['current_target_validation'] == 'not_run'
    checked = audit_index(root, index, verify_external=True)
    assert not checked['passed']
    assert any(row['status'] == 'external_missing' for row in checked['issues'])


def test_corrupt_payload_is_not_bundled_or_promoted_to_verified(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path, expected='0'*64)
    entry = next(iter(index['artifacts'].values()))
    assert entry['status_at_index'] == 'hash_mismatch' and entry['bundled_path'] is None
    report = audit_index(root, index, verify_external=True)
    assert not report['passed'] and report['integrity'] == {'hash_mismatch': 1}


def test_external_only_payload_missing_and_relocated_roots_are_reported(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path, limit=0)
    assert audit_index(root, index)['integrity'] == {'external_not_checked': 1}
    moved = tmp_path/'relocated'
    source.rename(moved)
    assert not audit_index(root, index, verify_external=True)['passed']
    assert audit_index(root, index, verify_external=True, roots={'source': moved})['passed']


def test_invalid_fragment_and_tampered_bundle_or_metadata_fail(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path, pointer='/checks/9')
    assert not audit_index(root, index)['passed']
    payload = root/next(iter(index['artifacts'].values()))['bundled_path']
    payload.write_text('{}')
    report = audit_index(root, index)
    assert report['integrity'] == {'hash_mismatch': 1}
    (root/index['variants']['example']['metadata']).write_text('id: changed')
    assert any(row['status'] == 'stale_metadata' for row in audit_index(root, index)['issues'])


def test_json_pointer_escapes_and_path_traversal(tmp_path):
    assert pointer_value({'a/b': {'~c': [3]}}, '/a~1b/~0c/0') == 3
    root, source, history, artifact, index = fixture(tmp_path)
    next(iter(index['artifacts'].values()))['bundled_path'] = '../outside.json'
    with pytest.raises(ValueError, match='escapes'):
        audit_index(root, index)


def test_public_index_requires_explicit_roots_only_for_external_audit(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path, limit=0)
    index['roots'] = dict(source=None, history=None, skill='.', filesystem=None)
    assert audit_index(root, index)['passed']
    report = audit_index(root, index, verify_external=True)
    assert not report['passed']
    assert report['integrity'] == {'root_not_configured': 1}
    assert audit_index(root, index, verify_external=True, roots={'source': source})['passed']


def test_public_index_missing_archive_root_is_reported_without_crashing(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path)
    index['roots']['history'] = None
    index['archive_manifests'] = {'old': dict(path='old/manifest.json', sha256='0'*64)}
    assert audit_index(root, index)['passed']
    report = audit_index(root, index, verify_external=True)
    assert not report['passed']
    assert any(row['status'] == 'history_root_not_configured' for row in report['issues'])


def test_shipped_index_preserves_all_catalog_variants_and_local_integrity():
    root = Path(__file__).resolve().parents[2]
    index = json.loads((root/'evidence/index.json').read_text())
    report = audit_index(root, index)
    assert report['passed'], report['issues']
    assert all(row['current_target_validation'] == 'not_run' for row in index['variants'].values())


def test_index_rejects_variants_removed_from_catalog(tmp_path):
    root, source, history, artifact, index = fixture(tmp_path)
    family = root/'references/experiences/example/experience.yaml'
    family.write_text('variants: []\n')
    report = audit_index(root, index)
    assert not report['passed']
    assert any(row.get('variant') == 'example' and row['status'] == 'removed_from_catalog'
               for row in report['issues'])
