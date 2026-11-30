"""Public exports preserve evidence and exclude local working data."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import tarfile

import pytest


@pytest.fixture
def release(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(source/'scripts'))
    exporter = runpy.run_path(str(source/'scripts/export_release.py'))['export']
    root = tmp_path/'skill'
    shutil.copytree(source, root, ignore=shutil.ignore_patterns('__pycache__', '*.egg-info'))
    return root, exporter


def test_standalone_archive_is_reproducible_and_manifest_covers_payloads(release, tmp_path):
    root, export = release
    (root/'experiments/local').mkdir()
    (root/'experiments/local/private.json').write_text('private experiment')
    (root/'src/__pycache__').mkdir(exist_ok=True)
    (root/'src/__pycache__/cache.pyc').write_bytes(b'cache')
    first, second = tmp_path/'first.tar.gz', tmp_path/'second.tar.gz'
    export(root, first)
    export(root, second)
    assert first.read_bytes() == second.read_bytes()
    with tarfile.open(first) as archive:
        members = {p.name.removeprefix('vla-inference-optimizer/'): p for p in archive.getmembers()}
        manifest = json.load(archive.extractfile(members.pop('release-manifest.json')))
        assert set(manifest['files']) == set(members)
        assert 'SKILL.md' in members and 'LICENSES/Apache-2.0.txt' in members
        assert 'experiments/local/private.json' not in members
        assert 'src/__pycache__/cache.pyc' not in members
        for name, member in members.items():
            data = archive.extractfile(member).read()
            assert hashlib.sha256(data).hexdigest() == manifest['files'][name]['sha256']
            assert member.uid == member.gid == 0 and not member.uname
    with pytest.raises(FileExistsError):
        export(root, first)


def test_release_refuses_local_provenance_and_symlinks(release, tmp_path):
    root, export = release
    private = root/'docs/local.json'
    private.write_text(json.dumps({'root': '/'.join(['', 'home', 'example', 'private'])}))
    with pytest.raises(ValueError, match='machine-local'):
        export(root, tmp_path/'leak.tar.gz')
    assert not (tmp_path/'leak.tar.gz').exists()
    private.unlink()
    private.symlink_to(tmp_path/'not-in-skill')
    with pytest.raises(ValueError, match='symlink'):
        export(root, tmp_path/'link.tar.gz')


def test_release_refuses_tampered_evidence(release, tmp_path):
    root, export = release
    index = json.loads((root/'evidence/index.json').read_text())
    artifact = next(a for a in index['artifacts'].values() if a['bundled_path'])
    (root/artifact['bundled_path']).write_text('{}')
    with pytest.raises(ValueError, match='integrity check failed'):
        export(root, tmp_path/'corrupt.tar.gz')
    assert not (tmp_path/'corrupt.tar.gz').exists()


def test_release_requires_third_party_license_texts(release, tmp_path):
    root, export = release
    (root/'LICENSES/Apache-2.0.txt').unlink()
    with pytest.raises(ValueError, match='missing release files'):
        export(root, tmp_path/'missing-license.tar.gz')
    assert not (tmp_path/'missing-license.tar.gz').exists()


def test_release_requires_working_catalog_implementations(release, tmp_path):
    root, export = release
    # Metadata and evidence hashes remain valid, but its implementation is gone.
    (root/'src/vla_inference/runtime/reuse.py').unlink()
    with pytest.raises(ValueError, match='implementation'):
        export(root, tmp_path/'broken-catalog.tar.gz')
