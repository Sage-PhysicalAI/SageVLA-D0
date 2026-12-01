"""Create a checked, standalone source archive of this skill (not its host repo)."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from _bootstrap import ROOT
from vla_inference.experience import load_catalog
from vla_inference.validation.evidence import audit_index


FILES = {'.gitignore', 'AGENTS.md', 'LICENSE', 'README.md', 'README.zh-CN.md', 'SKILL.md',
         'THIRD_PARTY_NOTICES.md', 'migration-source.json', 'pyproject.toml',
         'LICENSES/Apache-2.0.txt', 'LICENSES/MIT-Dexmal.txt', 'LICENSES/MIT-FLA.txt',
         'agents/openai.yaml'}
DIRECTORIES = {'LICENSES', 'agents', 'benchmarks', 'docs', 'evidence', 'examples',
               'references', 'scripts', 'src', 'tests', 'tools'}
EXCLUDED = {'.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.venv',
            'build', 'dist', '.agents'}
SUFFIXES = {'.py', '.md', '.json', '.yaml', '.yml', '.toml', '.txt'}
LOCAL_PATH = re.compile(r'/(?:home|Users)/[A-Za-z0-9_.-]+/|[A-Za-z]:\\Users\\')
PRIVATE_KEY = re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')


def payloads(root):
    """Use an allowlist so local experiments, weights and caches cannot leak."""
    root = Path(root).resolve()
    result = {}
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if any(part in EXCLUDED or part.endswith('.egg-info') for part in relative.parts):
            continue
        selected = (relative.as_posix() in FILES or relative.as_posix() == 'experiments/README.md'
                    or relative.parts[0] in DIRECTORIES)
        if not selected:
            continue
        if path.is_symlink():
            raise ValueError(f'symlink in release input: {relative}')
        if not path.is_file():
            continue
        if relative.as_posix() not in FILES and path.suffix not in SUFFIXES:
            raise ValueError(f'unexpected file type in release input: {relative}')
        data = path.read_bytes()
        content = data.decode('utf-8')
        if LOCAL_PATH.search(content) or PRIVATE_KEY.search(content):
            raise ValueError(f'machine-local path or private key marker in: {relative}')
        result[relative.as_posix()] = data
    missing = FILES - result.keys()
    if missing:
        raise ValueError(f'missing release files: {sorted(missing)}')
    return result


def export(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.is_relative_to(root):
        raise ValueError('output must be outside the skill directory')
    index = json.loads((root/'evidence/index.json').read_text())
    if index.get('distribution', {}).get('profile') != 'public':
        raise ValueError('evidence index is not prepared for public distribution')
    if any(index['roots'].get(key) for key in ('source', 'history', 'filesystem')):
        raise ValueError('external roots must be unconfigured in a public release')
    load_catalog(root/'references/experiences')
    audit = audit_index(root, index)
    if not audit['passed']:
        raise ValueError(f'evidence integrity check failed: {audit["issues"]}')
    data = payloads(root)
    manifest = dict(schema_version=1, scope='Standalone skill source distribution',
                    source_revision=json.loads(data['migration-source.json'])['source_revision'],
                    files={name: dict(sha256=hashlib.sha256(value).hexdigest(), bytes=len(value))
                           for name, value in data.items()},
                    evidence_integrity=audit['integrity'], current_target_validation='not_run')
    data['release-manifest.json'] = (json.dumps(manifest, indent=2)+'\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents accidental replacement of an existing release.
    with output.open('xb') as stream:
        with gzip.GzipFile(filename='', fileobj=stream, mode='wb', mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode='w') as archive:
                for name, value in sorted(data.items()):
                    info = tarfile.TarInfo('vla-inference-optimizer/'+name)
                    info.size, info.mode, info.mtime = len(value), 0o644, 0
                    archive.addfile(info, io.BytesIO(value))
    return dict(files=len(data), archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                evidence_integrity=audit['integrity'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export(ROOT, args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
