"""Index and verify retained evidence without turning historical results into acceptance."""

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics

EVIDENCE_FIELDS = ('numerical_evidence', 'performance_evidence', 'integration_evidence', 'context_evidence')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_yaml(path):
    import yaml

    return yaml.load(Path(path).read_text(), Loader=getattr(yaml, 'CSafeLoader', yaml.SafeLoader))


def pointer_value(document, pointer):
    if not pointer:
        return document
    if not pointer.startswith('/'):
        raise ValueError('evidence fragments must be JSON pointers beginning with /')
    value = document
    for key in pointer[1:].split('/'):
        key = key.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            if not key.isdigit() or (len(key) > 1 and key.startswith('0')):
                raise ValueError('invalid JSON array index')
            value = value[int(key)]
        else:
            value = value[key]
    return value


def bounded_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f'evidence path escapes its root: {relative}')
    return path


def references(data):
    for field in EVIDENCE_FIELDS:
        values = data.get(field, [])
        if isinstance(values, (dict, str)):
            values = [values]
        for value in values:
            reference = {'path': value} if isinstance(value, str) else value
            if not isinstance(reference, dict) or not isinstance(reference.get('path'), str):
                raise ValueError(f'invalid {field} reference: {value!r}')
            yield field, reference


def compact(value):
    """Derived overview only; raw sample files remain separately identified."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == 'samples_ms' and isinstance(item, list):
                result['samples_summary'] = {'n': len(item), 'p50_ms': statistics.median(item) if item else None,
                                             'min_ms': min(item) if item else None, 'max_ms': max(item) if item else None}
            elif key not in ('traceback', 'stdout', 'stderr'):
                result[key] = compact(item)
        return result
    if isinstance(value, list):
        return [compact(item) for item in value]
    return value


def build_index(root, source_root, history_root, *, bundle_max_bytes=512 * 1024):
    root, source_root, history_root = map(lambda p: Path(p).resolve(), (root, source_root, history_root))
    artifacts, variants, manifests = {}, {}, {}
    parsed_json = {}
    bundle = root / 'evidence/artifacts'
    bundle.mkdir(parents=True, exist_ok=True)

    def add(path, expected, locator, *, expected_from):
        identity = json.dumps([locator, expected], sort_keys=True)
        key = hashlib.sha256(identity.encode()).hexdigest()[:24]
        if key in artifacts:
            return key
        actual = sha256(path) if path.is_file() else None
        status = 'missing' if actual is None else 'unhashed' if not expected else 'verified' if actual == expected else 'hash_mismatch'
        record = dict(locator=locator, expected_sha256=expected, expected_from=expected_from,
                      observed_sha256=actual, status_at_index=status,
                      bytes=path.stat().st_size if path.is_file() else None, bundled_path=None)
        if status == 'verified' and path.stat().st_size <= bundle_max_bytes and path.suffix in ('.json', '.yaml', '.md', '.txt'):
            target = bundle / (actual + path.suffix)
            if not target.exists():
                shutil.copyfile(path, target)
            elif sha256(target) != expected:
                raise ValueError(f'bundled evidence was modified: {target}')
            record['bundled_path'] = str(target.relative_to(root))
        artifacts[key] = record
        return key

    def add_ref(ref, field, scope, base, root_name, prefix='', manifest=None):
        filename, _, fragment = ref['path'].partition('#')
        if Path(filename).is_absolute():
            path = Path(filename).resolve()
            root_name, relative = 'filesystem', str(path.relative_to('/'))
        else:
            path = bounded_path(base, filename)
            relative = str(Path(prefix) / filename) if prefix else filename
        expected = ref.get('sha256')
        origin = 'variant'
        if not expected and manifest is not None:
            expected = manifest.get(relative, {}).get('sha256')
            origin = 'archive_manifest'
        key = add(path, expected, dict(root=root_name, path=relative), expected_from=origin)
        pointer_status = 'not_applicable'
        if fragment:
            pointer_status = 'unavailable'
            if artifacts[key]['status_at_index'] == 'verified':
                try:
                    if path not in parsed_json:
                        parsed_json[path] = json.loads(path.read_text())
                    pointer_value(parsed_json[path], fragment)
                    pointer_status = 'verified'
                except (ValueError, KeyError, IndexError, TypeError):
                    pointer_status = 'invalid_pointer'
        return dict(kind=field, scope=scope, artifact=key, pointer=fragment or None,
                    pointer_status_at_index=pointer_status, original_reference=ref['path'])

    catalog = root / 'references/experiences'
    for family in sorted(catalog.glob('*/experience.yaml')):
        for relative in read_yaml(family)['variants']:
            variant_path = bounded_path(family.parent, relative)
            data = read_yaml(variant_path)
            row = dict(metadata=str(variant_path.relative_to(root)), metadata_sha256=sha256(variant_path),
                       recorded_status=data['status'], conditions=data['conditions'],
                       applicability='Recorded conditions only; no transfer to a new target',
                       current_target_validation='not_run', references=[])
            for field, ref in references(data):
                current = data.get('validation_context', {}).get('scope') == 'recorded_run'
                row['references'].append(add_ref(ref, field, 'recorded_run' if current else 'historical_target',
                                                root if current else source_root, 'skill' if current else 'source'))
            history = data.get('historical_validation')
            if history:
                archive_id = history['archive_id']
                archive = bounded_path(history_root, archive_id)
                metadata_path = bounded_path(archive, history['original_variant'])
                metadata_key = add(metadata_path, history['sha256'],
                    dict(root='history', path=str(Path(archive_id) / history['original_variant'])), expected_from='historical_validation')
                row['references'].append(dict(kind='archived_variant', scope='historical_integration',
                                              artifact=metadata_key, pointer=None))
                if artifacts[metadata_key]['status_at_index'] == 'verified':
                    manifest_path = archive / 'manifest.json'
                    if archive_id not in manifests:
                        manifests[archive_id] = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
                    old = read_yaml(metadata_path)
                    row['historical_conditions'] = old.get('conditions')
                    for field, ref in references(old):
                        filename = ref['path'].split('#')[0]
                        prefix = '' if filename.startswith('experiments/') else 'toolkit_before'
                        # Resolve against the archive, but keep the full locator beneath the history root.
                        relative_archive = str(Path(prefix) / filename)
                        manifest = manifests[archive_id]
                        enriched = dict(ref)
                        if not enriched.get('sha256'):
                            enriched['sha256'] = manifest.get(relative_archive, {}).get('sha256')
                        item = add_ref(enriched, field, 'historical_integration', archive / prefix,
                                       'history', str(Path(archive_id) / prefix))
                        artifacts[item['artifact']]['expected_from'] = ('archived_variant' if ref.get('sha256') else 'archive_manifest')
                        row['references'].append(item)
            variants[data['id']] = row
    from .run_context import collect_context

    contexts = {}
    for variant in variants.values():
        if variant['recorded_status'] != 'target_validated':
            continue
        for ref in variant['references']:
            locator = artifacts[ref['artifact']]['locator']
            if locator['root'] != 'source':
                continue
            parent = bounded_path(source_root, locator['path']).parent
            run = parent.parent if parent.name == 'acceptance' else parent
            if not (run/'provenance.json').is_file():
                continue
            key = str(run.relative_to(source_root))
            variant['run_context'] = key
            if key in contexts:
                break
            criteria_path = run/'criteria.json' if (run/'criteria.json').is_file() else run.parent/'criteria.json'
            criteria = json.loads(criteria_path.read_text()) if criteria_path.is_file() else {}
            context = collect_context(run, variant['conditions'].get('model'), criteria)
            stage_report = json.loads((run/'results.json').read_text()) if (run/'results.json').is_file() else {}
            expected = {item['path']: item['sha256'] for stage in stage_report.get('stages', {}).values()
                        for item in stage.get('evidence_files', [])}
            sources = list(context['sources'])
            if criteria_path.is_file():
                sources.append(dict(path=str(criteria_path.relative_to(source_root)), sha256=sha256(criteria_path), absolute=True))
            context['indexed_sources'] = []
            for item in sources:
                path = source_root/item['path'] if item.get('absolute') else run/item['path']
                relative = str(path.relative_to(source_root))
                pin = expected.get(item['path'], item['sha256'])
                artifact = add(path, pin, dict(root='source', path=relative),
                               expected_from='historical_stage_report' if item['path'] in expected else 'migration_snapshot')
                context['indexed_sources'].append(artifact)
            context['current_target_validation'] = 'not_run'
            contexts[key] = context
            break
    context_path = root/'evidence/run-contexts.json'
    context_path.write_text(json.dumps(contexts, indent=2) + '\n')
    result = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Historical evidence inventory; file integrity is not model acceptance',
                  roots=dict(source=str(source_root), history=str(history_root), skill=str(root), filesystem='/'),
                  bundle_max_bytes=bundle_max_bytes, artifacts=artifacts, variants=variants,
                  derived_summaries=[dict(path='evidence/run-contexts.json', sha256=sha256(context_path),
                      role='Historical configuration and observations; not new target acceptance')],
                  archive_manifests={name: dict(path=str(Path(name)/'manifest.json'),
                      sha256=sha256(history_root/name/'manifest.json')) for name in manifests if (history_root/name/'manifest.json').is_file()})
    result['summary'] = dict(variants=len(variants), artifacts=len(artifacts),
                            integrity=dict(Counter(a['status_at_index'] for a in artifacts.values())),
                            bundled=sum(bool(a['bundled_path']) for a in artifacts.values()),
                            bundled_bytes=sum(p.stat().st_size for p in bundle.iterdir() if p.is_file()))
    return result


def audit_index(root, index, *, verify_external=False, roots=None):
    root = Path(root).resolve()
    roots = {**index['roots'], **(roots or {}), 'skill': str(root)}
    statuses, external, cache = {}, {}, {}

    def external_path(locator):
        base = roots.get(locator['root'])
        return bounded_path(base, locator['path']) if base else None

    for key, artifact in index['artifacts'].items():
        expected = artifact['expected_sha256']
        bundle = artifact.get('bundled_path')
        path = bounded_path(root, bundle) if bundle else None
        def check(candidate):
            if candidate is None:
                return 'root_not_configured'
            if not candidate.is_file():
                return 'missing'
            actual = sha256(candidate)
            return 'unhashed' if not expected else 'verified' if actual == expected else 'hash_mismatch'
        if bundle:
            statuses[key] = check(path)
        elif verify_external:
            locator = artifact['locator']
            path = external_path(locator)
            statuses[key] = check(path)
        else:
            statuses[key] = 'external_not_checked'
        if verify_external:
            locator = artifact['locator']
            remote = external_path(locator)
            external[key] = check(remote)
        if path and statuses[key] == 'verified' and path.suffix == '.json':
            cache[key] = path
    issues = []
    for key, artifact in index['artifacts'].items():
        if artifact.get('status_at_index') != 'verified':
            issues.append(dict(artifact=key, status='index_recorded_' + artifact.get('status_at_index', 'unknown')))
    for summary in index.get('derived_summaries', []):
        path = bounded_path(root, summary['path'])
        if not path.is_file() or sha256(path) != summary['sha256']:
            issues.append(dict(path=summary['path'], status='derived_summary_missing_or_changed'))
    if verify_external:
        for manifest in index.get('archive_manifests', {}).values():
            path = external_path(dict(root='history', path=manifest['path']))
            if path is None:
                issues.append(dict(path=manifest['path'], status='history_root_not_configured'))
            elif not path.is_file() or sha256(path) != manifest['sha256']:
                issues.append(dict(path=manifest['path'], status='archive_manifest_missing_or_changed'))
    for key, status in statuses.items():
        if status not in ('verified', 'external_not_checked'):
            issues.append(dict(artifact=key, status=status))
    for key, status in external.items():
        if status != 'verified':
            issues.append(dict(artifact=key, status='external_' + status))
    for name, variant in index['variants'].items():
        path = bounded_path(root, variant['metadata'])
        if not path.is_file() or sha256(path) != variant['metadata_sha256']:
            issues.append(dict(variant=name, status='stale_metadata'))
        for ref in variant['references']:
            key = ref['artifact']
            if ref.get('pointer_status_at_index') == 'invalid_pointer':
                issues.append(dict(variant=name, artifact=key, status='invalid_pointer_at_index'))
            if ref.get('pointer') and key in cache:
                try:
                    doc = cache[key]
                    if isinstance(doc, Path):
                        cache[key] = json.loads(doc.read_text())
                    pointer_value(cache[key], ref['pointer'])
                except (ValueError, KeyError, IndexError, TypeError):
                    issues.append(dict(variant=name, artifact=key, status='invalid_pointer', pointer=ref['pointer']))
    actual_variants = {read_yaml(p)['id'] for f in (root/'references/experiences').glob('*/experience.yaml')
                       for p in (bounded_path(f.parent, rel) for rel in read_yaml(f)['variants'])}
    for name in actual_variants - index['variants'].keys():
        issues.append(dict(variant=name, status='not_indexed'))
    for name in index['variants'].keys() - actual_variants:
        issues.append(dict(variant=name, status='removed_from_catalog'))
    return dict(passed=not issues, verify_external=verify_external,
                checked_utc=datetime.now(timezone.utc).isoformat(),
                integrity=dict(Counter(statuses.values())), external_integrity=dict(Counter(external.values())),
                current_target_validation='not_run', issues=issues)
