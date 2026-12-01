"""Search metadata conservatively: a match is a candidate, never acceptance."""

from pathlib import Path
import ast

import yaml


def _check_implementation(root, reference):
    if not isinstance(reference, str) or not reference.startswith("src/"):
        raise ValueError("implementation_ref must name a local src/ path and symbol")
    filename, separator, symbol = reference.partition(":")
    if not separator or not symbol.isidentifier() or ".." in Path(filename).parts:
        raise ValueError("implementation_ref requires a safe local path:symbol")
    for parent in (root, *root.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src/vla_inference").is_dir():
            path = (parent / filename).resolve()
            if not path.is_relative_to((parent / "src").resolve()) or not path.is_file():
                raise ValueError(f"missing local implementation: {reference}")
            names = {node.name for node in ast.parse(path.read_text()).body
                     if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))}
            if symbol not in names:
                raise ValueError(f"missing local implementation symbol: {reference}")
            break
    else:
        raise ValueError('cannot validate implementation without the toolkit src/ and pyproject.toml')


def _check_recipe(root, variant_path, reference):
    if not isinstance(reference, str) or not reference.endswith('.md'):
        raise ValueError('recipe_ref must name a local Markdown recipe')
    path = (variant_path.parent / reference).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'missing or unsafe local recipe: {reference}')


def load_catalog(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"experience root does not exist: {root}")
    entries = []
    seen = set()
    variant_ids = set()
    for path in sorted(root.glob("*/experience.yaml")):
        entry = yaml.safe_load(path.read_text())
        for key in ("id", "title", "stage", "patterns", "components", "preconditions",
                    "source", "validation_status", "variants"):
            if not isinstance(entry, dict) or not entry.get(key):
                raise ValueError(f"{path}: missing {key}")
        if entry["id"] in seen or entry["id"] != path.parent.name:
            raise ValueError(f"{path}: duplicate id or id/directory mismatch")
        if entry["stage"] not in ("b", "c", "d"):
            raise ValueError(f"{path}: invalid experience stage")
        if entry["validation_status"] not in ("source_reviewed", "experimental", "target_validated"):
            raise ValueError(f"{path}: invalid validation status")
        seen.add(entry["id"])
        for variant in entry["variants"]:
            variant_path = (path.parent / variant).resolve()
            if not variant_path.is_relative_to(path.parent.resolve()):
                raise ValueError(f"{path}: variant escapes entry")
            data = yaml.safe_load(variant_path.read_text())
            for key in ("id", "backend", "status", "conditions"):
                if not isinstance(data, dict) or not data.get(key):
                    raise ValueError(f"{variant_path}: missing {key}")
            if data["id"] in variant_ids:
                raise ValueError(f"{variant_path}: duplicate variant id")
            variant_ids.add(data["id"])
            if data["backend"] not in ("triton", "tilelang", "reference", "any"):
                raise ValueError(f"{variant_path}: invalid backend")
            if data["status"] not in ("source_reviewed", "experimental", "target_validated", "rejected"):
                raise ValueError(f"{variant_path}: invalid validation status")
            if data["status"] == "target_validated":
                if not data.get("numerical_evidence") or not data.get("performance_evidence"):
                    raise ValueError(f"{variant_path}: target validation requires evidence")
            implementation = data.get('implementation_ref')
            recipe = data.get('recipe_ref')
            if bool(implementation) == bool(recipe):
                raise ValueError(f'{variant_path}: require exactly one implementation_ref or recipe_ref')
            if recipe:
                if data['status'] == 'target_validated':
                    raise ValueError('A recipe without an implementation cannot be target_validated')
                _check_recipe(root, variant_path, recipe)
            else:
                _check_implementation(root, implementation)
        entries.append((path, entry))
    if not entries:
        raise ValueError(f"experience catalog is empty: {root}")
    return entries


def search(root, *, pattern=None, component=None, backend=None, stage=None):
    matches = []
    for path, entry in load_catalog(root):
        if pattern and pattern not in entry["patterns"]:
            continue
        if component and component not in entry["components"]:
            continue
        if stage and stage != entry["stage"]:
            continue
        variants = []
        for relative in entry["variants"]:
            variant = yaml.safe_load((path.parent / relative).read_text())
            variant.setdefault('validation_context', {
                'scope': 'recorded_conditions_only',
                'current_target_validation': 'requires_separate_acceptance',
                'evidence_integrity': 'not_checked_by_search',
            })
            conditions = variant["conditions"]
            variant_component = conditions.get("component") if isinstance(conditions, dict) else None
            if component and variant_component and component != variant_component:
                continue
            if backend is None or variant["backend"] in (backend, "any"):
                variants.append(variant)
        if variants:
            matches.append({"id": entry["id"], "title": entry["title"],
                            "status": entry["validation_status"],
                            "preconditions": entry["preconditions"],
                            "path": str(path), "variants": variants})
    return matches
