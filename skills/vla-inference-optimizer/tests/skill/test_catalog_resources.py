import re
import shutil
from pathlib import Path

import pytest

from vla_inference.experience import load_catalog, search

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT
CATALOG = SKILL / "references" / "experiences"


def test_portable_recipes_remain_experimental_and_backend_specific():
    entries = load_catalog(CATALOG)
    assert len(entries) >= 1
    assert len(entries) >= 17
    assert all(entry["validation_status"] == "experimental" for _, entry in entries)
    assert search(CATALOG, component="ae", pattern="norm_gemm", backend="triton")
    assert not search(CATALOG, component="ae", pattern="norm_gemm", backend="tilelang")
    assert not search(CATALOG, component="vlm", pattern="time_conditioning")


def test_operational_resources_have_no_private_source_dependency():
    # Attribution stays in the distribution's legal notices; workflows are portable.
    for root in (SKILL / "SKILL.md", SKILL / "agents", SKILL / "references",
                 ROOT / "src", ROOT / "docs", ROOT / "benchmarks", ROOT / "README.md",
                 ROOT / "THIRD_PARTY_NOTICES.md"):
        files = [root] if root.is_file() else root.rglob("*")
        for path in files:
            if path.is_file() and path.suffix in (".py", ".md", ".yaml"):
                content = path.read_text().lower()
                assert "realtime-vla" not in content, path
                assert "fluxvla" not in content, path
                assert not re.search(r"(?<![\w])external:", content), path


def test_ae_and_vlm_search_select_separate_shape_variants():
    ae = search(CATALOG, component="ae", pattern="tiling", backend="triton")
    vlm = search(CATALOG, component="vlm", pattern="tiling", backend="triton")
    assert ae[0]["variants"] and vlm[0]["variants"]
    assert all(v["conditions"]["component"] == "ae" for v in ae[0]["variants"])
    assert all(v["conditions"]["component"] == "vlm" for v in vlm[0]["variants"])
    assert {v["id"] for v in ae[0]["variants"]}.isdisjoint(v["id"] for v in vlm[0]["variants"])


def test_skill_and_case_relative_document_links_resolve():
    for document in SKILL.rglob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", document.read_text()):
            if "://" not in target and not target.startswith("#"):
                assert (document.parent / target.split("#")[0]).exists(), (document, target)


def test_catalog_rejects_variant_path_escape(tmp_path):
    entry = tmp_path / "bad"
    entry.mkdir()
    (entry / "experience.yaml").write_text(
        "id: bad\ntitle: Bad\nstage: d\npatterns: [gemm]\ncomponents: [ae]\n"
        "preconditions: [fixed]\nsource: unit\nvalidation_status: source_reviewed\n"
        "variants: [../outside.yaml]\n")
    with pytest.raises(ValueError, match="escapes"):
        load_catalog(tmp_path)


def test_catalog_cannot_claim_implementation_validation_without_source(tmp_path):
    catalog = tmp_path/'experiences'
    shutil.copytree(CATALOG, catalog)
    with pytest.raises(ValueError, match='without the toolkit'):
        load_catalog(catalog)
