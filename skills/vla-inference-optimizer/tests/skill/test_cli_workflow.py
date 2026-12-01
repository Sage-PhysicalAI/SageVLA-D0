import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run_script(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
                          capture_output=True, text=True)


def test_new_run_is_pending_and_cannot_pass_acceptance(tmp_path):
    run = tmp_path / "experiment"
    created = run_script("init_experiment.py", "--model", "unit-model", "--output", run,
                         "--model-root", tmp_path, "--source-root", tmp_path)
    assert created.returncode == 0, created.stderr
    report = json.loads((run / "results.json").read_text())
    assert all(stage["status"] == "pending" for stage in report["stages"].values())
    checked = run_script("check_report.py", run, "--stage", "a")
    assert checked.returncode == 1
    assert not json.loads(checked.stdout)["passed"]
    summary = run_script("summarize_experiment.py", run)
    assert summary.returncode == 0
    assert summary.stdout.count("unmeasured") == 30
    again = run_script("init_experiment.py", "--model", "unit-model", "--output", run,
                       "--model-root", tmp_path, "--source-root", tmp_path)
    assert again.returncode != 0


def test_skill_link_is_idempotent_and_preserves_resources(tmp_path):
    destination = tmp_path / "skills"
    first = run_script("install_skill.py", "--destination", destination)
    assert first.returncode == 0, first.stderr
    link = destination / "vla-inference-optimizer"
    assert link.is_symlink()
    assert (link / "references" / "experiences" / "rmsnorm-gemm" / "experience.yaml").is_file()
    assert (link / "src" / "vla_inference" / "experience.py").is_file()
    assert run_script("install_skill.py", "--destination", destination).returncode == 0


def test_relocated_skill_runs_from_another_working_directory(tmp_path):
    relocated = tmp_path / "bundle with spaces" / "vla-inference-optimizer"
    shutil.copytree(ROOT, relocated, ignore=shutil.ignore_patterns(
        "__pycache__", ".pytest_cache", "*.egg-info", "build", ".agents", "experiments"))
    destination = tmp_path / "discovery"
    installed = subprocess.run(
        [sys.executable, str(relocated / "scripts/install_skill.py"),
         "--destination", str(destination)], cwd=tmp_path, capture_output=True, text=True)
    assert installed.returncode == 0, installed.stderr
    linked = destination / "vla-inference-optimizer"
    diagnosed = subprocess.run([sys.executable, str(linked / "scripts/doctor.py")],
                               cwd=tmp_path, capture_output=True, text=True)
    assert diagnosed.returncode == 0, diagnosed.stderr
    paths = json.loads(diagnosed.stdout)
    assert Path(paths['toolkit_root']) == relocated
    assert Path(paths['skill']) == relocated
    assert Path(paths['experiences']) == relocated / "references/experiences"
    for args in (("--validate",), ("--component", "ae", "--pattern", "norm_gemm", "--backend", "triton")):
        checked = subprocess.run(
            [sys.executable, str(linked / "scripts/search_experiences.py"), *args],
            cwd=tmp_path, capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr
    collision = tmp_path / "collision" / "vla-inference-optimizer"
    collision.mkdir(parents=True)
    marker = collision / "keep.txt"
    marker.write_text("existing user skill")
    refused = subprocess.run(
        [sys.executable, str(relocated / "scripts/install_skill.py"),
         "--destination", str(collision.parent)], cwd=tmp_path, capture_output=True, text=True)
    assert refused.returncode != 0
    assert marker.read_text() == "existing user skill"
    recursive = relocated / ".agents/skills"
    refused = subprocess.run(
        [sys.executable, str(relocated / "scripts/install_skill.py"),
         "--destination", str(recursive)], cwd=tmp_path, capture_output=True, text=True)
    assert refused.returncode != 0
    assert not recursive.exists()
