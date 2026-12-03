"""New isolated full-base/strict-teacher constructor with native state text."""
from lerobot.datasets.pretraining_layout import identifier

import importlib.util
import inspect
from pathlib import Path
from state_text import text_configuration, require_text_model, install_text_suffix

ROOT = Path(__file__).resolve().parent
M1 = ROOT.parent
spec = importlib.util.spec_from_file_location(
    "text98_complete_base_constructor", M1 / "model_builder/model_entry.py"
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
original_configuration = original.configuration


def configuration():
    return text_configuration(original_configuration())


def setup():
    original.setup()
    import sys

    sys.path.insert(0, str(ROOT))


def build(stage, *, single_gpu_evaluation=False):
    setup()
    source = inspect.getsource(original.build)
    seam = "assert torch.cuda.device_count()==1\n    torch.cuda.set_device(0); torch.cuda.set_per_process_memory_fraction(0.90)"
    assert source.count(seam) == 1
    if not single_gpu_evaluation:
        source = source.replace(
            seam,
            "assert torch.cuda.device_count()==8\n    torch.cuda.set_device(int(os.environ['LOCAL_RANK'])); torch.cuda.set_per_process_memory_fraction(0.90)",
        )
    old = "from base98_mapping import apply_mapping,TEACHER"
    if source.count(old) != 1:
        raise ValueError("complete constructor mapping seam changed")
    source = source.replace(old, "from state_text_mapping import apply_mapping,TEACHER")
    old_gc = "policy.config.gradient_checkpointing=True\n    policy.model.gradient_checkpointing_enable()"
    if source.count(old_gc) != 1:
        raise ValueError("gradient checkpointing constructor seam changed")
    source = source.replace(
        old_gc,
        "policy.config.gradient_checkpointing=False\n    policy.model.gradient_checkpointing_disable()",
    )
    scope = dict(original.__dict__, configuration=configuration, SEED=2026101522)
    exec(compile(source, "<independent-state-text98-constructor>", "exec"), scope)
    policy, report = scope["build"](stage)
    report.update(require_text_model(policy))
    install_text_suffix(policy)
    report["foresight_suffix_start"] = 0
    from model_candidate import install

    policy = install(policy)
    from install_ce import install as install_bounded_ce

    policy = install_bounded_ce(policy)
    report["ce_workspace"] = policy.model.ce_workspace_version
    assert policy.config.gradient_checkpointing is False
    assert policy.model.gradient_checkpointing_enabled is False
    expert = policy.model.qwen3_5_with_expert
    assert expert.qwen3_5.language_model.gradient_checkpointing is False
    assert expert.qwen3_5.visual.gradient_checkpointing is False
    assert expert.action_expert.gradient_checkpointing is False
    report["gradient_checkpointing"] = False
    report["max_prompt_length"] = 1536
    report["alignment_version"] = identifier("aligned-state-action-cross-entropy")
    return policy, report
