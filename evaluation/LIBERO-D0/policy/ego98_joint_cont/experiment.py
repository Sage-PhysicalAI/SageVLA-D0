"""Pure frozen C350 fresh-60k contract; no source, tensor or device access."""

INITIALIZATION_STEP = 350000
SOURCE_CHECKPOINT_VERSION = "m1-fullpool-v210-complete-phaseinit-v4"
SOURCE_CHECKPOINT = "/path/to/private-resource"
CHECKPOINT_SCHEMA = "libero_c350_cont_loss111_bs4_60k_complete_v1"
RECIPE_SCHEMA = "libero_c350_cont_loss111_bs4_60k_v1"
TRAINING_STEPS = 60000
SAVE_EVERY = 10000
PEAK_LR = 1e-4
WARMUP = 3000
FLOOR_LR = 1e-6
PROBE_REAL_INPUTS = (
    ("bimanual_assembly", 19811),
    ("fold_glasses", 20317),
    ("bimanual_hanoi", 20581),
    ("hammer_nail", 20749),
)
# Bounds inherit the already-closed pooled-statistics population receipt; no
# source table/sample is reopened to choose or test these fresh probe indices.
PROBE_TASK_FRAME_BOUNDS = {
    "bimanual_assembly": 54170,
    "fold_glasses": 53632,
    "bimanual_hanoi": 107321,
    "hammer_nail": 21571,
}
PROBE_SYNTHETIC_INPUTS = (29611, 29612, 29613, 29614)


def require_initialization_step(value):
    if type(value) is not int or value != INITIALIZATION_STEP:
        raise ValueError("bound_350000_initialization_required")


def require_initialization_checkpoint(checkpoint, expected_step):
    require_initialization_step(expected_step)
    if str(checkpoint) != SOURCE_CHECKPOINT:
        raise ValueError("exact_bound_350000_checkpoint_path_required")


def pretraining_student(payload, expected_step):
    require_initialization_step(expected_step)
    if (
        payload.get("step") != expected_step
        or payload.get("versions", {}).get("checkpoint") != SOURCE_CHECKPOINT_VERSION
    ):
        raise ValueError("bound_v210_v4_pretraining_checkpoint_required")
    if payload.get("recipe", {}).get("tokenize_state") is not True:
        raise ValueError("text_checkpoint_recipe_required")
    source = payload.get("model")
    if not isinstance(source, dict) or len(source) != 951:
        raise ValueError("exact_951_source_model_required")
    if any("state_proj" in key for key in source):
        raise ValueError("text_source_without_projection_required")
    # Intentionally never return or restore pretraining optimizer/scheduler/RNG.
    return source


def storage_requirement(step):
    """Owned retained checkpoints plus one checkpoint workspace; evaluation admitted separately."""
    if type(step) is not int or not 0 <= step <= TRAINING_STEPS or step % SAVE_EVERY:
        raise ValueError("normal_10000_save_boundary_required")
    remaining = (TRAINING_STEPS - step) // SAVE_EVERY + (step != 0)
    return {
        "remaining_saves_including_current": remaining,
        "required_bytes": (remaining + 1) * 17 * 2**30,
        "required_inodes": remaining * 4 + 256,
        "policy": "owned_remaining17gib_plus_one17gib_workspace_no_unlaunched_eval_v2",
    }
