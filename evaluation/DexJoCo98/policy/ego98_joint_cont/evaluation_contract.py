"""Metadata for DexJoCo joint policy inference."""

TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)
PROTOCOL = "joint98_reference_async_chunk50_threshold24_v1"


def evaluation_metadata(payload, task, checkpoint):
    if task not in TASKS:
        raise ValueError("unsupported_joint_task")
    recipe = payload["recipe"]
    expected = {
        "state_dim": 98, "action_dim": 98, "tokenize_state": False, "horizon": 50,
        "action_semantics": "world_translation_delta_relative_rot6d_absolute_faas",
    }
    for key, value in expected.items():
        if recipe.get(key) != value:
            raise ValueError("joint_recipe_mismatch:" + key)
    dual = task.startswith("bimanual_")
    robot = "dexjoco_dual_arm" if dual else "dexjoco_single_arm"
    if set(payload["statistics"]) != {"dexjoco_single_arm", "dexjoco_dual_arm"}:
        raise ValueError("joint_pooled_statistics_required")
    return {
        "policy_family": "internvla_a1_5_ego98_posttrain",
        "model_state_dim": 98,
        "model_action_dim": 98,
        "prediction_horizon": 50,
        "native_state_dim": 46 if dual else 23,
        "native_action_dim": 44 if dual else 22,
        "task": task,
        "randomization": "rand_obj",
        "posttrained": True,
        "condition_version": "dexjoco-semantic98-world-v1",
        "action_representation": "absolute_eef_xyz_rotvec_allegro",
        "initialization_route": ("joint_third_350k_continuous98_loss111_resume160_to200k"
                                 if recipe.get("schema") == "dexjoco_c350_resume160_extend200_v1"
                                 else recipe.get("schema")),
        "posttrain_step": payload.get("step"),
        "resume_step": recipe.get("resume_step"),
        "resume_checkpoint": recipe.get("resume_checkpoint"),
        "schedule_extension": recipe.get("schedule_extension"),
        "capacity_policy": recipe.get("capacity_policy"),
        "training_target_step": recipe.get("steps"),
        "checkpoint_path": str(checkpoint),
        "checkpoint_schema": payload.get("schema"),
        "recipe_schema": recipe.get("schema"),
        "initialization_step": recipe.get("initialization_step"),
        "action_video_fast_weights": recipe.get("action_video_fast_weights"),
        "tokenize_state": False,
        "statistics_key": robot,
        "evaluation_protocol": PROTOCOL,
        "inference_backend": "standard",
        "num_inference_steps": 10,
        "evaluator_action_horizon": 30,
        "replan_ratio": 0.8,
        "seed": 0,
    }
