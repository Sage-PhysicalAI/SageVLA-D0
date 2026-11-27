"""Pure, fail-closed contract for the joint100k evaluation (not training)."""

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


from release_paths import dexjoco_checkpoint as checkpoint_path

STEPS = (200000,)

def evaluation_metadata(payload, complete, task, step):
    if type(step) is not int or step not in STEPS:
        raise ValueError("unapproved_posttrain_step")
    if task not in TASKS:
        raise ValueError("unsupported_joint_task")
    if (
        payload.get("schema") != "dexjoco_c350_resume160_complete_v1"
        or payload.get("step") != step
    ):
        raise ValueError("joint100000_checkpoint_required")
    if complete.get("passed") is not True or complete.get("step") != step:
        raise ValueError("joint100000_complete_required")
    marker = dict(schema="dexjoco_c350_resume160_complete_v1",
        recipe_schema="dexjoco_c350_resume160_extend200_v1", initialization_step=350000,
        training_steps=200000, scheduler_decay=200000, student_entries=953,
        adam_entries=951, rank_rng=8, tokenize_state=False,
        action_video_fast_weights=[1.,1.,1.], all_saved_values_equal=True,
        resume_step=160000, resume_checkpoint='/path/to/private-resource',
        projection_initialization="restored_trained_post160000_not_reinitialized",
        capacity_policy='disabled_by_explicit_user_c350_resume160_20261030', capacity_reservation_check=False)
    for key,value in marker.items():
        if type(complete.get(key)) is not type(value) or complete[key] != value:
            raise ValueError("point_complete_binding:" + key)
    recipe = payload["recipe"]
    if (
        type(recipe.get("initialization_step")) is not int
        or recipe["initialization_step"] != 350000
    ):
        raise ValueError("bound_initialization_step_required")
    expected = {
        "schema": "dexjoco_c350_resume160_extend200_v1",
        "state_dim": 98,
        "action_dim": 98,
        "tokenize_state": False,
        "projection_initialization": "restored_trained_post160000_not_reinitialized",
        "horizon": 50,
        "steps": 200000,
        "save_every": 10000, "warmup": 3000, "lr": 1e-4, "floor_lr": 1e-6,
        "gbs": 32, "seed": 42,
        "initialization_step": recipe["initialization_step"],
        "initialization_checkpoint": "/path/to/private-resource",
        "initialization_source_schema": "m1-fullpool-v210-complete-phaseinit-v4",
        "initialization_model_key": "model",
        "initialization_mode": "complete_post160000_model_adam_rng_cursor_restore",
        "resume_checkpoint": '/path/to/private-resource',
        "resume_step": 160000, "additional_steps": 40000,
        "source_checkpoint_schema": "dexjoco_c350_cont_loss111_complete_v1",
        "source_recipe_schema": "dexjoco_c350_cont_loss111_200k_v1",
        "schedule_extension": "original200k_cosine_absolute_step_no_rewarmup",
        "capacity_policy": 'disabled_by_explicit_user_c350_resume160_20261030', "capacity_reservation_check": False,
        "action_video_fast_weights": [1.0, 1.0, 1.0],
        "statistics": "masked all-frame pooled single/dual",
        "action_semantics": "world_translation_delta_relative_rot6d_absolute_faas",
    }
    for key, value in expected.items():
        if type(recipe.get(key)) is not type(value) or recipe[key] != value:
            raise ValueError("joint_recipe_mismatch:" + key)
    if "resume_lr" in recipe:
        raise ValueError("fresh_training_must_not_have_resume_schedule")
    if tuple(recipe["tasks"]) != TASKS:
        raise ValueError("joint_task_set_mismatch")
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
        "initialization_route": "joint_third_350k_continuous98_loss111_resume160_to200k",
        "posttrain_step": step,
        "resume_step": 160000, "resume_checkpoint": '/path/to/private-resource',
        "schedule_extension": "original200k_cosine_absolute_step_no_rewarmup",
        "capacity_policy": 'disabled_by_explicit_user_c350_resume160_20261030',
        "training_target_step": 200000,
        "checkpoint_path": checkpoint_path(step),
        "checkpoint_schema": payload["schema"],
        "recipe_schema": recipe["schema"],
        "initialization_step": recipe["initialization_step"],
        "action_video_fast_weights": [1.0, 1.0, 1.0],
        "tokenize_state": False,
        "statistics_key": robot,
        "evaluation_protocol": PROTOCOL,
        "inference_backend": "standard",
        "num_inference_steps": 10,
        "evaluator_action_horizon": 30,
        "replan_ratio": 0.8,
        "seed": 0,
    }
