"""98D handshake for the isolated VLA evaluation adapter."""

TASKS = {
    "bimanual_assembly": (46, 44),
    "bimanual_hanoi": (46, 44),
    "bimanual_photograph": (46, 44),
    "fold_glasses": (23, 22),
    "hammer_nail": (23, 22),
    "pinch_tongs": (23, 22),
    "pick_bucket": (23, 22),
    "click_mouse": (23, 22),
    "water_plant": (23, 22),
    "bimanual_microwave_cook": (46, 44),
    "bimanual_unlock_ipad": (46, 44),
}

OUTPUTS = {"action": "Action"}
PROMPT_CONTRACT = "joint98-fast-only-action-prefix-v1"

def validate_server_metadata(metadata, task, randomization="rand_obj", expected_step=None):
    step = metadata.get("posttrain_step")
    if expected_step is not None and step != expected_step:
        raise ValueError("stepcurve_posttrain_identity")
    if task not in TASKS or randomization != "rand_obj":
        raise ValueError("prompt_ab_task_or_randomization")
    variant, seed = metadata.get("prompt_variant"), metadata.get("seed")
    if variant not in OUTPUTS or type(seed) is not int or seed not in (0,):
        raise ValueError("prompt_ab_variant_seed")
    state, action = TASKS[task]
    expected = dict(
        policy_family="internvla_a1_5_ego98_posttrain", model_state_dim=98,
        model_action_dim=98, prediction_horizon=50, native_state_dim=state,
        native_action_dim=action, task=task, randomization="rand_obj",
        condition_version="dexjoco-semantic98-world-v1", posttrained=True,
        action_representation="absolute_eef_xyz_rotvec_allegro",
        tokenize_state=False, student_entries=953,
        statistics_key="dexjoco_dual_arm" if state == 46 else "dexjoco_single_arm",
        evaluation_protocol="joint98_reference_async_chunk50_threshold24_v1",
        inference_backend="standard", num_inference_steps=10,
        evaluator_action_horizon=30, replan_ratio=0.8,
        seed=seed, inference_seed=seed, prompt_variant=variant,
        prompt_contract=PROMPT_CONTRACT, prompt_output=OUTPUTS[variant],
    )
    for key, value in expected.items():
        if type(metadata.get(key)) is not type(value) or metadata[key] != value:
            raise ValueError("prompt_ab_metadata:" + key)
    if "resume_lr" in metadata:
        raise ValueError("fresh_evaluation_must_not_claim_resume")
    warm = metadata.get("warmup", {})
    if warm.get("passed") is not True or warm.get("calls") != 2 or warm.get("seed_reset") != seed:
        raise ValueError("prompt_ab_warmup_seed")
    return dict(metadata)

def validate_joint_result(contract, episodes, seed, variant, step=None):
    metadata = validate_server_metadata(contract["metadata"], contract["metadata"]["task"], expected_step=step)
    expected = dict(episodes=episodes, seed=seed, prediction_horizon=50,
                    evaluator_action_horizon=30, replan_ratio=0.8, randomize_dynamics=False)
    if any(contract.get(k) != v for k,v in expected.items()):
        raise RuntimeError("prompt_ab_result_protocol")
    if metadata["seed"] != seed or metadata["prompt_variant"] != variant:
        raise RuntimeError("prompt_ab_result_identity")
    result = contract["result"]
    if result["episodes"] != episodes or not 0 <= result["successes"] <= episodes:
        raise RuntimeError("prompt_ab_result_counts")
    outcomes = result["episode_outcomes"]
    if len(outcomes) != episodes or sum(outcomes) != result["successes"] or any(type(x) is not bool for x in outcomes):
        raise RuntimeError("prompt_ab_episode_outcomes")
