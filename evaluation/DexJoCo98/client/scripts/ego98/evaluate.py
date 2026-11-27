"""Explicit98D runner; original DexJoCo/OpenPI CLI behavior stays unchanged."""

import argparse
import json
from pathlib import Path


def main():
    from ego98_vla_client.contract import TASKS, validate_server_metadata, validate_joint_result

    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted(TASKS))
    parser.add_argument(
        "--randomization", choices=["rand_obj", "rand_full"], required=True
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, choices=(1, 50), default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--joint-reference", action="store_true")
    parser.add_argument("--posttrain-step", type=int, choices=(170000, 180000, 190000, 200000), required=True)
    parser.add_argument("--variant", choices=("action",), required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("fresh_evaluation_output_required")
    from openpi_client.websocket_client_policy import WebsocketClientPolicy

    policy = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = validate_server_metadata(
        policy.get_server_metadata(), args.task, args.randomization, expected_step=args.posttrain_step
    )
    joint = metadata["initialization_route"] == "joint_third_350k_continuous98_loss111_resume160_to200k"
    if joint != args.joint_reference or (joint and args.seed != 0):
        raise ValueError("explicit_joint_reference_seed0_required")
    print({"checked_ego98_server": metadata}, flush=True)
    import yaml
    from ego98_vla_client import eval_dexjoco_openpi as loop

    root = Path(__file__).resolve().parents[2]
    config_path = root / "configs" / args.randomization / f"{args.task}.yaml"
    config = yaml.safe_load(config_path.read_text())
    counts = loop.main(
        config=config_path,
        seed=args.seed,
        rand_full=args.randomization == "rand_full",
        host=args.host,
        port=args.port,
        episodes=args.episodes,
        output=args.output,
        render_mode="rgb_array",
        pad_state_dim46=False,
        action_horizon=30 if joint else 50,
        replan_ratio=0.8,
    )
    from ego98_vla_client.results import verify_result

    result = verify_result(
        args.output, args.episodes, list(config["camera_mapping"].values())
    )
    if not all(row["policy_actions_applied"] > 0 for row in counts):
        raise RuntimeError("No policy action applied during an episode")
    receipt = {
                "rollouts": counts,
                "metadata": metadata,
                "seed": args.seed,
                "episodes": args.episodes,
                "evaluation_protocol": metadata.get(
                    "evaluation_protocol", "vla_official_async_h50"
                ),
                "prediction_horizon": 50,
                "evaluator_action_horizon": 30 if joint else 50,
                "replan_ratio": 0.8,
                "randomize_dynamics": False,
                "result": result,
    }
    validate_joint_result(receipt, args.episodes, args.seed, args.variant, args.posttrain_step)
    (args.output / "EVALUATION_CONTRACT.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
