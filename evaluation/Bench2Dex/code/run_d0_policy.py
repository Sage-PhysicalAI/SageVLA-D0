"""Run the official Bench2Dex entry point with the D0 observation fields."""
import os
from pathlib import Path
import sys
import traceback

CAMERAS = ("cam_wrist_right", "cam_wrist_left", "cam_stereo_left", "cam_stereo_right")


def d0_observation(native, frames, robot_art, *, instruction=None, robot_state=None, robot_key=None):
    qpos = native._policy_qpos(robot_art, robot_state)
    if robot_key:
        qpos = native._remote_qpos_reindex(qpos, robot_key, robot_art)
    images = {}
    for name in CAMERAS:
        frame = frames.get(name)
        if frame is None or frame.rgb is None:
            raise ValueError(f"Missing D0 camera: {name}")
        images[name] = {"rgb": frame.rgb}
    return {
        "observation": images,
        "joint_names": native._runtime_joint_names(robot_art),
        "joint_action": native._split_legacy_joint_action(qpos),
        "pointcloud": None,
        "language": instruction or "",
    }


def main(timeout_s=30.0):
    from functools import partial
    bench = Path(os.environ["BENCH2DEX_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(bench))
    sys.argv[0] = str(bench / "run_policy.py")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from policy_rpc import RemotePolicyClient
    import run_policy as native

    native.RemotePolicyClient = partial(RemotePolicyClient, timeout_s=timeout_s)
    native._build_remote_policy_obs = partial(d0_observation, native)
    code = 0
    try:
        native.main()
    except Exception:
        traceback.print_exc()
        code = 1
    finally:
        native.simulation_app.close()
        sys.stdout.flush()
        sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
