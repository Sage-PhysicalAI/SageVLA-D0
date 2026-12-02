"""Read the live robot's joint order and Isaac controller parameters for Shadow98."""
import numpy as np


def array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def joint_values(value, width):
    values = array(value).reshape(-1)
    if len(values) == 1:
        values = np.repeat(values, width)
    if len(values) != width:
        raise ValueError("action field width")
    return values.tolist()


def export_runtime(env):
    robot = env.scene["robot"]
    names = list(robot.joint_names)
    terms = []
    for key in env.action_manager.active_terms:
        term = env.action_manager.get_term(key)
        indices = term._joint_ids
        if isinstance(indices, slice):
            indices = range(len(names))[indices]
        term_names = [names[i] for i in indices]
        terms.append({
            "name": key, "action_type": type(term).__name__, "clip": term.cfg.clip,
            "joint_names": term_names, "scale": joint_values(term._scale, len(term_names)),
            "offset": joint_values(term._offset, len(term_names)),
        })
    return {
        "joint_names": names, "body_names": list(robot.body_names),
        "default_joint_pos": array(robot.data.default_joint_pos[0]).tolist(),
        "joint_limits": array(robot.data.joint_pos_limits[0]).tolist(),
        "terms": terms, "step_dt": float(env.step_dt), "robot_type": env.cfg.robot_type,
        "no_hash": True,
    }
