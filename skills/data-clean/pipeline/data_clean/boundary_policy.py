"""Explicit unit-specific boundary policies confirmed from retained samples."""


def boundary_rule(dataset, family):
    if family not in {'ur', 'allegro_v5', 'inspire_dftp', 'inspire_f1'}:
        raise ValueError(f'No confirmed boundary units and thresholds for {family}')
    if family == 'ur':
        limits = {
            'joint_left': (.003, .006), 'joint_right': (.003, .006),
            'action_left': (.004, .006), 'action_right': (.004, .006),
            'gripper_left': (.005, .008), 'gripper_right': (.005, .008),
            'gripper_action_left': (.005, .01), 'gripper_action_right': (.005, .01)}
    else:
        hand = (.0047, .0093) if family == 'allegro_v5' else (3, 4)
        limits = {'stationary_0': (.001, .002), 'stationary_1': hand}
        for name, spec in dataset['schema'].items():
            if name.startswith('stationary_') and spec['field'].startswith('action.'):
                limits[name] = (0, 0) if spec['field'] == 'action.hand_joint' and family != 'allegro_v5' else (.0005, .001)
    limits = {name: {'max_span': span, 'max_noise': noise}
              for name, (span, noise) in limits.items() if name in dataset['schema']}
    return {'id': 'trim_noise_boundaries', 'name': 'robust_boundary_static',
            'params': {'signals': limits, 'median_window': 9, 'keep_frames': 5,
                       'min_duration_s': .5, 'boundaries': 'both'},
            'on_hit': 'drop_redundant_frames', 'on_unable': 'error'}
