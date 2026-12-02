"""Resolve motion signals from explicit feature names and modality metadata."""
from pathlib import Path
import json
import re

import numpy as np

from .config import load_config

SEMANTIC_REVIEW_REASONS = {'action_semantics_unconfirmed', 'unnamed_state_layout',
                          'invalid_modality_range', 'action_field_missing', 'action_pairing_unresolved'}

def generic_config(audit, output, workers=2, numeric_only=False):
    root = Path(audit['root'])
    info = json.loads((root/'meta/info.json').read_text())
    features = info['features']
    source_parent = next((parent for parent in root.parents if parent.name == 'lerobotv3_raw'), None)
    collection = root.relative_to(source_parent).parts[0] if source_parent else root.name
    schema, rules, notes = {}, [], []
    cameras = [k for k, v in features.items() if v['dtype'] in {'video', 'image'} and not any(s in k.lower() for s in ['depth', 'tactile'])]
    all_videos = [k for k, v in features.items() if v['dtype'] == 'video']
    schema['images'] = {'color_space': 'RGB', 'pixel_range': [0, 255]}
    def signal(name, field, dims):
        schema[name] = {'field': field, 'dims': list(dims), 'representation': 'linear'}
    def rule(rid, name, params, action='drop_episode'):
        rules.append({'id': rid, 'name': name, 'params': params, 'on_hit': action})
    modality = {}
    for filename in ['modality.json', 'modality_state_abs.json']:
        path = root/'meta'/filename
        if path.exists():
            modality = json.loads(path.read_text())
            break
    # Metadata blocks supply semantic correspondence, including nonmatching layouts.
    pairs, joints, grippers = [], [], []
    def modality_field(section, block, spec):
        candidates = [spec.get('original_key'), section + '.' + block,
                      'observation.state' if section == 'state' else 'action']
        return next((field for field in candidates if field in features), None)
    for block, spec in modality.get('state', {}).items():
        field = modality_field('state', block, spec)
        if field not in features or not isinstance(spec.get('start'), int) or not isinstance(spec.get('end'), int):
            continue
        dims = list(range(spec['start'], spec['end']))
        if not dims or max(dims) >= np.prod(features[field]['shape']):
            notes.append({'reason': 'invalid_modality_range', 'field': field, 'block': block})
            continue
        if spec.get('rotation_type') or any(s in block.lower() for s in ['quat', 'rot', 'orientation']):
            continue
        name = re.sub('[^a-zA-Z0-9_]', '_', block)
        signal(name, field, dims)
        # Modality blocks can name joint velocity or torque inside one state
        # vector. Those blocks need their own units and thresholds, and cannot
        # use position zero/spike/static rules just because they name a joint.
        if any(s in block.lower() for s in ['qvel', 'velocity', 'qeffort', 'effort', 'torque', 'current']):
            continue
        if any(s in block.lower() for s in ['joint', 'arm', 'eef', 'ee_pos', 'end_position']):
            joints.append(name)
        if any(s in block.lower() for s in ['gripper', 'hand', 'effector']):
            grippers.append(name)
        action_spec = modality.get('action', {}).get(block)
        if not action_spec:
            continue
        afield = modality_field('action', block, action_spec)
        adims = list(range(action_spec.get('start', 0), action_spec.get('end', 0)))
        if afield not in features or len(adims) != len(dims) or max(adims, default=-1) >= np.prod(features[afield]['shape']):
            continue
        action_name = name + '_action'
        signal(action_name, afield, adims)
        pairs.append((name, action_name, action_spec.get('absolute')))
    # Feature names are authoritative when no modality specification is present.
    if not joints:
        for field, spec in features.items():
            lower = field.lower()
            if spec['dtype'] in {'image', 'video', 'string'} or lower.startswith(('action', 'source', 'next.')):
                continue
            if any(s in lower for s in ['velocity', 'torque', 'effort', 'current', 'fingertip', 'commanded', 'window', 'orientation', 'quat']):
                continue
            if not any(s in lower for s in ['joint_position', 'joint_state', 'joint.position', 'eef_position', 'eef_pose', 'ee_pos', 'state.joints', 'arm_joint', 'hand_joint', 'allegro_joint']):
                continue
            dims = range(3) if any(s in lower for s in ['eef_pose', 'ee_pos', 'eef_position']) else range(int(np.prod(spec['shape'])))
            name = re.sub('[^a-zA-Z0-9_]', '_', field)
            signal(name, field, dims)
            joints.append(name)
            action_field = field.replace('observation.', 'action.', 1) if field.startswith('observation.') else None
            if action_field in features and features[action_field]['shape'] == spec['shape']:
                aname = name+'_action'
                signal(aname, action_field, dims)
                pairs.append((name, aname, None))
    # Named vector dimensions give explicit joints and paired actions without guesses.
    if not joints and 'observation.state' in features:
        names = features['observation.state'].get('names')
        if isinstance(names, dict):
            names = names.get('motors')
        if isinstance(names, list):
            dims = [i for i, name in enumerate(names) if any(s in name.lower() for s in ['joint', 'arm_j', 'shoulder', 'elbow', 'wrist', 'waist', 'forearm']) and 'gripper' not in name.lower()]
            if dims:
                signal('named_joints', 'observation.state', dims)
                joints.append('named_joints')
                if 'action' in features and features['action'].get('names') == features['observation.state'].get('names'):
                    signal('named_actions', 'action', dims)
                    pairs.append(('named_joints', 'named_actions', None))
    if not joints:
        # Whole state motion suffices to trim static boundaries; per-arm semantics
        # are deliberately not asserted for unnamed mixed position/rotation vectors.
        state = next((k for k in ['observation.state', 'state', 'observation.hand_mano'] if k in features), None)
        if state:
            signal('recorded_state', state, range(int(np.prod(features[state]['shape']))))
            joints.append('recorded_state')
            notes.append({'reason': 'unnamed_state_layout', 'field': state, 'action': 'boundary motion only; per-arm loss and alignment require a field mapping'})
            if state == 'observation.hand_mano':
                # Flattened human MANO parameters are not robot joint angles.
                # Their change can detect static boundaries without interpreting
                # rotation blocks or assigning robot spike thresholds.
                if 'observation.object_pose' in features:
                    signal('recorded_object_pose', 'observation.object_pose', range(int(np.prod(features['observation.object_pose']['shape']))))
                    grippers.append('recorded_object_pose')
                if not any(field.startswith('action') for field in features):
                    notes.append({'reason': 'action_field_missing', 'field': state, 'action': 'observation-only human data; control alignment cannot be evaluated'})
    if info.get('action_definition') == 'action[t]=measured state[t+1]; terminal frame removed':
        # T-DEX declares future measured state, with separate named action
        # vectors. Read its documented layout rather than assume action==state.
        mappings = [('observation.kinova_joint_position', 'action_joint_joint', 0, 6, 22),
                    ('observation.allegro_joint_position', 'action_joint_joint', 6, 22, 22),
                    ('observation.kinova_eef_position', 'action_eef_joint', 0, 3, 23),
                    ('observation.kinova_eef_pose', 'action_eef_joint', 0, 3, 23)]
        for field, action_field, begin, end, size in mappings:
            state = next((name for name in joints if schema[name]['field'] == field), None)
            if state is None or action_field not in features or features[action_field]['shape'] != [size] or len(schema[state]['dims']) != end - begin:
                continue
            action = state + '_action'
            signal(action, action_field, range(begin, end))
            pairs.append((state, action, True))
    for name in joints:
        if name == 'recorded_state':
            # Mixed unnamed state may contain contact forces or rotation matrices;
            # numerical validity and boundary motion are supported without units.
            continue
        rule('zero_'+name, 'signal_health', {'signal': name, 'check': 'zero', 'min_zero_duration_s': .1}, 'drop_invalid_frames')
        rule('spike_'+name, 'spike', {'signal': name, 'residual_threshold': .3, 'second_threshold': .6, 'third_threshold': 1.0}, 'drop_invalid_frames')
    for state, action, absolute in pairs:
        if state not in joints:
            continue
        rule('frozen_'+state, 'signal_health', {'signal': state, 'check': 'flat_with_companion_motion', 'companion_signal': action, 'min_std': 1e-5, 'companion_min_std': .02})
        if absolute is True:
            rule('alignment_'+state, 'alignment', {'state_signal': state, 'action_signal': action, 'action_semantics': 'absolute', 'lag_search': [-12, 12], 'allowed_lag': [1, 12], 'min_da': .55, 'min_correlation': .6, 'min_samples': 40})
        else:
            notes.append({'reason': 'action_semantics_unconfirmed', 'state': state, 'action': action, 'absolute_in_metadata': absolute})
    action_fields = [field for field in features if field == 'action' or field.startswith(('action.', 'actions.', 'action_'))]
    paired_states = {state for state, _, _ in pairs}
    unpaired = [state for state in joints if state not in paired_states]
    if not action_fields and not any(note['reason'] == 'action_field_missing' for note in notes):
        notes.append({'reason': 'action_field_missing', 'action': 'observation-only data; control alignment cannot be evaluated'})
    elif action_fields and unpaired:
        notes.append({'reason': 'action_pairing_unresolved', 'states': unpaired, 'action_fields': action_fields,
                      'action': 'Explicit state/action correspondence and control semantics required for timing checks'})
    if joints:
        guard = list(dict.fromkeys(joints[1:] + grippers + [a for _, a, _ in pairs]))
        rule('trim_boundaries', 'boundary_static', {'signal': joints[0], 'max_abs_step': .0005, 'guard_signals': guard, 'guard_max_abs_step': .0005, 'min_duration_s': .5, 'keep_frames': 5}, 'drop_redundant_frames')
    if cameras:
        rule('camera_uniformity', 'camera_count', {'min_count': len(cameras), 'required': cameras})
    if not numeric_only:
        if cameras:
            rule('black_frames', 'black_frame', {'cameras': cameras, 'dark_pixel_threshold': 10, 'min_dark_fraction': .98}, 'drop_invalid_frames')
        if all_videos:
            rule('broken_video', 'decode_failure', {'cameras': all_videos}, 'drop_invalid_frames')
    required = list(dict.fromkeys(schema[name]['field'] for name in joints))
    if not required:
        raise ValueError(f'No motion signals resolved: {root}')
    config = {'version': 1, 'run': {'output_dir': str(output), 'workers': workers, 'max_in_flight': workers*2, 'temp_disk_budget_gb': 128, 'temp_dir': '/tmp/data_clean_campaign', 'dry_run': numeric_only},
              'datasets': [{'id': 'task', 'input': str(root), 'lerobot_version': 'v3', 'required_fields': required, 'schema': schema, 'rules': rules, 'transforms': [],
                            'output': {'video_mode': 'copy_shards', 'min_segment_frames': max(5, int(info['fps']*.25))}}]}
    if 'HRDexDB__HRDexDB' in root.parts:
        config['datasets'][0]['output']['min_segment_frames'] = 100
    if 'Dexora' in root.parts:
        config['datasets'][0]['output']['min_segment_frames'] = 20
    if 'GR00T-X-Embodiment-Sim' in root.parts:
        config['datasets'][0]['output']['min_segment_frames'] = 50
    if 'Feelsight' in root.parts and root.name == 'Feelsight_real_v1':
        config['datasets'][0]['synchronization'] = {'mode': 'feelsight_frame_index',
            'frame_id_field': 'frame_index', 'frame_id_base': 0}
        config['datasets'][0]['output']['video_mode'] = 'reencode'
    return load_config(config), [{'collection': collection, **note} for note in notes]
