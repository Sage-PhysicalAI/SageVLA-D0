"""Generate concrete YAML configurations and resume a large cleaning campaign."""
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import time

import yaml

from .config import load_config
from .io import json_write


def write_config(path, config):
    """Planning may add tasks while a campaign runs, but never change its inputs."""
    path = Path(path)
    if path.exists():
        if load_config(path) != load_config(config):
            raise ValueError(f'Existing configuration differs; use a new configs directory: {path}')
        return
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))


def dataset_config(audit, output, workers=4, numeric_only=False):
    root = Path(audit['root'])
    info = json.loads((root / 'meta/info.json').read_text())
    features = info['features']
    if 'observation.states.arm_left_position' not in features:
        from .profiles import generic_config
        return generic_config(audit, output, workers, numeric_only)
    schema = {'images': {'color_space': 'RGB', 'pixel_range': [0, 255]}}
    rules, drop, transforms, notes = [], [], [], []
    def signal(name, field, dims):
        schema[name] = {'field': field, 'dims': list(range(dims)), 'representation': 'linear'}
    def rule(rid, name, params, action='drop_episode'):
        rules.append({'id': rid, 'name': name, 'params': params, 'on_hit': action})
    robot = root.parts[-2]
    joint_fields = []
    for side in ['left', 'right']:
        joint = f'observation.states.arm_{side}_position'
        action = f'actions.arm_{side}_position'
        dims = 7 if features[joint]['shape'] == [8] else features[joint]['shape'][0]
        signal('joint_' + side, joint, dims)
        signal('action_' + side, action, dims)
        joint_fields.append(joint)
        rule('joint_zero_' + side, 'signal_health', {'signal': 'joint_' + side, 'check': 'zero', 'min_zero_duration_s': .1}, 'drop_invalid_frames')
        rule('action_zero_' + side, 'signal_health', {'signal': 'action_' + side, 'check': 'zero', 'min_zero_duration_s': .1}, 'drop_invalid_frames')
        rule('joint_flat_' + side, 'signal_health', {'signal': 'joint_' + side, 'check': 'flat_with_companion_motion', 'companion_signal': 'action_' + side, 'min_std': 1e-5, 'companion_min_std': .02})
        rule('spike_' + side, 'spike', {'signal': 'joint_' + side, 'residual_threshold': .3, 'second_threshold': .6, 'third_threshold': 1.0}, 'drop_invalid_frames')
        rule('action_spike_' + side, 'spike', {'signal': 'action_' + side, 'residual_threshold': .3, 'second_threshold': .6, 'third_threshold': 1.0}, 'drop_invalid_frames')
        rule('alignment_' + side, 'alignment', {'state_signal': 'joint_' + side, 'action_signal': 'action_' + side, 'action_semantics': 'absolute', 'lag_search': [-12, 12], 'allowed_lag': [1, 12], 'min_da': .55, 'min_correlation': .6, 'min_samples': 40})
        for kind in ['state', 'action']:
            prefix = 'observation.states.' if kind == 'state' else 'actions.'
            field = prefix + f'end_effector_{side}_pose'
            stats = audit['fields'][field]
            name = f'eef_{kind}_{side}'
            if stats['all_zero'] == stats['episodes']:
                drop.append(field)
                notes.append({'field': field, 'reason': 'translational signal absent in every episode; uniformly exclude field', 'episodes': stats['episodes']})
                continue
            signal(name, field, 3)
            rule('eef_zero_' + kind + '_' + side, 'signal_health', {'signal': name, 'check': 'zero', 'min_zero_duration_s': .1}, 'drop_invalid_frames')
            rule('eef_frozen_' + kind + '_' + side, 'signal_health', {'signal': name, 'check': 'flat_with_companion_motion', 'companion_signal': ('joint_' if kind == 'state' else 'action_') + side, 'min_std': 1e-5, 'companion_min_std': .02})
        for prefix in ['observation.states.', 'actions.']:
            field = prefix + 'end_effector_' + side + '_position'
            name = ('gripper_' if prefix.startswith('observation') else 'gripper_action_') + side
            signal(name, field, 1)
            if prefix.startswith('observation'):
                rule('gripper_events_' + side, 'gripper_transition', {'signal': name, 'abs_step_threshold': .005, 'before_frames': 5, 'after_frames': 5}, 'protect_redundancy')
    # One compound signal means an idle arm never causes a moving episode to trim.
    transforms.append({'name': 'derive', 'params': {'function': 'concat', 'inputs': joint_fields, 'output': 'clean.joints', 'shape': [sum(features[f]['shape'][0] for f in joint_fields)], 'dtype': 'float32', 'stage': 'check'}})
    schema['joints'] = {'field': 'clean.joints', 'dims': [d for d in range(sum(features[f]['shape'][0] for f in joint_fields)) if robot != 'franka' or d not in [7, 15]], 'representation': 'linear'}
    drop.append('clean.joints')
    guards = ['action_left', 'action_right', 'gripper_left', 'gripper_right', 'gripper_action_left', 'gripper_action_right']
    for field in features:
        if 'chassis_' not in field:
            continue
        stats = audit['fields'][field]
        if robot != 'agilex_mobile' and (stats['all_zero'] == stats['episodes'] or stats['flat'] == stats['episodes']):
            drop.append(field)
            notes.append({'field': field, 'reason': 'chassis signal never varies; uniformly exclude absent channel', 'episodes': stats['episodes']})
        else:
            name = field.replace('.', '_')
            signal(name, field, 3 if field.endswith('_pose') else features[field]['shape'][0])
            guards.append(name)
            rule('base_review_' + name, 'signal_health', {'signal': name, 'check': 'zero'}, 'report')
            if robot == 'agilex_mobile' and (stats['all_zero'] == stats['episodes'] or stats['flat'] == stats['episodes']):
                notes.append({'field': field, 'reason': 'constant chassis field retained for review; stationarity does not prove a missing channel', 'episodes': stats['episodes']})
    if robot == 'agilex_mobile':
        # The user-approved RoboMIND2 policy applies to newly generated plans.
        # Other collections retain the conservative report-only policy.
        latest_mobile = 'RoboMIND2' in root.parts
        for prefix in ['actions', 'observation.states']:
            twist_name = (prefix + '.chassis_twist').replace('.', '_')
            pose_name = (prefix + '.chassis_pose').replace('.', '_')
            if twist_name in schema and pose_name in schema:
                rule('base_constant_' + twist_name, 'constant_nonzero_signal',
                     {'signal': twist_name, 'companion_signal': pose_name},
                     'drop_episode' if latest_mobile else 'report')
                if latest_mobile:
                    full_pose = prefix.replace('.', '_') + '_full_chassis_pose'
                    signal(full_pose, prefix + '.chassis_pose', features[prefix + '.chassis_pose']['shape'][0])
                    rule('base_zero_full_pose_' + prefix.replace('.', '_'), 'signal_health',
                         {'signal': full_pose, 'check': 'zero', 'min_zero_duration_s': .1})
            if latest_mobile and twist_name in schema:
                rule('base_no_action_' + prefix.replace('.', '_'), 'zero_episode_signal',
                     {'signal': twist_name, 'zero_tolerance': 1e-6})
    rule('trim_boundaries', 'boundary_static', {'signal': 'joints', 'max_abs_step': .0005, 'guard_signals': guards, 'guard_max_abs_step': .0005, 'min_duration_s': .5, 'keep_frames': 5}, 'drop_redundant_frames')
    rule('all_joints_flat', 'low_variance', {'signal': 'joints', 'min_std': 1e-5, 'aggregation': 'all'})
    cameras = audit['cameras']
    required_cameras = ['observation.images.camera_' + c for c in ['front', 'left', 'right']] if robot in ['agilex', 'agilex_mobile'] else cameras
    rule('camera_uniformity', 'camera_count', {'min_count': len(required_cameras), 'required': required_cameras})
    if not numeric_only:
        rule('black_frames', 'black_frame', {'cameras': 'all', 'dark_pixel_threshold': 10, 'min_dark_fraction': .98}, 'drop_invalid_frames')
        rule('broken_video', 'decode_failure', {'cameras': 'all'}, 'drop_invalid_frames')
    config = {'version': 1, 'run': {'output_dir': str(output), 'workers': workers, 'max_in_flight': workers*2, 'temp_disk_budget_gb': 256, 'temp_dir': '/tmp/data_clean_campaign', 'dry_run': numeric_only, 'diagnostics': 'full' if numeric_only else 'fast'},
              'datasets': [{'id': 'task', 'input': str(root), 'lerobot_version': 'v3', 'required_fields': joint_fields + ['actions.arm_left_position', 'actions.arm_right_position'], 'schema': schema, 'rules': rules,
                            'transforms': transforms, 'output': {'drop_fields': drop, 'min_segment_frames': max(10, int(info['fps']*.5)), 'video_mode': 'copy_shards'}}]}
    if 'RoboMIND2' in root.parts:
        config['datasets'][0]['output'].update(min_segment_frames=50 if robot in {'franka','ur'} else 200 if robot == 'agilex_mobile' else 100,
            timebase_fps=15 if robot in {'franka','ur'} else None)
        if robot == 'ur':
            from .boundary_policy import boundary_rule
            config['datasets'][0]['rules'].append(boundary_rule(config['datasets'][0], 'ur'))
    return load_config(config), notes


def execute(path):
    # Direct campaigns and watchers may be launched independently. Reserve
    # each task before touching its log or staging output.
    import fcntl
    path = Path(path)
    with path.with_suffix('.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Cleaning task is already running: {path}') from exc
        return _execute_locked(path)


def _execute_locked(path):
    from .engine import run
    config = load_config(path)
    output = Path(config['run']['output_dir'])
    if (output / 'summary.json').exists():
        summary = json.loads((output / 'summary.json').read_text())
        if summary['status'] == 'success':
            previous = load_config(output / 'resolved_config.yaml')
            if previous != config:
                raise RuntimeError(f'Completed output uses a different configuration; choose a new output directory: {output}')
            return {'config': str(path), 'status': 'already_done', 'summary': summary}
        raise RuntimeError(f'Previous run requires investigation: {output}')
    log = path.with_suffix('.progress.jsonl')
    with log.open('w') as handle:
        def progress(event):
            handle.write(json.dumps({**event, 'time': time.time()}) + '\n')
            handle.flush()
        summary = run(config, progress)
    return {'config': str(path), 'status': summary['status'], 'summary': summary}


def campaign_status(configs, output=None):
    configs = Path(configs)
    paths = list(configs.glob('*.yaml'))
    results = [json.loads(p.read_text()) for p in configs.glob('*.result.json')]
    done_names = {Path(r['config']).stem for r in results}
    active, completed_episodes = [], 0
    for path in configs.glob('*.progress.jsonl'):
        if path.name.removesuffix('.progress.jsonl') in done_names:
            continue
        # Progress files grow with every episode. Read only the tail, including
        # the preceding complete record if a writer is mid-line.
        with path.open('rb') as handle:
            handle.seek(0, 2)
            end = handle.tell()
            handle.seek(max(0, end - 65536))
            lines = handle.read().splitlines()
        if not lines:
            continue
        last = None
        for line in reversed(lines):
            try:
                last = json.loads(line)
                break
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
        if last is None:
            continue
        completed_episodes += last.get('completed', 0)
        active.append({'config': path.name.removesuffix('.progress.jsonl')+'.yaml', **last})
    totals = {key: sum(r['summary']['datasets']['task'][key] for r in results) for key in ['input_episodes', 'kept_episodes', 'dropped_episodes', 'failed_episodes', 'input_frames', 'retained_frames']}
    succeeded = {Path(r['config']).stem for r in results if r['summary']['status'] == 'success'}
    errors = {}
    planned = {path.stem for path in paths}
    for filename in ['campaign_errors.json', 'watch_errors.json']:
        error_path = configs / filename
        if error_path.exists():
            for error in json.loads(error_path.read_text()):
                name = Path(error['config']).stem
                if name in planned and name not in succeeded:
                    errors[name] = error
    failed = {Path(r['config']).stem for r in results if r['summary']['status'] != 'success'} | set(errors)
    pending_names = planned - done_names - set(errors)
    summary = {'generated_at': time.time(), 'configs': str(configs.resolve()), 'planned_datasets': len(paths), 'completed_datasets': len(results),
               'pending_datasets': len(pending_names), 'failed_datasets': len(failed), 'execution_errors': list(errors.values()),
               'unfinished_datasets': len(paths)-len(results), 'processed_episodes_in_running_tasks': completed_episodes, 'active_task_logs': active, 'totals_of_published_tasks': totals}
    if output:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        json_write(output / 'campaign_status.json', summary)
        dataset_roots = [str(Path(r['summary']['output_dir'])/'task/dataset') for r in results if not r['summary']['dry_run'] and r['summary']['status']=='success' and r['summary']['datasets']['task']['retained_frames'] > 0]
        (output/'completed_dataset_roots.txt').write_text('\n'.join(dataset_roots) + ('\n' if dataset_roots else ''))
        problems = []
        for r in results:
            path = Path(r['summary']['output_dir'])/'task/problem_episodes.jsonl'
            if path.exists():
                problems.append(str(path))
        (output/'problem_episode_lists.txt').write_text('\n'.join(problems) + ('\n' if problems else ''))
        empty = [str(Path(r['summary']['output_dir'])) for r in results if r['summary']['datasets']['task']['retained_frames'] == 0]
        (output/'empty_output_reports.txt').write_text('\n'.join(empty) + ('\n' if empty else ''))
    return summary


def plan_configs(audit_dir, output, configs, workers=4, numeric_only=False, color_policy_path=None, camera_policy_path=None):
    audit_dir, output, configs = map(Path, (audit_dir, output, configs))
    color_policy_path = Path(color_policy_path) if color_policy_path else None
    camera_policy_path = Path(camera_policy_path) if camera_policy_path else None
    configs.mkdir(parents=True, exist_ok=True)
    audit_config_path = audit_dir / 'audit_config.json'
    source_root = None
    notes = []
    exclusion_path = output / '_reports/source_exclusions.jsonl'
    excluded_sources = {json.loads(line)['source_root'] for line in exclusion_path.read_text().splitlines()
                        if line.strip()} if exclusion_path.exists() else set()
    color_policy = json.loads(color_policy_path.read_text()) if color_policy_path else {}
    camera_policy = json.loads(camera_policy_path.read_text()) if camera_policy_path else {}
    for path in sorted(audit_dir.glob('*/summary.json')):
        audit = json.loads(path.read_text())
        root = Path(audit['root'])
        if str(root) in excluded_sources:
            continue
        if source_root is None:
            source_root = Path(json.loads(audit_config_path.read_text())['root'])
        relative = root.relative_to(source_root)
        key = root.name + '-' + hashlib.sha256(str(root).encode()).hexdigest()[:10]
        config, changes = dataset_config(audit, output / relative, workers, numeric_only)
        policy = color_policy.get(str(root))
        if policy and policy['decision'] == 'swap_red_blue' and not numeric_only:
            config['datasets'][0]['output']['video_mode'] = 'reencode'
            config['datasets'][0]['transforms'].append({'name': 'swap_red_blue', 'params': {'cameras': policy['cameras']}})
        groups = camera_policy.get(str(root), {}).get('groups')
        if groups:
            from copy import deepcopy
            for group in groups:
                grouped = deepcopy(config)
                grouped['run']['output_dir'] = str(Path(config['run']['output_dir']) / group['name'])
                ds = grouped['datasets'][0]
                ds['episodes'] = group['episodes']
                ds['output']['drop_fields'].extend(camera for camera in audit['cameras'] if camera not in group['cameras'])
                for rule in ds['rules']:
                    if rule['name'] == 'camera_count':
                        rule['params'].update(min_count=len(group['cameras']), required=group['cameras'])
                    if rule['name'] in {'black_frame', 'decode_failure'}:
                        rule['params']['cameras'] = group['cameras']
                grouped = load_config(grouped)
                write_config(configs / (key + '-' + group['name'] + '.yaml'), grouped)
            notes.append({'root': str(root), 'reason': camera_policy[str(root)]['reason'], 'camera_groups': [{k:v for k,v in group.items() if k != 'episodes'} for group in groups]})
        else:
            write_config(configs / (key + '.yaml'), config)
        notes.extend({'root': str(root), **note} for note in changes)
    json_write(configs / 'field_policy.json', notes)
    return len(list(configs.glob("*.yaml")))


def process_live(pid):
    """Zombie processes have completed even while their parent still owns the PID."""
    try:
        stat = Path(f'/proc/{pid}/stat').read_text()
        return stat[stat.rfind(')') + 2:].split()[0] not in {'Z', 'X'}
    except FileNotFoundError:
        return False


def watch_campaign(args):
    """Discover completed audits continuously and process a bounded dataset queue."""
    import fcntl
    args.configs.mkdir(parents=True, exist_ok=True)
    with (args.configs / '.campaign.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another watcher owns {args.configs}') from exc
        errors, attempted, pending = [], set(), {}
        last_refresh, terminal_planned = 0, False
        with ProcessPoolExecutor(args.concurrent_datasets, mp_context=multiprocessing.get_context('spawn')) as pool:
            while True:
                audit_finished = (args.audit / 'summary.json').exists()
                if time.monotonic() - last_refresh >= args.poll_seconds or (audit_finished and not terminal_planned):
                    plan_configs(args.audit, args.output, args.configs, args.workers,
                                 color_policy_path=args.color_policy, camera_policy_path=args.camera_policy)
                    last_refresh = time.monotonic()
                    terminal_planned = audit_finished
                    campaign_status(args.configs, args.configs)
                predecessor_live = args.wait_for_pid is not None and process_live(args.wait_for_pid)
                paths = sorted(args.configs.glob('*.yaml'))
                if not predecessor_live:
                    candidates = [path for path in paths if path not in attempted and not path.with_suffix('.result.json').exists()]
                    for path in candidates[:max(0, args.concurrent_datasets - len(pending))]:
                        pending[pool.submit(execute, path)] = path
                        attempted.add(path)
                if pending:
                    done, _ = wait(pending, timeout=min(args.poll_seconds, 30), return_when=FIRST_COMPLETED)
                    for future in done:
                        path = pending.pop(future)
                        try:
                            result = future.result()
                            json_write(path.with_suffix('.result.json'), result)
                            if result['summary']['status'] != 'success':
                                raise RuntimeError(f"Cleaning returned {result['summary']['status']}: {result['summary']['output_dir']}")
                            counts = result['summary']['datasets']['task']
                            print(json.dumps({'config': str(path), 'status': result['status'], 'kept': counts['kept_episodes'], 'dropped': counts['dropped_episodes'], 'failed': counts['failed_episodes']}), flush=True)
                        except Exception as exc:
                            errors.append({'config': str(path), 'error': str(exc)})
                            print(json.dumps(errors[-1]), flush=True)
                        json_write(args.configs / 'watch_errors.json', errors)
                        campaign_status(args.configs, args.configs)
                elif not predecessor_live and (args.audit / 'summary.json').exists() and all(path in attempted or path.with_suffix('.result.json').exists() for path in paths):
                    # Read the audit's terminal summary: malformed source datasets
                    # must remain explicit exclusions rather than vanish from scope.
                    audit = json.loads((args.audit / 'summary.json').read_text())
                    status = campaign_status(args.configs, args.configs)
                    failed = bool(errors or audit['errors'] or status['failed_datasets'])
                    json_write(args.configs / 'watch_summary.json', {'status': 'partial_failure' if failed else 'success', 'campaign_errors': errors, 'audit_errors': audit['errors'], 'failed_tasks': status['failed_datasets'], 'planned_tasks': len(paths)})
                    return failed
                else:
                    time.sleep(min(args.poll_seconds, 30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan')
    plan.add_argument('--audit', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    plan.add_argument('--configs', type=Path, required=True)
    plan.add_argument('--numeric-only', action='store_true')
    plan.add_argument('--workers', type=int, default=4)
    plan.add_argument('--color-policy', type=Path)
    plan.add_argument('--camera-policy', type=Path)
    start = sub.add_parser('run')
    start.add_argument('configs', type=Path)
    start.add_argument('--concurrent-datasets', type=int, default=8)
    watch_parser = sub.add_parser('watch', help='自动接续预审计产生的新任务，队列并发有上限')
    watch_parser.add_argument('configs', type=Path)
    watch_parser.add_argument('--audit', type=Path, required=True)
    watch_parser.add_argument('--output', type=Path, required=True)
    watch_parser.add_argument('--workers', type=int, default=1)
    watch_parser.add_argument('--concurrent-datasets', type=int, default=4)
    watch_parser.add_argument('--color-policy', type=Path)
    watch_parser.add_argument('--camera-policy', type=Path)
    watch_parser.add_argument('--wait-for-pid', type=int, help='接续当前仍在运行的旧批次，等该进程实际结束后开始提交')
    watch_parser.add_argument('--poll-seconds', type=float, default=20)
    status = sub.add_parser('status')
    status.add_argument('configs', type=Path)
    status.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.command == 'watch':
        if args.poll_seconds <= 0 or args.workers < 1 or args.concurrent_datasets < 1:
            parser.error('workers, concurrent-datasets and poll-seconds must be positive')
        return watch_campaign(args)
    if args.command == 'plan':
        count = plan_configs(args.audit, args.output, args.configs, args.workers, args.numeric_only, args.color_policy, args.camera_policy)
        print(f'Generated {count} YAML configurations')
    elif args.command == 'status':
        print(json.dumps(campaign_status(args.configs, args.output), ensure_ascii=False, indent=2))
    else:
        configs = sorted(args.configs.glob('*.yaml'))
        with ProcessPoolExecutor(args.concurrent_datasets, mp_context=multiprocessing.get_context('spawn')) as pool:
            futures = {pool.submit(execute, path): path for path in configs}
            errors = []
            for future in as_completed(futures):
                path = futures[future]
                try:
                    result = future.result()
                    json_write(path.with_suffix('.result.json'), result)
                    if result['summary']['status'] != 'success':
                        errors.append({'config': str(path), 'error': f"Cleaning returned {result['summary']['status']}; inspect {result['summary']['output_dir']}/summary.json"})
                        json_write(args.configs / 'campaign_errors.json', errors)
                    campaign_status(args.configs, args.configs)
                    counts = result['summary']['datasets']['task']
                    print(json.dumps({'config': str(path), 'status': result['status'], 'kept': counts['kept_episodes'], 'dropped': counts['dropped_episodes'], 'failed': counts['failed_episodes'], 'elapsed_s': result['summary']['elapsed_s']}), flush=True)
                except Exception as exc:
                    errors.append({'config': str(path), 'error': str(exc)})
                    json_write(args.configs / 'campaign_errors.json', errors)
                    print(json.dumps(errors[-1]), flush=True)
        json_write(args.configs / 'campaign_errors.json', errors)
        return bool(errors)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
