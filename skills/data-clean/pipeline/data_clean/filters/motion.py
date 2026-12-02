import numpy as np
from ..types import contiguous_ranges
from .validity import outcome, unable


def trim_exposed_boundaries(context, rules, results, segments, minimum):
    """Recheck final segment edges after other rules expose new boundaries."""
    from dataclasses import replace
    from ..context import EpisodeContext
    from ..types import merge_results
    from ..hrdex import split_gaps
    selected = [r for r in rules if r['name'] == 'bounded_boundary_static' and
                r['on_hit'] == 'drop_redundant_frames']
    by_id = {r.rule_id:r for r in results}
    while selected and segments:
        changed = False
        for rule in selected:
            result = by_id[rule['id']]
            if result.redundant is None:
                result.redundant = np.zeros(context.length, dtype=bool)
            for a,b in segments:
                ref = replace(context.ref, length=b-a)
                part = EpisodeContext(ref, context.table.slice(a,b-a), context.dataset, context.info)
                extra = evaluate(part, rule)
                if extra.redundant is None or not extra.redundant.any():
                    continue
                result.redundant[a:b] |= extra.redundant
                result.status = 'hit'
                result.reason = 'Stationary boundary including boundaries exposed by other deletions'
                result.metrics.setdefault('exposed_segment_runs', []).extend(
                    {'start':a+r['start'],'stop':a+r['stop'],'duration_s':r['duration_s']}
                    for r in extra.metrics['runs'])
                changed = True
        if not changed:
            break
        segments, _ = merge_results(results, context.length, minimum)
        segments = split_gaps(context, segments,minimum)
    # Evaluate cumulative noise bounds once per final continuous segment. Repeated
    # greedy trimming would reset the span anchor and could eat slow drift.
    robust = [r for r in rules if r['name'] == 'robust_boundary_static' and
              r['on_hit'] == 'drop_redundant_frames']
    for rule in robust:
        result = by_id[rule['id']]
        if result.redundant is None:
            result.redundant = np.zeros(context.length, dtype=bool)
        for a, b in segments:
            part = EpisodeContext(replace(context.ref, length=b-a),
                                  context.table.slice(a, b-a), context.dataset, context.info)
            extra = evaluate(part, rule)
            if extra.redundant is not None:
                result.redundant[a:b] |= extra.redundant
            result.metrics.setdefault('runs', []).extend(
                {**run, 'start': a+run['start'], 'stop': a+run['stop']}
                for run in extra.metrics.get('runs', []))
        if result.redundant.any():
            result.status, result.reason = 'hit', 'Noise-bounded stationary edges of final continuous segments'
    if robust:
        segments, _ = merge_results(results, context.length, minimum)
        segments = split_gaps(context, segments, minimum)
    return segments


def redundant_static(context, p, mode="interior", initial=None):
    static = context.static_mask(p["signal"], p["max_abs_step"], p.get("guard_signals", []), p.get("guard_max_abs_step", 0))
    if initial is not None:
        static = static & initial
    mask = np.zeros(context.length, dtype=bool)
    for a, b in contiguous_ranges(static):
        is_boundary = a == 0 or b == context.length
        if (mode == "boundary") != is_boundary:
            continue
        if mode == 'boundary':
            selected = p.get('boundaries', 'both')
            if selected == 'end' and b != context.length:
                continue
            if selected == 'start' and a != 0:
                continue
        duration = context.timestamps[b - 1] - context.timestamps[a] + 1 / context.info["fps"]
        if not np.isfinite(duration) or duration < p["min_duration_s"]:
            continue
        keep = p.get("keep_frames", 1)
        if a == 0 and b == context.length:
            mask[a + keep:max(a + keep, b - keep)] = True
        elif a == 0:
            mask[a:max(a, b - keep)] = True
        elif b == context.length:
            mask[min(b, a + keep):b] = True
        else:
            mask[min(b, a + keep):max(min(b, a + keep), b - keep)] = True
    return mask


def evaluate(context, rule):
    name, p = rule["name"], rule["params"]
    if name == 'robust_boundary_static':
        return robust_boundaries(context, rule)
    if name in {'stationary_frames', 'bounded_boundary_static'}:
        # Transitions connect a run to its anchor row. Never cross a time gap.
        steps = context.steps(p['signal'])
        same = np.isfinite(steps).all(axis=1) & (steps <= np.asarray(p['max_abs_step'])).all(axis=1)
        for guard in p['guard_signals']:
            steps = context.steps(guard)
            same &= np.isfinite(steps).all(axis=1) & (steps <= np.asarray(p['guard_max_abs_step'])).all(axis=1)
        dt = np.diff(context.timestamps)
        same &= np.isfinite(dt) & (dt > 0) & (dt <= 1/context.info['fps'] + .001)
        mask = np.zeros(context.length, dtype=bool)
        runs = []
        for a, edge_stop in contiguous_ranges(same):
            b = edge_stop + 1
            if name == 'bounded_boundary_static':
                if a != 0 and b != context.length:
                    continue
                span = np.ptp(context.signal(p['signal'])[a:b], axis=0)
                if (span > np.asarray(p['max_span'])).any():
                    continue
                if any((np.ptp(context.signal(guard)[a:b], axis=0) > np.asarray(p['guard_max_span'])).any()
                       for guard in p['guard_signals']):
                    continue
            duration = context.timestamps[b-1] - context.timestamps[a] + 1/context.info['fps']
            if duration < p['min_duration_s']:
                continue
            keep = max(1, p['keep_frames'])
            if name == 'bounded_boundary_static' and a == 0 and b != context.length:
                mask[a:max(a,b-keep)] = True
            else:
                mask[min(b, a+keep):b] = True
            runs.append({'start': a, 'stop': b, 'duration_s': float(duration)})
        return outcome(rule, mask, 'Stationary state and action interval', {'runs': runs})
    if name == 'zero_episode_signal':
        data = context.signal(p['signal'])
        if not context.length or not np.isfinite(data).all():
            return unable(rule, 'Whole-episode zero check requires finite samples throughout')
        peak = float(np.max(np.abs(data)))
        return outcome(rule, hit=peak <= p['zero_tolerance'],
                       reason='Signal is zero throughout the source episode',
                       metrics={'max_abs_signal': peak, 'samples': context.length})
    if name == 'constant_nonzero_signal':
        data, companion = context.signal(p['signal']), context.signal(p['companion_signal'])
        if context.length < 2:
            return unable(rule, 'Insufficient samples for constant signal check')
        dt = np.diff(context.timestamps)
        if not np.isfinite(context.timestamps).all() or (dt <= 0).any():
            return unable(rule, 'Constant signal check requires increasing finite timestamps')
        valid = np.isfinite(data).all(axis=1) & np.isfinite(companion).all(axis=1)
        nonzero = valid & (np.abs(data) > p['zero_tolerance']).any(axis=1)
        # Time gaps and invalid rows split plateaus; never join across them.
        same = (np.abs(np.diff(data, axis=0)) <= p['max_abs_step']).all(axis=1)
        same &= nonzero[1:] & nonzero[:-1] & (dt <= 1/context.info['fps'] + 1e-3)
        edges = np.r_[0, np.flatnonzero(~same)+1, context.length]
        mask = np.zeros(context.length, dtype=bool)
        runs = []
        for a,b in zip(edges[:-1], edges[1:]):
            if not nonzero[a] or b-a < 2:
                continue
            duration = context.timestamps[b-1] - context.timestamps[a] + 1/context.info['fps']
            span = float(np.max(np.ptp(companion[a:b], axis=0)))
            if duration >= p['min_duration_s'] and span >= p['min_companion_range']:
                mask[a:b] = True
                runs.append({'start': int(a), 'stop': int(b), 'duration_s': float(duration),
                             'companion_range': span, 'signal_value': data[a].tolist()})
        return outcome(rule, mask, 'Long constant nonzero signal while companion varies; review candidate',
                       {'runs': runs, 'candidate_frames': int(mask.sum()), 'finite_samples': int(valid.sum())})
    if name == "signal_health":
        data = context.signal(p['signal'])
        valid = np.isfinite(data).all(axis=1)
        if valid.sum() < 2:
            return unable(rule, 'Insufficient finite signal samples')
        zero = valid & (np.abs(data) <= p['zero_tolerance']).all(axis=1)
        mask = np.zeros(context.length, dtype=bool)
        for a, b in contiguous_ranges(zero):
            if (b-a) / context.info['fps'] >= p['min_zero_duration_s']:
                mask[a:b] = True
        std = data[valid].std(axis=0)
        flat = bool((std < p['min_std']).all())
        companion_moving = True
        if p['companion_signal']:
            companion = context.signal(p['companion_signal'])
            paired = valid & np.isfinite(companion).all(axis=1)
            companion_moving = bool(paired.sum() >= 2 and (companion[paired].std(axis=0) >= p['companion_min_std']).any())
        if p['check'] == 'zero':
            hit = bool(mask.any())
        elif p['check'] == 'flat_with_companion_motion':
            hit = flat and companion_moving
        else:
            hit = bool(mask.any()) or flat
        if flat and hit:
            mask[:] = True
        return outcome(rule, mask, 'Zero or frozen robot signal', {'std': std.tolist(), 'zero_frames': int(zero.sum()), 'zero_run_frames': int(mask.sum()), 'flat': flat, 'companion_moving': companion_moving}, hit)
    if name == "gripper_transition":
        events = np.flatnonzero((context.steps(p["signal"]) >= p["abs_step_threshold"]).any(axis=1)) + 1
        mask = np.zeros(context.length, dtype=bool)
        for i in events:
            mask[max(0, i - p["before_frames"]):min(context.length, i + p["after_frames"] + 1)] = True
        return outcome(rule, mask, "Protected gripper transition", {"events": len(events)})
    if name in {"boundary_static", "interior_static"}:
        mask = redundant_static(context, p, "boundary" if name == "boundary_static" else "interior")
        return outcome(rule, mask, "Redundant stationary interval")
    if name == "static_episode":
        if context.length < 2:
            return unable(rule, "Insufficient samples for motion")
        data = context.steps(p["signal"])
        valid = np.isfinite(data).all(axis=1)
        if not valid.any():
            return unable(rule, "No finite motion samples")
        moving_fraction = float((data[valid] > np.asarray(p["max_abs_step"])).any(axis=1).mean())
        return outcome(rule, hit=moving_fraction < p["min_moving_fraction"], reason="Episode lacks expected motion", metrics={"moving_fraction": moving_fraction})
    if name == "low_variance":
        data = context.signal(p["signal"])
        data = data[np.isfinite(data).all(axis=1)]
        if len(data) < 2:
            return unable(rule, "Insufficient finite samples for variance")
        std = data.std(axis=0)
        low = std < np.asarray(p["min_std"])
        hit = low.any() if p["aggregation"] == "any" else low.all()
        return outcome(rule, hit=hit, reason="Low variance in expected moving dimensions", metrics={"std": std.tolist(), "low_dims": np.flatnonzero(low).tolist()})
    if name == "eef_joint_consistency":
        eef, joint = context.signal(p["eef_signal"]), context.signal(p["joint_signal"])
        valid = np.isfinite(eef).all(axis=1) & np.isfinite(joint).all(axis=1)
        if valid.sum() < 2:
            return unable(rule, "Insufficient finite paired samples")
        eef_std, joint_std = eef[valid].std(axis=0), joint[valid].std(axis=0)
        if p["check"] == "eef_static_joints_moving":
            hit = (eef_std <= p["max_eef_std"]).all() and (joint_std >= p["min_joint_std"]).any()
        else:
            hit = (np.abs(joint[valid]) <= p["zero_tolerance"]).all() and (eef_std > p["max_eef_std"]).any()
        return outcome(rule, hit=hit, reason="Suspicious EEF/joint combination", metrics={"eef_std": eef_std.tolist(), "joint_std": joint_std.tolist()})
    raise ValueError(f"Unknown motion rule: {name}")


def robust_boundaries(context, rule):
    """Bound filtered span and raw noise on each boundary, without editing values.

    Every selected state/action signal must satisfy its own unit-specific limits.
    Cumulative span prevents small-step drift from becoming an arbitrarily long
    stationary run. Invalid samples and time gaps stop boundary extension.
    """
    from scipy.ndimage import median_filter
    p = rule['params']
    mask = np.zeros(context.length, dtype=bool)
    runs = []
    if context.length < 2:
        return outcome(rule, mask, 'No stationary boundary', {'runs': runs})
    data = {}
    for name in p['signals']:
        raw = context.signal(name)
        smooth = context.shared(('boundary_median', name, p['median_window']),
            lambda raw=raw: median_filter(raw, size=(p['median_window'], 1), mode='nearest'))
        data[name] = (raw, smooth)
    for side in ['start', 'end']:
        if p['boundaries'] not in {'both', side}:
            continue
        valid = np.ones(context.length, dtype=bool)
        details = {}
        for name, (raw, smooth) in data.items():
            if side == 'end':
                raw, smooth = raw[::-1], smooth[::-1]
            limits = p['signals'][name]
            span = np.maximum.accumulate(smooth, axis=0) - np.minimum.accumulate(smooth, axis=0)
            noise = np.max(np.abs(raw - smooth), axis=1)
            valid &= np.isfinite(raw).all(axis=1) & np.isfinite(smooth).all(axis=1)
            valid &= (span <= limits['max_span'] + 1e-12).all(axis=1)
            valid &= noise <= limits['max_noise'] + 1e-12
            details[name] = (span, noise)
        times = context.timestamps if side == 'start' else -context.timestamps[::-1]
        dt = np.diff(times)
        valid[1:] &= np.isfinite(dt) & (dt > 0) & (dt <= 1/context.info['fps'] + .001)
        invalid = np.flatnonzero(~valid)
        n = int(invalid[0]) if len(invalid) else context.length
        if n < 2 or times[n-1] - times[0] + 1/context.info['fps'] < p['min_duration_s']:
            continue
        a, b = (0, n) if side == 'start' else (context.length-n, context.length)
        if side == 'start':
            mask[a:max(a, b-p['keep_frames'])] = True
        else:
            mask[min(b, a+p['keep_frames']):b] = True
        runs.append({'start': a, 'stop': b, 'side': side,
            'duration_s': float(times[n-1]-times[0]+1/context.info['fps']),
            'signals': {name: {'filtered_span': float(np.max(span[n-1])),
                              'max_raw_noise': float(np.max(noise[:n]))}
                        for name, (span, noise) in details.items()}})
    return outcome(rule, mask, 'Stationary boundary within filtered span and raw noise limits', {'runs': runs})
