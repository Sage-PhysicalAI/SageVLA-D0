"""Explicit HRDex conversion mapping, isolated from the shared cleaning code."""
import numpy as np

from .types import RuleResult


def video_timestamps(context):
    policy = context.dataset.get('synchronization')
    if not policy:
        return context.array('timestamp').reshape(-1)
    ids = context.array(policy['frame_id_field']).reshape(-1)
    if ids.dtype.kind not in 'iu':
        raise ValueError('HRDex source_frame_id must contain integer video frame identifiers')
    return (ids - policy['frame_id_base']) / context.info['fps']


def check_time(context):
    recorded = context.array('timestamp').reshape(-1)
    invalid = ~np.isfinite(recorded) | (recorded < 0)
    invalid[1:] |= ~np.isfinite(np.diff(recorded)) | (np.diff(recorded) <= 0)
    return RuleResult('__time', 'hit' if invalid.any() else 'passed',
                      'Invalid recorded timestamps' if invalid.any() else None,
                      invalid=invalid,
                      metrics={'mapping': context.dataset['synchronization'],
                               'recorded_median_dt_s': float(np.median(np.diff(recorded))) if len(recorded) > 1 else 0,
                               'video_timestamp_tolerance_s': 0.001})


def split_gaps(context, segments, minimum=None):
    if not context.dataset.get('synchronization'):
        return segments
    policy = context.dataset['synchronization']
    ids = context.array(policy['frame_id_field']).reshape(-1)
    cuts = np.flatnonzero(np.diff(ids) != 1) + 1
    if minimum is None:
        from .timing import minimum_segment_frames
        minimum = minimum_segment_frames(context.dataset,context.info['fps'])
    output = []
    for start, stop in segments:
        boundaries = [start, *cuts[(cuts > start) & (cuts < stop)].tolist(), stop]
        output.extend((a, b) for a, b in zip(boundaries, boundaries[1:]) if b - a >= minimum)
    return output


def all_zero_arm(context):
    field = 'observation.arm_joint_state'
    if not context.dataset.get('synchronization') or field not in context.table.column_names:
        return None
    values = context.array(field)
    hit = bool(np.isfinite(values).all() and (values == 0).all())
    return RuleResult('__all_zero_arm', 'hit' if hit else 'passed',
                      'Entire recorded arm stream is zero' if hit else None, drop_episode=hit)


def mapping_integrity(context):
    policy = context.dataset.get('synchronization')
    if not policy:
        return None
    from pathlib import Path
    import av
    ids = context.array(policy['frame_id_field']).reshape(-1)
    issues = []
    invalid = np.zeros(context.length, dtype=bool)
    bad_order = ids < policy['frame_id_base']
    bad_order[1:] |= ids[1:] <= np.maximum.accumulate(ids)[:-1]
    if bad_order.any() and policy.get('nonmonotonic_policy', 'reject') == 'reject':
        issues.append('source_frame_id contains negative/zero-invalid, repeated or backward identifiers')
    elif bad_order.any():
        invalid |= bad_order
    expected = int(ids.max()) - policy['frame_id_base'] + 1
    lengths = {}
    for camera, location in context.ref.videos.items():
        try:
            with av.open(location['path']) as container:
                stream = container.streams.video[0]
                lengths[camera] = stream.frames
                if not stream.frames or abs(float(stream.average_rate)-context.info['fps']) > 0.0001:
                    issues.append(camera + ': unknown length or incompatible FPS')
                difference = stream.frames-expected
                permitted_tail = (Path(context.dataset['input']).name == 'allegro_v5' and difference == -1 and np.all(np.diff(ids) == 1))
                if difference < 0 and policy.get('missing_tail_policy', 'reject') == 'drop_frames':
                    invalid |= ids - policy['frame_id_base'] >= stream.frames
                elif difference < 0 and not permitted_tail:
                    issues.append(camera + ': video frame count differs from source frame IDs; missing-frame positions unknown')
        except (OSError, ValueError, av.error.FFmpegError) as exc:
            issues.append(camera + ': ' + str(exc))
    if not context.ref.videos:
        issues.append('No video locations')
    # A tail-only exception cannot explain invalid IDs followed by valid rows.
    outside = np.zeros(context.length, dtype=bool)
    if lengths and policy.get('missing_tail_policy', 'reject') == 'drop_frames':
        outside = ids - policy['frame_id_base'] >= min(lengths.values())
        usable = np.flatnonzero(~outside & ~bad_order)
        if len(usable) and outside[:usable[-1] + 1].any():
            issues.append('Out-of-range video identifiers inside the recorded sequence; tail-only explanation insufficient')
    hit = bool(issues) or bool(invalid.any())
    return RuleResult('__source_mapping', 'hit' if hit else 'passed',
                      '; '.join(issues) if issues else 'Exclude unmatched tail and nonmonotonic source rows' if hit else None,
                      drop_episode=bool(issues), invalid=invalid,
                      metrics={'expected_video_frames': expected, 'actual_video_frames': lengths, 'issues': issues,
                               'out_of_video_rows': int(outside.sum()), 'nonmonotonic_rows': int(bad_order.sum()),
                               'excluded_mapping_rows': int(invalid.sum()), 'policy': policy})
