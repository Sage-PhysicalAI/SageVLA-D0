"""Explicit conversion mappings; recorded acquisition times remain untouched."""
import av
import numpy as np

from .hrdex import all_zero_arm as all_zero_arm, check_time as check_time, split_gaps as split_gaps
from . import hrdex
from .types import RuleResult


def feelsight(context):
    return context.dataset.get('synchronization', {}).get('mode') == 'feelsight_frame_index'


def source_clock(context):
    """Converted Feelsight videos contain one image per recorded source row."""
    rates, issues, lengths = [], [], {}
    for camera, location in context.ref.videos.items():
        with av.open(location['path']) as container:
            stream = container.streams.video[0]
            rate = float(stream.average_rate) if stream.average_rate else 0
            lengths[camera] = stream.frames
            if stream.frames != context.length or rate <= 0 or location['start'] != 0:
                issues.append(camera + ': expected an independent video with one frame per source row')
            rates.append(rate)
    if not rates or not np.allclose(rates, rates[0], rtol=0, atol=1e-8):
        issues.append('Missing videos or different camera frame rates')
    return (rates[0] if rates and rates[0] > 0 else context.info['fps']), lengths, issues


def video_timestamps(context):
    if not feelsight(context):
        return hrdex.video_timestamps(context)
    rate, _, _ = source_clock(context)
    return context.array('frame_index').reshape(-1) / rate


def mapping_integrity(context):
    if not feelsight(context):
        return hrdex.mapping_integrity(context)
    rate, lengths, issues = source_clock(context)
    return RuleResult('__source_mapping', 'hit' if issues else 'passed',
        '; '.join(issues) if issues else None, drop_episode=bool(issues),
        metrics={'mapping': context.dataset['synchronization'], 'source_video_fps': rate,
                 'actual_video_frames': lengths, 'expected_video_frames': context.length,
                 'issues': issues})
