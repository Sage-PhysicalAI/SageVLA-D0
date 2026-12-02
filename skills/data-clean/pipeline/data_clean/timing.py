"""Explicit output time axes and lossless compressed-video retiming."""
from fractions import Fraction
from itertools import zip_longest
from pathlib import Path
import hashlib
import math
import subprocess


def output_fps(dataset, source_fps):
    return dataset['output'].get('timebase_fps') or source_fps


def minimum_segment_frames(dataset, source_fps):
    settings = dataset['output']
    return max(settings['min_segment_frames'],
               math.ceil((settings.get('min_segment_duration_s') or 0) * output_fps(dataset, source_fps) - 1e-9))


def filter_short_segments(segments, minimum):
    """Apply the output length gate and report only the discarded source ranges."""
    from .types import RuleResult
    short = [(a, b) for a, b in segments if b - a < minimum]
    return [(a, b) for a, b in segments if b - a >= minimum], RuleResult(
        '__minimum_segment_frames', 'hit' if short else 'passed',
        'Output segment shorter than configured minimum' if short else None,
        metrics={'minimum': minimum, 'removed_segments': len(short),
                 'removed_frames': sum(b - a for a, b in short), 'ranges': short})


def retime_video(source, target, factor, source_fps=None):
    """Keep all compressed packets; multiply PTS/DTS, without pixel encoding."""
    import av
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve() or factor <= 0:
        raise ValueError('Video retiming requires distinct paths and positive scale')
    target.parent.mkdir(parents=True, exist_ok=True)
    extra=[]
    executable='ffmpeg'
    if source_fps is not None:
        import imageio_ffmpeg
        executable=imageio_ffmpeg.get_ffmpeg_exe()
        with av.open(str(source)) as container:
            source_tick=float(container.streams.video[0].time_base)
        ticks=1/source_fps/source_tick*factor
        extra=['-bsf:v',f'setts=pts=round(PTS/{ticks})*{ticks}:dts=round(DTS/{ticks})*{ticks}:duration={ticks}']
    result = subprocess.run([executable, '-v', 'error', '-nostdin', '-y',
        '-itsscale', str(factor), '-i', str(source), '-map', '0:v:0', '-c', 'copy', *extra, str(target)],
        capture_output=True, text=True)
    if result.returncode:
        raise ValueError('Video retiming failed: ' + result.stderr[-2000:])
    digest = hashlib.sha256()
    count = 0;maximum_grid_correction=0
    with av.open(str(source)) as old, av.open(str(target)) as new:
        a, b = old.streams.video[0], new.streams.video[0]
        if a.codec_context.extradata != b.codec_context.extradata:
            raise ValueError('Video codec data changed while retiming')
        left = (p for p in old.demux(a) if p.size)
        right = (p for p in new.demux(b) if p.size)
        for p, q in zip_longest(left, right):
            if p is None or q is None or bytes(p) != bytes(q):
                raise ValueError('Compressed video packets changed while retiming')
            for field in ('pts', 'dts'):
                x, y = getattr(p, field), getattr(q, field)
                if (x is None) != (y is None):
                    raise ValueError('Video timestamps disappeared while retiming')
                if x is not None:
                    expected=float(x*p.time_base)*factor
                    if source_fps is not None:
                        aligned=round(float(x*p.time_base)*source_fps)/source_fps*factor
                        correction=abs(aligned-expected)
                        if correction>2*float(p.time_base)*factor+1e-9:
                            raise ValueError('Source video timestamp is outside rounding tolerance')
                        maximum_grid_correction=max(maximum_grid_correction,correction)
                        expected=aligned
                    if abs(float(y*q.time_base)-expected)>float(q.time_base)+1e-9:
                        raise ValueError('Video timestamp scale mismatch')
            digest.update(bytes(p))
            count += 1
        if source_fps is not None and abs(float(b.average_rate)-source_fps/factor)>1e-5:
            raise ValueError('Container average frame rate differs from corrected sampling rate')
    return {'compressed_packets_verified': count, 'compressed_payload_sha256': digest.hexdigest(),
            'timestamp_scale': factor, 'source_grid_fps':source_fps, 'packet_durations_corrected':source_fps is not None,
            'max_timestamp_rounding_correction_s':maximum_grid_correction,'video_encode_calls': 0}


def align_video_timestamps(source, target, fps, ranges, reader_float32_clock=False):
    """Remux a shared shard, aligning only retained frame ranges to their clock.

    Each range is (original video start time, retained frame count). Unused
    packets, including source tail frames, remain in the shard. All compressed
    packets and codec data are verified unchanged before publication.
    """
    from bisect import bisect_right
    import av

    source, target = Path(source), Path(target)
    rate = Fraction(str(fps))
    if source.resolve() == target.resolve() or rate <= 0:
        raise ValueError('Timestamp alignment requires distinct paths and positive fps')
    ranges = sorted(set((float(start), int(length)) for start, length in ranges))
    if not ranges or any(not math.isfinite(start) or start < 0 or length <= 0 for start, length in ranges):
        raise ValueError('Timestamp alignment requires valid retained ranges')
    if any(a + n / fps > b + 1e-6 for (a, n), (b, _) in zip(ranges, ranges[1:])):
        raise ValueError('Retained video ranges overlap')
    starts = [start for start, _ in ranges]
    seen = [set() for _ in ranges]
    target.parent.mkdir(parents=True, exist_ok=True)
    maximum, count = 0.0, 0
    options = {'movie_timescale': '1000000'} if reader_float32_clock else {}
    with av.open(str(source)) as old, av.open(str(target), 'w', options=options) as new:
        a = old.streams.video[0]
        if a.codec_context.name != 'h264':
            raise ValueError('Timestamp alignment currently requires H.264 source video')
        tb = Fraction(1, math.lcm(a.time_base.denominator, rate.numerator,
                                 1000000 if reader_float32_clock else 1))
        step = int(1 / rate / tb)
        b = new.add_stream_from_template(a) if hasattr(new, 'add_stream_from_template') else new.add_stream(template=a)
        b.time_base = tb

        def aligned_pts(packet, record=False):
            if packet.pts is None:
                raise ValueError('Source video packet has no presentation timestamp')
            timestamp = float(packet.pts * packet.time_base)
            result = round(packet.pts * packet.time_base / tb)
            i = bisect_right(starts, timestamp + .001) - 1
            if i >= 0:
                start, length = ranges[i]
                index = round((timestamp - start) * fps)
                # Larger source errors were excluded by decode_failure. Do not
                # turn unused tail/corrupt timing packets into retained frames.
                if 0 <= index < length and abs(timestamp - start - index / fps) <= .001 + 1e-9:
                    if record:
                        if index in seen[i]:
                            raise ValueError('Multiple packets match one retained video frame')
                        seen[i].add(index)
                    if reader_float32_clock:
                        # The official reader adds float32 relative times to
                        # the stored double-precision episode offset. This can
                        # differ from rounding the exact sum by one ULP.
                        import numpy as np
                        query = float(np.float32(start + float(np.float32(index / fps))))
                        result = round(Fraction(str(query)) / tb)
                    else:
                        result = round(Fraction(str(start)) / tb) + index * step
            return result

        previous_dts = None
        for packet in old.demux(a):
            if not packet.size:
                continue
            if packet.dts is None:
                raise ValueError('Source video packet has no decoding timestamp')
            original_time = float(packet.pts * packet.time_base)
            pts = aligned_pts(packet, record=True)
            # Decode order need not share an episode's presentation clock;
            # preserve DTS, capping it only when rounding moved PTS earlier.
            dts = min(round(packet.dts * packet.time_base / tb), pts)
            if previous_dts is not None and dts <= previous_dts:
                raise ValueError('Timestamp alignment would change decoding order')
            previous_dts = dts
            maximum = max(maximum, abs(float(pts * tb) - original_time))
            packet.pts, packet.dts, packet.duration = pts, dts, step
            packet.time_base, packet.stream = tb, b
            new.mux(packet)
            count += 1
        if any(len(found) != length for found, (_, length) in zip(seen, ranges)):
            raise ValueError('Retained video range contains missing source frames')
    digest = hashlib.sha256()
    verified = 0
    with av.open(str(source)) as old, av.open(str(target)) as new:
        a, b = old.streams.video[0], new.streams.video[0]
        if a.codec_context.extradata != b.codec_context.extradata:
            raise ValueError('Video codec data changed during timestamp alignment')
        for p, q in zip_longest((p for p in old.demux(a) if p.size),
                               (p for p in new.demux(b) if p.size)):
            if p is None or q is None or bytes(p) != bytes(q):
                raise ValueError('Compressed video packets changed during timestamp alignment')
            mux_tolerance = max(float(tb), 1e-6 if reader_float32_clock else 0)
            if q.pts is None or abs(float(q.pts * q.time_base) - float(aligned_pts(p) * tb)) > mux_tolerance + 1e-9:
                raise ValueError('Muxed video presentation timestamp differs from retained clock')
            digest.update(bytes(p))
            verified += 1
    return {'compressed_packets_verified': verified, 'compressed_payload_sha256': digest.hexdigest(),
            'retained_frames_verified': sum(length for _, length in ranges),
            'reader_float32_clock': reader_float32_clock,
            'max_timestamp_rounding_correction_s': maximum, 'video_encode_calls': 0}
