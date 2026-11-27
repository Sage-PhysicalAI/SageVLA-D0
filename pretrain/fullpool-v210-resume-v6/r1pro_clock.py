"""R1Pro-only PTS localization; original strict 1ms alignment is unchanged.

Playback lookup chooses the frame *containing* a time, not the nearest PTS.
Probe both sides of the allowed PTS interval and accept one unique actual PTS
strictly within the original tolerance. Never round a clock or use frame/fps
as a replacement for a published episode origin.
"""

import types
import json
import numpy as np
import torch

TOLERANCE = 0.001
OFFSETS = np.array([0, 12, 25, 37, 50], np.int64)


def aligned_frames(decoder, expected):
    expected = np.asarray(expected, dtype=np.float64)
    if expected.shape != (5,) or not np.isfinite(expected).all():
        raise ValueError("five finite original timestamps required")
    # First half is precisely the previous lookup; second brackets the next
    # PTS without widening the acceptance interval. One bounded decode call.
    query = np.concatenate([expected + 1e-6, expected + TOLERANCE])
    batch = decoder.get_frames_played_at(seconds=query.tolist())
    pts = batch.pts_seconds.numpy()
    if batch.data.dtype != torch.uint8 or batch.data.shape[:2] != (10, 3):
        raise ValueError("real RGB uint8 frames required")
    if pts.shape != (10,) or not np.isfinite(pts).all():
        raise ValueError("finite decoded PTS required")
    indices = []
    for i, target in enumerate(expected):
        matching = {
            float(pts[j]): j for j in (i, i + 5) if abs(pts[j] - target) < TOLERANCE
        }
        if len(matching) != 1:
            raise ValueError(
                "decoded media PTS differs from numeric clock or is ambiguous: "
                + json.dumps(
                    dict(
                        target=float(target),
                        candidates=[float(pts[i]), float(pts[i + 5])],
                        tolerance=TOLERANCE,
                    )
                )
            )
        indices.append(next(iter(matching.values())))
    chosen = pts[indices]
    if np.any(np.abs(chosen - expected) >= TOLERANCE) or np.any(np.diff(chosen) <= 0):
        raise ValueError("decoded media PTS differs from numeric clock")
    return (
        batch.data[indices],
        chosen,
        dict(
            requested_timestamps=expected.tolist(),
            previous_lookup_pts=pts[:5].tolist(),
            previous_lookup_errors=(pts[:5] - expected).tolist(),
            selected_pts=chosen.tolist(),
            selected_errors=(chosen - expected).tolist(),
            corrected_selections=int(np.count_nonzero(pts[:5] != chosen)),
            tolerance_seconds=TOLERANCE,
        ),
    )


def media(self, window, cameras=None):
    from torchcodec.decoders import VideoDecoder
    from array_native_base import inside

    available = [k for k, f in self.info["features"].items() if f["dtype"] == "video"]
    cameras = available if cameras is None else list(cameras)
    if (
        not cameras
        or set(cameras) - set(available)
        or len(cameras) != len(set(cameras))
    ):
        raise ValueError("explicit unique source cameras required")
    result, audit = {}, []
    e, start, fps = window["episode"], window["start"], float(self.info["fps"])
    for camera in cameras:
        prefix = "videos/" + camera + "/"
        origin, stop = e[prefix + "from_timestamp"], e[prefix + "to_timestamp"]
        if abs(stop - origin - e["length"] / fps) > 1 / fps + 0.001:
            raise ValueError("episode media duration differs from numeric clock")
        expected = origin + window["timestamps"][OFFSETS]
        if abs(window["timestamps"][0] - start / fps) >= 0.001:
            raise ValueError("nonzero numeric episode clock needs explicit binding")
        if expected[0] < origin - 0.001 or expected[-1] >= stop:
            raise ValueError("media timestamps outside declared episode")
        path = inside(
            self.root,
            self.info["video_path"].format(
                video_key=camera,
                chunk_index=e[prefix + "chunk_index"],
                file_index=e[prefix + "file_index"],
            ),
        )
        decoder = VideoDecoder(
            str(path), device="cpu", num_ffmpeg_threads=1, seek_mode="exact"
        )
        data, pts, detail = aligned_frames(decoder, expected)
        result[camera] = dict(
            frames=data,
            path=str(path),
            requested_timestamps=expected.tolist(),
            pts=pts.tolist(),
            alignment_max_error_seconds=float(np.max(np.abs(pts - expected))),
            location_method="declared_episode_origin_plus_numeric_timestamp_strict_pts_bracket",
        )
        audit.append(
            dict(
                camera=camera,
                episode=e["episode_index"],
                start=start,
                origin=origin,
                path=str(path),
                **detail,
            )
        )
        del decoder
    self.clock_audit = audit
    return result


def bind(candidate):
    """Bind only this independent R1Pro candidate's readers, not global classes."""
    if not candidate.reader or any(
        not name.startswith("sim_behavior_r1_pro.") for name in candidate.reader
    ):
        raise ValueError("R1Pro-only clock binding")
    for reader in candidate.reader.values():
        reader.media = types.MethodType(media, reader)
