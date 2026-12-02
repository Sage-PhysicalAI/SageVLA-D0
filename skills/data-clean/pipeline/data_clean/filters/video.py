"""Episode-local accumulators. Decoding and image feature computation live in video.py."""
import numpy as np
from .validity import outcome
from .motion import redundant_static


class VideoRule:
    def __init__(self, context, rule, cameras):
        self.context, self.rule, self.cameras = context, rule, cameras
        self.bad = {camera: np.zeros(context.length, dtype=bool) for camera in cameras}
        self.seen = {camera: np.zeros(context.length, dtype=bool) for camera in cameras}

    def consume(self, camera, index, features):
        if camera not in self.bad:
            return
        p, name = self.rule["params"], self.rule["name"]
        self.seen[camera][index] = True
        if name == "black_frame":
            hit = features["dark_fraction"][p["dark_pixel_threshold"]] >= p["min_dark_fraction"]
        elif name == "blur_frame":
            hit = features["laplacian_variance"] < p["min_laplacian_variance"]
        elif name == "visual_static":
            hit = features["mean_difference"] <= p["max_mean_difference"]
        else:
            hit = False
        self.bad[camera][index] = hit

    def finish(self):
        p, name = self.rule["params"], self.rule["name"]
        masks = []
        missing = {}
        for camera in self.cameras:
            absent = ~self.seen[camera]
            missing[camera] = int(absent.sum())
            masks.append(self.bad[camera] & ~absent if name == "visual_static" else self.bad[camera] | absent)
        stack = np.stack(masks)
        if p["aggregation"] == "any_required_camera":
            mask = stack.any(axis=0)
        else:
            mask = (~stack).sum(axis=0) < p["min_valid_cameras"]
        if name == "visual_static":
            mask = redundant_static(self.context, p, "interior", mask)
        return outcome(self.rule, mask, "Video quality threshold hit", {"camera_hits": {c: int(m.sum()) for c, m in zip(self.cameras, masks)}, "missing_frames": missing})
