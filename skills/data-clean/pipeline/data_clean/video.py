"""One source decode per camera, shared quality features, disk-backed output frames."""
from pathlib import Path
import time
from contextlib import contextmanager
from fractions import Fraction

import av
import cv2
import numpy as np

from .filters.video import VideoRule
from .types import RuleResult
from .transforms import transform_image


@contextmanager
def source_frames(context, camera, image_errors=None):
    """Embedded RGB bytes and video frames share the quality traversal."""
    from .io import video_path
    if context.info['features'][camera]['dtype'] == 'image':
        def frames():
            for index, scalar in enumerate(context.table[camera]):
                value = scalar.as_py()
                from .io import encoded_image
                try:
                    decoded = cv2.imdecode(np.frombuffer(encoded_image(value, context.dataset['input']), np.uint8), cv2.IMREAD_COLOR)
                    if decoded is None:
                        raise ValueError('invalid embedded image bytes')
                    if list(decoded.shape) != context.info['features'][camera]['shape']:
                        raise ValueError(f'image shape {decoded.shape} != metadata')
                except (OSError, ValueError, cv2.error) as exc:
                    # Image rows are independently encoded. A corrupt row must
                    # not hide later valid rows as a stopped video stream does.
                    if image_errors is not None:
                        image_errors['count'] = image_errors.get('count', 0) + 1
                        image_errors.setdefault('first_error', f'{camera}: frame {index}: {exc}')
                    continue
                frame = av.VideoFrame.from_ndarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), format='rgb24')
                frame.pts = index
                frame.time_base = Fraction(1, 1) / Fraction(str(context.info['fps']))
                yield frame
        yield frames()
    else:
        with av.open(str(video_path(context.dataset, context.info, context.ref.episode_index, camera))) as container:
            stream = container.streams.video[0]
            stream.thread_count = 1
            location = context.ref.videos.get(camera)
            if location and location['start'] > 0:
                container.seek(int(location['start']/stream.time_base), stream=stream, backward=True, any_frame=False)
            yield container.decode(stream)


def collect(context, rules, directory, export, disk_budget_bytes):
    from .io import video_path
    declared = [key for key, spec in context.info["features"].items() if spec["dtype"] == "video" or (spec['dtype'] == 'image' and spec['shape'][-1] == 3)]
    image_fields = [key for key, spec in context.info['features'].items() if spec['dtype'] == 'image']
    output_cameras = [c for c in dict.fromkeys([*declared, *image_fields]) if c not in context.dataset["output"]["drop_fields"]] if export else []
    copy_shards = context.dataset['output'].get('video_mode') == 'copy_shards'
    instances = []
    cameras = set(output_cameras)
    for rule in rules:
        candidates = list(dict.fromkeys([*declared, *image_fields])) if rule['name'] == 'decode_failure' else declared
        selected = candidates if rule["params"]["cameras"] == "all" else rule["params"]["cameras"]
        cameras.update(selected)
        instances.append(VideoRule(context, rule, selected))
    spool, metrics = {}, {"source_decode_calls": 0, "decoded_source_frames": 0, "spool_bytes": 0, "video_errors": {}, "image_invalid_frames": {}, "video_feature_computations": 0}
    start = time.perf_counter()
    tolerance = 0.001
    hard_invalid = np.zeros(context.length, dtype=bool)
    timestamp_rows = np.flatnonzero(np.isfinite(context.timestamps))
    timestamp_rows = timestamp_rows[np.argsort(context.timestamps[timestamp_rows], kind="stable")]
    valid_timestamps = context.timestamps[timestamp_rows]
    for camera in sorted(cameras):
        embedded = context.info['features'][camera]['dtype'] == 'image'
        seen = np.zeros(context.length, dtype=bool)
        source_shape = tuple(context.info["features"][camera]["shape"])
        memory = None
        frame_stats = np.zeros((context.length, 4, 3), dtype=np.float64) if camera in output_cameras and (copy_shards or embedded) else None
        if camera in output_cameras and not copy_shards and not embedded:
            size = context.length * int(np.prod(source_shape))
            if metrics["spool_bytes"] + size > disk_budget_bytes:
                raise OSError(f"Episode frame spool exceeds disk budget ({disk_budget_bytes} bytes)")
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / (camera + ".frames")
            memory = np.memmap(target, dtype=np.uint8, mode="w+", shape=(context.length, *source_shape))
            spool[camera] = {"path": str(target), "shape": (context.length, *source_shape)}
            metrics["spool_bytes"] += size
        relevant = [instance for instance in instances if camera in instance.cameras]
        sizes = {(i.rule["params"]["detection_width"], i.rule["params"]["detection_height"]) for i in relevant if i.rule["name"] != "decode_failure"}
        previous = {}
        previous_index = -2
        metrics["source_decode_calls"] += 1
        image_errors = {}
        try:
            if embedded and source_shape[-1] != 3:
                # Depth/grayscale is decoded without conversion to uint8 RGB.
                # Retain physical values for statistics; dark depth is valid.
                from .io import encoded_image
                channels = source_shape[-1]
                frame_stats = np.zeros((context.length, 4, channels), dtype=np.float64) if camera in output_cameras else None
                for index, scalar in enumerate(context.table[camera]):
                    try:
                        image = cv2.imdecode(np.frombuffer(encoded_image(scalar.as_py(), context.dataset['input']), np.uint8), cv2.IMREAD_UNCHANGED)
                        if image is None:
                            raise ValueError('invalid image bytes')
                        if image.ndim == 2:
                            image = image[..., None]
                        if tuple(image.shape) != source_shape:
                            raise ValueError(f'image shape {image.shape} != metadata {source_shape}')
                    except (OSError, ValueError, cv2.error) as exc:
                        image_errors['count'] = image_errors.get('count', 0) + 1
                        image_errors.setdefault('first_error', f'{camera}: frame {index}: {exc}')
                        continue
                    seen[index] = True
                    metrics['decoded_source_frames'] += 1
                    if frame_stats is not None:
                        mean, deviation = cv2.meanStdDev(image)
                        mean, deviation = mean.ravel(), deviation.ravel()
                        extrema = np.asarray([cv2.minMaxLoc(channel)[:2] for channel in cv2.split(image)])
                        frame_stats[index] = [mean, deviation ** 2 + mean ** 2, extrema[:, 0], extrema[:, 1]]
                    for instance in relevant:
                        instance.consume(camera, index, {})
                continue
            with source_frames(context, camera, image_errors) as frames:
                for frame in frames:
                    metrics["decoded_source_frames"] += 1
                    if frame.time is None:
                        raise ValueError("Decoded frame has no presentation timestamp")
                    timestamp = float(frame.time)
                    if context.info["codebase_version"] == "v3.0" and not embedded:
                        location = context.ref.videos.get(camera)
                        if location is None:
                            break
                        if timestamp < location["start"] - tolerance:
                            continue
                        stop = location['stop']
                        if context.dataset.get('synchronization'):
                            stop = location['start'] + context.timestamps[-1] + 1/context.info['fps']
                        if timestamp >= stop - tolerance:
                            break
                        timestamp -= location["start"]
                    pos = int(np.searchsorted(valid_timestamps, timestamp))
                    candidates = [int(timestamp_rows[i]) for i in [pos - 1, pos] if 0 <= i < len(timestamp_rows)]
                    if not candidates:
                        continue
                    index = min(candidates, key=lambda i: abs(context.timestamps[i] - timestamp))
                    if abs(context.timestamps[index] - timestamp) > tolerance or seen[index]:
                        continue
                    image = frame.to_ndarray(format="rgb24")
                    if image.shape != source_shape:
                        raise ValueError(f"{camera}: decoded shape {image.shape} != metadata {source_shape}")
                    seen[index] = True
                    if frame_stats is not None:
                        mean, deviation = cv2.meanStdDev(image)
                        mean, deviation = mean.ravel()/255, deviation.ravel()/255
                        extrema = np.asarray([cv2.minMaxLoc(channel)[:2] for channel in cv2.split(image)]) / 255
                        frame_stats[index] = [mean, deviation**2 + mean**2, extrema[:, 0], extrema[:, 1]]
                    if memory is not None:
                        memory[index] = image
                    # Decoder emits RGB; convert once to the declared source pixel convention.
                    source_color = context.dataset["schema"].get("images", {}).get("color_space", "RGB")
                    source = image if source_color == "RGB" else image[..., ::-1]
                    full_gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY if source_color == "RGB" else cv2.COLOR_BGR2GRAY) if sizes else None
                    features_by_size = {}
                    for size in sizes:
                        gray = cv2.resize(full_gray, size, interpolation=cv2.INTER_AREA)
                        needs = [i for i in relevant if i.rule["name"] != "decode_failure" and (i.rule["params"]["detection_width"], i.rule["params"]["detection_height"]) == size]
                        features = {}
                        black_thresholds = {i.rule["params"]["dark_pixel_threshold"] for i in needs if i.rule["name"] == "black_frame"}
                        if black_thresholds:
                            histogram = np.bincount(gray.ravel(), minlength=256).cumsum() / gray.size
                            features["dark_fraction"] = {threshold: float(histogram[int(threshold)]) for threshold in black_thresholds}
                        if any(i.rule["name"] == "blur_frame" for i in needs):
                            features["laplacian_variance"] = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                        if any(i.rule["name"] == "visual_static" for i in needs):
                            prior = previous.get(size)
                            features["mean_difference"] = float(np.abs(gray.astype(np.int16) - prior.astype(np.int16)).mean()) if prior is not None and index == previous_index + 1 else float("inf")
                            previous[size] = gray
                        features_by_size[size] = features
                        metrics["video_feature_computations"] += 1
                    for instance in relevant:
                        p = instance.rule["params"]
                        features = features_by_size.get((p["detection_width"], p["detection_height"]), {})
                        instance.consume(camera, index, features)
                    previous_index = index
                    if seen.all():
                        break
        except (av.error.FFmpegError, OSError, IndexError, ValueError) as exc:
            metrics["video_errors"][camera] = str(exc)
        finally:
            if image_errors:
                metrics['video_errors'][camera] = image_errors['first_error']
                metrics['image_invalid_frames'][camera] = image_errors['count']
            if memory is not None:
                memory.flush()
                del memory
            if frame_stats is not None:
                directory.mkdir(parents=True, exist_ok=True)
                stats_path = directory / (camera + '.stats.npy')
                np.save(stats_path, frame_stats)
                spool[camera] = {'stats_path': str(stats_path)}
            # Also apply integrity when a depth/image branch continues above.
            if camera in output_cameras:
                hard_invalid |= ~seen
    results = [instance.finish() for instance in instances]
    if export and output_cameras:
        result = RuleResult("__video_integrity", "hit" if hard_invalid.any() else "passed", "Missing or invalid output image/video frames" if hard_invalid.any() else None, invalid=hard_invalid, metrics={"missing_frames": int(hard_invalid.sum())})
        results.insert(0, result)
    metrics["decode_s"] = time.perf_counter() - start
    return results, spool, metrics


def encode_segment(spool, camera, a, b, path, context):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = np.memmap(spool["path"], dtype=np.uint8, mode="r", shape=tuple(spool["shape"]))
    color = context.dataset["schema"].get("images", {}).get("color_space", "RGB")
    start = time.perf_counter()
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=Fraction(str(context.info["fps"])))
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast", "threads": "1"}
        stream.codec_context.thread_count = 1
        for index in range(a, b):
            image = np.asarray(source[index])
            declared = image if color == "RGB" else image[..., ::-1]
            image, current_color, _ = transform_image(declared, camera, context.dataset["transforms"], color)
            if index == a:
                stream.height, stream.width = image.shape[:2]
                if stream.width % 2 or stream.height % 2:
                    raise ValueError("H.264 output dimensions must be even; configure resize")
            frame = av.VideoFrame.from_ndarray(image, format="rgb24" if current_color == "RGB" else "bgr24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    del source
    return time.perf_counter() - start


def validate_video(path, length, fps, shape, start=None, stop=None, cache_dir=None):
    """Decode final encoded bytes and compute exact channel training statistics."""
    cache_path = descriptor = None
    if cache_dir is not None:
        import hashlib
        import json
        if int(length) != length:
            raise ValueError('Output video length must be integral')
        if any(int(x) != x for x in shape):
            raise ValueError('Output video shape mismatch')
        stat = Path(path).stat()
        # Hard-linked source and staging videos share bytes and this identity.
        # Any file rewrite, frame interval, FPS or shape change invalidates it.
        descriptor = [1, stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size,
                      int(length), float(fps), [int(x) for x in shape],
                      None if start is None else float(start), None if stop is None else float(stop)]
        digest = hashlib.sha256(json.dumps(descriptor).encode()).hexdigest()
        cache_path = Path(cache_dir)/(digest+'.json')
        if cache_path.exists():
            cached = json.loads(cache_path.read_text())
            if cached['descriptor'] == descriptor:
                return cached['stats'], cached['info']
    count, pixels = 0, 0
    sums, squares = np.zeros(3), np.zeros(3)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        if abs(float(stream.average_rate) - fps) > 1e-4:
            raise ValueError("Output video fps mismatch")
        if start is not None and start > 0:
            container.seek(int(start / stream.time_base), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if start is not None:
                if frame.time is None:
                    raise ValueError("Output video has no presentation timestamp")
                if float(frame.time) < start - .001:
                    continue
                if stop is not None and float(frame.time) >= stop - .001:
                    break
            image = frame.to_ndarray(format="rgb24")
            if image.shape != tuple(shape):
                raise ValueError("Output video shape mismatch")
            if frame.time is None or abs(float(frame.time) - (start or 0) - count / fps) > 0.001:
                raise ValueError("Output video timestamp mismatch")
            frame_pixels = image.shape[0] * image.shape[1]
            mean, deviation = cv2.meanStdDev(image)
            mean, deviation = mean.ravel() / 255, deviation.ravel() / 255
            sums += mean * frame_pixels
            squares += (deviation ** 2 + mean ** 2) * frame_pixels
            extrema = [cv2.minMaxLoc(channel)[:2] for channel in cv2.split(image)]
            low = np.minimum(low, np.asarray(extrema)[:, 0] / 255)
            high = np.maximum(high, np.asarray(extrema)[:, 1] / 255)
            pixels += frame_pixels
            count += 1
    if count != length:
        raise ValueError(f"Output video count mismatch: {count} != {length}")
    mean = sums / pixels
    std = np.sqrt(np.maximum(0, squares / pixels - mean ** 2))
    result = {"min": low, "max": high, "mean": mean, "std": std}
    stats = {key: value.reshape(3, 1, 1).tolist() for key, value in result.items()}
    stats["count"] = [count]
    video_info = {"video.height": shape[0], "video.width": shape[1], "video.channels": 3, "video.fps": fps, "video.codec": "h264", "video.pix_fmt": "yuv420p", "video.is_depth_map": False, "has_audio": False}
    if cache_path is not None:
        import os
        stat = Path(path).stat()
        if descriptor[1:5] != [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size]:
            raise ValueError('Video changed during validation')
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix(f'.tmp-{os.getpid()}')
        temporary.write_text(json.dumps({'descriptor': descriptor, 'stats': stats, 'info': video_info}))
        temporary.replace(cache_path)
    return stats, video_info
