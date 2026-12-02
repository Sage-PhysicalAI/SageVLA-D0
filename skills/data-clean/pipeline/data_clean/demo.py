"""Self-contained synthetic dataset for exercising the public CLI."""
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .io import DATA_PATH, VIDEO_PATH, safe_path, json_write, jsonl_write


def create_demo(directory, video=False, lerobot_version="v3"):
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    root = directory / "raw"
    features = {"observation.state": {"dtype": "float32", "shape": [2], "names": ["joint", "gripper"]}, "action": {"dtype": "float32", "shape": [2], "names": ["joint", "gripper"]}}
    for field in ["timestamp", "frame_index", "episode_index", "index", "task_index"]:
        features[field] = {"dtype": "float32" if field == "timestamp" else "int64", "shape": [1], "names": None}
    if video:
        features["observation.images.front"] = {"dtype": "video", "shape": [48, 64, 3], "names": ["height", "width", "channels"]}
    fps, length = 10, 40
    info = {"codebase_version": "v2.1", "robot_type": "synthetic", "fps": fps, "chunks_size": 1000, "data_path": DATA_PATH, "video_path": VIDEO_PATH if video else None, "features": features, "total_episodes": 3, "total_frames": 3 * length, "total_tasks": 1, "total_videos": 3 if video else 0, "total_chunks": 1, "splits": {"train": "0:3"}}
    episodes = []
    for episode in range(3):
        state = np.zeros((length, 2), dtype=np.float32)
        if episode != 1:
            state[8:18, 0] = np.linspace(0.1, 1, 10)
            state[18:25, 0] = 1
            state[25:33, 0] = np.linspace(1.1, 2, 8)
            state[33:, 0] = 2
            state[21:, 1] = 1
        if episode == 2:
            state[28, 0] = np.nan
        table = pa.table({"observation.state": pa.array(state.tolist(), type=pa.list_(pa.float32(), 2)), "action": pa.array(np.nan_to_num(state).tolist(), type=pa.list_(pa.float32(), 2)), "timestamp": pa.array(np.arange(length) / fps, type=pa.float32()), "frame_index": pa.array(range(length), type=pa.int64()), "episode_index": pa.array([episode] * length, type=pa.int64()), "index": pa.array(range(episode * length, (episode + 1) * length), type=pa.int64()), "task_index": pa.array([0] * length, type=pa.int64())})
        target = safe_path(root, DATA_PATH, episode, 1000)
        target.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, target)
        episodes.append({"episode_index": episode, "length": length, "tasks": ["拿起方块"]})
        if video:
            import av
            target = safe_path(root, VIDEO_PATH, episode, 1000, "observation.images.front")
            target.parent.mkdir(parents=True, exist_ok=True)
            with av.open(str(target), "w") as container:
                stream = container.add_stream("libx264", rate=fps)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for frame in range(length):
                    image = np.full((48, 64, 3), 100 + frame, dtype=np.uint8)
                    image[8:24, (frame % 30):frame % 30 + 16, 0] = 250
                    if episode == 0 and frame == 16:
                        image[:] = 0
                    for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
    json_write(root / "meta/info.json", info)
    jsonl_write(root / "meta/episodes.jsonl", episodes)
    jsonl_write(root / "meta/tasks.jsonl", [{"task_index": 0, "task": "拿起方块"}])
    # Input demo intentionally contains NaN; no fabricated valid training statistics.
    jsonl_write(root / "meta/episodes_stats.jsonl", [])
    rules = [{"id": "valid", "name": "required_fields", "on_hit": "drop_episode"}, {"id": "events", "name": "gripper_transition", "params": {"signal": "gripper", "abs_step_threshold": 0.5, "before_frames": 1, "after_frames": 1}, "on_hit": "protect_redundancy"}, {"id": "trim", "name": "boundary_static", "params": {"signal": "joint", "max_abs_step": 0.001, "min_duration_s": 0.3}, "on_hit": "drop_redundant_frames"}, {"id": "idle", "name": "static_episode", "params": {"signal": "joint", "max_abs_step": 0.001, "min_moving_fraction": 0.1}, "on_hit": "drop_episode"}]
    if video:
        rules.append({"id": "black", "name": "black_frame", "on_hit": "drop_invalid_frames"})
    if lerobot_version == "v3":
        convert_demo_to_v3(root, info, episodes, video)
    config = {"version": 1, "run": {"output_dir": "./cleaned", "workers": 1}, "datasets": [{"id": "demo", "input": "./raw", "lerobot_version": lerobot_version, "schema": {"joint": {"field": "observation.state", "dims": [0], "unit": "rad"}, "gripper": {"field": "observation.state", "dims": [1]}, **({"images": {"color_space": "RGB", "pixel_range": [0, 255]}} if video else {})}, "output": {"min_segment_frames": 3}, "rules": rules}]}
    path = directory / "clean.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    return path


def convert_demo_to_v3(root, info, episodes, video):
    """Create a realistic fixture: all source episodes share a Parquet and MP4."""
    from .io_v3 import DATA_PATH as data_template, VIDEO_PATH as video_template, EPISODES_PATH, shard_path, write_tasks
    tables = [pq.read_table(safe_path(root, DATA_PATH, row["episode_index"], 1000)) for row in episodes]
    frames = []
    if video:
        import av
        for row in episodes:
            with av.open(str(safe_path(root, VIDEO_PATH, row["episode_index"], 1000, "observation.images.front"))) as container:
                frames.extend(frame.to_ndarray(format="rgb24") for frame in container.decode(video=0))
    import shutil
    shutil.rmtree(root / "data")
    shutil.rmtree(root / "videos", ignore_errors=True)
    path = shard_path(root, data_template, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.concat_tables(tables), path)
    if video:
        path = shard_path(root, video_template, 0, 0, "observation.images.front")
        path.parent.mkdir(parents=True, exist_ok=True)
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=info["fps"])
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for image in frames:
                for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    total, metadata = 0, []
    for row in episodes:
        entry = {**row, "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": total, "dataset_to_index": total + row["length"], "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        if video:
            prefix = "videos/observation.images.front/"
            entry.update({prefix+"chunk_index": 0, prefix+"file_index": 0, prefix+"from_timestamp": total / info["fps"], prefix+"to_timestamp": (total + row["length"]) / info["fps"]})
        metadata.append(entry)
        total += row["length"]
    path = shard_path(root, EPISODES_PATH, 0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(metadata), path)
    write_tasks(root, [{"task_index": 0, "task": "拿起方块"}])
    for name in ["episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl"]:
        (root / "meta" / name).unlink(missing_ok=True)
    info.update(codebase_version="v3.0", data_path=data_template, video_path=video_template if video else None, data_files_size_in_mb=100, video_files_size_in_mb=200)
    json_write(root / "meta/info.json", info)
