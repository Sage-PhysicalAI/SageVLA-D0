"""VLA result checks adapted to the isolated PT runner's config and log layout."""

import re
from pathlib import Path


def verify_result(output: Path, episodes: int, cameras: list[str]) -> dict:
    final = {}
    for entry in output.glob("episode_*"):
        match = re.fullmatch(
            r"episode_(\d+)_(success|failure)(?:_[A-Za-z0-9]+(?:_[A-Za-z0-9]+)*)?",
            entry.name,
        )
        if not match or not entry.is_dir():
            raise RuntimeError("temporary or invalid episode remains")
        index = int(match[1])
        if index in final:
            raise RuntimeError("duplicate episode number")
        final[index] = match[2]
        videos = list(entry.glob("*.mp4"))
        if {p.name for p in videos} != {c + ".mp4" for c in cameras} or any(
            not p.is_file() or p.stat().st_size == 0 for p in videos
        ):
            raise RuntimeError("missing/empty task camera video")
    if set(final) != set(range(episodes)):
        raise RuntimeError("final episode indices incomplete")
    successes = sum(value == "success" for value in final.values())
    artifacts = list(output.glob("success_rate_*.txt"))
    if (
        len(artifacts) != 1
        or artifacts[0].name != f"success_rate_{successes}_{episodes}.txt"
    ):
        raise RuntimeError("success-rate artifact and episodes disagree")
    return {
        "episodes": episodes,
        "successes": successes,
        "episode_outcomes": [final[i] == "success" for i in range(episodes)],
        "videos": len(cameras) * episodes,
        "cameras": cameras,
    }
