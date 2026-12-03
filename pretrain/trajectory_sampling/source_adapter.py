"""One isolated CPU source/group. Train-only uniform original-window indexing."""
from lerobot.datasets.pretraining_layout import asset_name

from bisect import bisect_right
import json
import sys
from probe_inputs import B, GROUPS, ARM_NAMES, build

EXPECTED = {
    "RoboMIND2": 57411074,
    "Dexora": 1415197,
    "T-DEX": 158077,
    "LabDex": 1976053,
    "T-Rex": 4940107,
    "HRhuman": 85208,
    "FMB": 234291,
    "panda_gripper": 675739,
    "panda_hand": 827534,
    "arm_profiles": 790487,
    "single_panda_eef": 15300428,
    "gr1_arms": 46062452,
    "r1pro_default": 110542686,
}


def cdf(rows, count):
    total = 0
    result = []
    for r in rows:
        n = count(r)
        if type(n) is not int or n < 0:
            raise ValueError("window population")
        total += n
        result.append(total)
    return result


def locate(cumulative, ordinal):
    if type(ordinal) is not int or not 0 <= ordinal < cumulative[-1]:
        raise ValueError("window ordinal")
    index = bisect_right(cumulative, ordinal)
    return index, ordinal - (cumulative[index - 1] if index else 0)


def runs_start(runs, ordinal):
    for a, b in runs:
        if ordinal < b - a:
            return a + ordinal
        ordinal -= b - a
    raise ValueError("original contiguous window ordinal")


class SourceAdapter:
    def __init__(self, name):
        self.name = name
        self.cache = None
        self.runtime = None
        sys.path.insert(0, str(B / asset_name("source_profiles")))
        if name == "RoboMIND2":
            from legacy_config_bridge import build as legacy

            self.module = legacy(name)
            self.refs = json.loads((B / asset_name("robomind/inputs.json")).read_text())[
                "roots"
            ]
            self.cdf = cdf(self.refs, lambda r: r["record"]["train_windows"])
            self.candidate = None
        elif name == "T-Rex":
            from legacy_config_bridge import build as legacy

            self.module = legacy(name)
            self.candidate = self.module.Candidate(name, diagnostic=True)
            self.refs = [
                r for r in self.candidate.split["episodes"] if r["split"] == "train"
            ]
            self.cdf = cdf(self.refs, lambda r: r["eligible_windows"])
        elif name == "HRhuman":
            self.candidate = build(name)
            from hr_calibration import bind

            self.calibration_binding = bind(self.candidate.reader)
            self.refs = [
                r for r in self.candidate.refs.values() if r["split"] == "train"
            ]
            self.cdf = cdf(self.refs, lambda r: r["eligible_h50"])
        else:
            self.candidate = build(name)
            if name == "r1pro_default":
                from r1pro_clock import bind

                bind(self.candidate)
            self.refs = [
                dict(r, _reference=i)
                for i, r in enumerate(self.candidate.refs)
                if r["split"] == "train"
                and (name != "arm_profiles" or r["name"] in ARM_NAMES)
            ]
            self.cdf = cdf(
                self.refs,
                lambda r: r.get(
                    "valid_windows",
                    r.get(
                        "valid_starts",
                        r.get(
                            "eligible_windows",
                            sum(b - a for a, b in r.get("valid_start_runs", [])),
                        ),
                    ),
                ),
            )
        assert self.cdf[-1] == EXPECTED[name], (name, self.cdf[-1], EXPECTED[name])

    def read(self, ordinal, *, profile=None, draw_ordinal=0):
        index, offset = locate(self.cdf, ordinal)
        ref = self.refs[index]
        if self.name == "RoboMIND2":
            if self.cache is None or self.cache[0] != index:
                reader, norm, split, info = self.module.bind(ref)
                episodes = [r for r in split["episodes"] if r["split"] == "train"]
                cumulative = cdf(
                    episodes, lambda r: r["h50_windows_before_media_semantic_gates"]
                )
                assert cumulative[-1] == ref["record"]["train_windows"]
                self.cache = (index, reader, norm, episodes, cumulative)
            _, reader, norm, episodes, cumulative = self.cache
            j, start = locate(cumulative, offset)
            r = episodes[j]
            record = ref["record"]
            window = reader.window(r["meta_part"], r["episode_index"], start)
            sample = norm.transform(
                self.module.project(window, record["profile"], diagnostic=True)
            )
            groups = ref["camera_groups"]
            choice = draw_ordinal % len(groups)
            media = reader.media(window, cameras=groups[choice])
            packed = self.module.pack_media(sample, media, choice, diagnostic=True)
            if self.runtime is None:
                self.runtime = self.module.load_runtime(max_length=1536)
            fast, chat, quality, _ = self.runtime
            out, _ = self.module.process(
                packed,
                record["profile"],
                record["stats"],
                window["task"],
                fast=fast,
                chat=chat,
                quality_processor=quality,
                hand_qc_degraded_probe=False,
                diagnostic=True,
            )
            detail = dict(
                root=record["root"],
                episode=r["episode_index"],
                start=start,
                camera_group=choice,
            )
        elif self.name == "T-Rex":
            if self.cache is None or self.cache[0] != ref["root"]:
                sys.path.insert(0, str(B / asset_name("wave_media_reader")))
                from wave_media_reader import WaveMediaReader

                self.cache = (
                    ref["root"],
                    WaveMediaReader(
                        ref["root"], max_episode_rows=20000, max_table_bytes=512 * 2**20
                    ),
                )
            reader = self.cache[1]
            window = reader.window(ref["part"], ref["episode"], offset)
            sample = self.candidate.sample(window, reader.info)
            media = reader.media(
                window, ["observation.images." + r for r in self.module.ROLES["T-Rex"]]
            )
            if self.runtime is None:
                self.runtime = self.module.load_runtime(max_length=1536)
            fast, chat, quality, _ = self.runtime
            out, _ = self.candidate.process(
                sample, media, fast=fast, chat=chat, quality=quality
            )
            detail = dict(root=ref["root"], episode=ref["episode"], start=offset)
        elif self.name == "HRhuman":
            runs = [
                (r["clean_start"], r["clean_start"] + r["eligible_h50"])
                for r in ref["source_frame_segments"]
            ]
            start = runs_start(runs, offset)
            out, detail = self.candidate.read(
                ref["clean_episode"], start, profile, split="train"
            )
        else:
            start = (
                runs_start(ref["valid_start_runs"], offset)
                if "valid_start_runs" in ref
                else offset
            )
            if self.name in GROUPS or self.name in ("arm_profiles", "gr1_arms"):
                out, _ = self.candidate.read(
                    ref["name"], ref["episode_index"], start, "train"
                )
                detail = dict(
                    name=ref["name"], episode=ref["episode_index"], start=start
                )
            elif self.name == "FMB":
                out, _ = self.candidate.read(
                    ref["episode_index"], start, "train", draw_ordinal=draw_ordinal
                )
                detail = dict(episode=ref["episode_index"], start=start)
            else:
                out, detail = self.candidate.read(
                    ref["_reference"], start, split="train"
                )
        sequence = out["trajectory_sequence_audit"]
        assert sequence["protected_prefix_complete"] and not sequence["synthetic_eos"]
        assert out["state_text_audit"]["full_state_visible"]
        return out, dict(
            source=self.name, ordinal=ordinal, split="train", detail=detail
        )

    def close(self):
        if self.name == "T-Rex":
            if self.cache is not None:
                self.cache[1].clear_media_cache()
        elif self.candidate is not None:
            self.candidate.close()
        self.cache = None
        self.runtime = None
