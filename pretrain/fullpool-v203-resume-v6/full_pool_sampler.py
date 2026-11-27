"""Full-pool family sqrt weights; authenticated RNG-frontier migration.

No source IO, payload loading, global deduplication, or historical RNG replay.
The same 256 global descriptors are partitioned into 64 disjoint batches of 4.
"""

from bisect import bisect_right
import copy
import importlib.util
import math
from pathlib import Path
import random

PARENT = Path(__file__).resolve().parent.parent
PREDECESSOR = PARENT / "formal64-v1"
if not PREDECESSOR.is_dir():
    PREDECESSOR = PARENT / "m1-formal64-v1"  # Published source archive spelling.
SPEC = importlib.util.spec_from_file_location(
    "frozen_m1_sampling", PREDECESSOR / "sampling.py"
)
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)

VERSION = "full-pool-family-sqrt-v203-resume200k-v1"
OLD_COUNTS = dict(
    aria=9305310,
    mecka=86267750,
    scale=22484210,
    a1=350807275,
    agibotworld=247654256,
    galaxea=23945242,
    robomind=4999859,
    abc=66455106,
    eva=3153430,
    yam=143351,
    sharpa=28297668,
)
NEW_COUNTS = {
    "RoboMIND2": 57411074,
    "Dexora": 1415197,
    "T-DEX": 158077,
    "LabDex": 1976053,
    "T-Rex": 4940107,
    "HRhuman": 85208,
    "FMB": 234291,
    "GR00T": 174199326,
}
PROFILES = ("wave", "revo2", "wuji1", "allegro", "wuji2")
GR_COUNTS = dict(
    panda_gripper=675739,
    panda_hand=827534,
    arm_profiles=790487,
    single_panda_eef=15300428,
    gr1_arms=46062452,
    r1pro_default=110542686,
)


def catalog(gr_counts):
    if set(gr_counts) != {
        "panda_gripper",
        "panda_hand",
        "arm_profiles",
        "single_panda_eef",
        "gr1_arms",
        "r1pro_default",
    }:
        raise ValueError("exact six mutually exclusive GR routes required")
    if (
        any(type(n) is not int or n <= 0 for n in gr_counts.values())
        or sum(gr_counts.values()) != NEW_COUNTS["GR00T"]
    ):
        raise ValueError("GR training-window population mismatch")
    rows = []
    for source, count in OLD_COUNTS.items():
        rows.append(
            dict(
                family="RoboMIND" if source == "robomind" else source,
                component="original:" + source,
                windows=count,
            )
        )
    for source, count in NEW_COUNTS.items():
        if source != "GR00T":
            rows.append(
                dict(
                    family="RoboMIND" if source == "RoboMIND2" else source,
                    component=source,
                    windows=count,
                )
            )
    rows.extend(
        dict(family="GR00T", component="GR00T:" + s, windows=n)
        for s, n in sorted(gr_counts.items())
    )
    return rows


class FullPoolTrajectory:
    def __init__(self, components, old_population, state):
        if components != catalog(GR_COUNTS):
            raise ValueError("approved complete family/window catalog required")
        self.components = copy.deepcopy(components)
        self.old_population = old_population
        self.families = tuple(dict.fromkeys(x["family"] for x in components))
        if len(self.families) != 18 or len({x["component"] for x in components}) != len(
            components
        ):
            raise ValueError("18 families, unique components required")
        self.family_counts = [
            sum(x["windows"] for x in components if x["family"] == f)
            for f in self.families
        ]
        self.weights = [math.sqrt(n) for n in self.family_counts]
        self.pool_cdfs = {}
        for source, expected in OLD_COUNTS.items():
            pools = old_population["pools"][source]
            cdf = []
            for row in pools:
                cdf.append((cdf[-1] if cdf else 0) + row["count"])
            if cdf[-1] != expected:
                raise ValueError("frozen original population mismatch: " + source)
            self.pool_cdfs[source] = cdf
        self.restore(state)

    def restore(self, state):
        if (
            state["population_version"] != VERSION
            or state["components"] != self.components
        ):
            raise ValueError("versioned population mismatch")
        self.template = copy.deepcopy(state)
        self.origin = state["origin"]
        self.rng = random.Random()
        self.rng.setstate(BASE.tuples(state["rng_state"]))
        self.counts = copy.deepcopy(state["session_totals"])

    def next(self):
        family = self.rng.choices(self.families, weights=self.weights, k=1)[0]
        rows = [r for r in self.components if r["family"] == family]
        ordinal = self.rng.randrange(sum(r["windows"] for r in rows))
        for row in rows:
            if ordinal < row["windows"]:
                break
            ordinal -= row["windows"]
        component = row["component"]
        draw = dict(
            family=family,
            component=component,
            valid_window_ordinal=ordinal,
            sample_index=self.origin,
            sampler_seed=self.template["seed"],
            sampling_recipe=VERSION,
        )
        if component.startswith("original:"):
            source = component.split(":", 1)[1]
            entry = bisect_right(self.pool_cdfs[source], ordinal)
            offset = ordinal - (self.pool_cdfs[source][entry - 1] if entry else 0)
            profile = (
                self.rng.choice(PROFILES)
                if source in ("aria", "mecka", "scale")
                else ("wave" if source == "sharpa" else None)
            )
            # Keep the original resolver descriptor and accepted source recipe;
            # outer lineage records the changed selection distribution.
            draw.update(
                domain="human" if source in ("aria", "mecka", "scale") else "robot",
                source=source,
                profile=profile,
                population_entry=copy.deepcopy(
                    self.old_population["pools"][source][entry]
                ),
                valid_window_ordinal=offset,
                sampling_recipe=self.old_population["version"],
            )
        else:
            draw["profile"] = (
                self.rng.choice(PROFILES) if component == "HRhuman" else None
            )
        self.origin += 1
        self.counts[component] = self.counts.get(component, 0) + 1
        return draw

    def snapshot(self):
        return dict(
            copy.deepcopy(self.template),
            origin=self.origin,
            rng_state=self.rng.getstate(),
            session_totals=copy.deepcopy(self.counts),
        )


def migrate_frontier(frontier, components, *, optimizer_step=200000):
    if components != catalog(GR_COUNTS):
        raise ValueError("approved v203 components required")
    if optimizer_step != 200000 or frontier["version"] != "m1-elastic-logical64x4-v1":
        raise ValueError("exact accepted predecessor required")
    if frontier["route_origin"] != 39105 or frontier["step"] < 39105 + optimizer_step:
        raise ValueError("authentic issued frontier required")
    state = copy.deepcopy(frontier)
    state["version"] = FullPoolRouter.VERSION
    state["route_origin"] = state["step"] - optimizer_step
    old = state["trajectory"]
    state["trajectory"] = dict(
        old,
        population_version=VERSION,
        components=copy.deepcopy(components),
        session_totals={},
        legacy_population_version=old["population_version"],
        migration_origin=old["origin"],
    )
    return state


def continue_frontier(frontier, *, optimizer_step, source_route_origin=44633):
    """Keep all real full-pool RNG/counters; only rebase optimizer mapping."""
    if (
        frontier["version"] != "m1-fullpool-v203-logical64x4-v1"
        or frontier["route_origin"] != source_route_origin
        or type(optimizer_step) is not int or not 200000<=optimizer_step<600000 or optimizer_step%5000
        or frontier["step"] < source_route_origin+optimizer_step
        or frontier["trajectory"]["population_version"] != VERSION
        or frontier["trajectory"]["components"] != catalog(GR_COUNTS)
    ):
        raise ValueError("exact failed fullpool predecessor required")
    state = copy.deepcopy(frontier)
    state["route_origin"] = state["step"] - optimizer_step
    return state


class FullPoolRouter(BASE.ProductionSampler):
    VERSION = "m1-fullpool-v203-logical64x4-v1"

    @classmethod
    def restore(cls, state, trajectory):
        s = copy.deepcopy(state)
        if (
            s["version"],
            s["world_size"],
            s["microbatch"],
            s["accum"],
            s["gbs"],
            s["vqa_fraction"],
            s["total_steps"],
        ) != (cls.VERSION, 64, 4, 1, 256, [15, 100], 600000):
            raise ValueError("router contract mismatch")
        if (
            type(s["route_origin"]) is not int
            or not 39105 <= s["route_origin"] <= s["step"] <= s["route_origin"] + 600000
        ):
            raise ValueError("route offset mismatch")
        trajectory.restore(s["trajectory"])
        obj = cls(
            [dict(key=k, rows=n) for k, n in s["catalog"]],
            trajectory,
            route_seed=0,
            m1_seed=0,
            trajectory_end=s["trajectory_end"],
            global_step=s["step"],
            route_origin=s["route_origin"],
        )
        obj.route.setstate(BASE.tuples(s["route_rng"]))
        obj.m1.setstate(BASE.tuples(s["m1_rng"]))
        obj.m1_count = s["m1_count"]
        obj.consumed = obj._state()
        return obj
