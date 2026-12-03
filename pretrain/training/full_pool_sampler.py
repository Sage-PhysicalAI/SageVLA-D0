"""Sample trajectories from disjoint dataset populations and restore the issued-input frontier."""
from lerobot.datasets.pretraining_layout import identifier
import copy
import importlib.util
import math
from pathlib import Path
import random

P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('trajectory_sampler',P.parent/'trajectory_sampling/full_pool_sampler.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
BASE=old.BASE
OLD_COUNTS=old.OLD_COUNTS
PROFILES=old.PROFILES
GR_COUNTS=old.GR_COUNTS
VERSION=identifier("disjoint-family-sqrt")
NEW_COUNTS=dict(old.NEW_COUNTS,RoboMIND2=57241973,HRrobot=732555,
    RoboMIND2_extension=16280582,ManuFacet_gripper=2441002)

def catalog(gr_counts=GR_COUNTS):
    rows=copy.deepcopy(old.catalog(gr_counts))
    for r in rows:
        if r['component']=='RoboMIND2':r['windows']=NEW_COUNTS['RoboMIND2']
    rows.extend(dict(family=f,component=c,windows=NEW_COUNTS[c]) for f,c in (
        ('HRrobot','HRrobot'),('RoboMIND','RoboMIND2_extension'),('ManuFacet','ManuFacet_gripper')))
    return rows

class FullPoolTrajectory(old.FullPoolTrajectory):
    def __init__(self,components,old_population,state):
        if components!=catalog():raise ValueError('exact audited disjoint population required')
        self.components=copy.deepcopy(components);self.old_population=old_population
        self.families=tuple(dict.fromkeys(r['family'] for r in components))
        if len(self.families)!=20 or len({r['component'] for r in components})!=27:
            raise ValueError('20 distinct families and 27 unique components required')
        self.family_counts=[sum(r['windows'] for r in components if r['family']==f) for f in self.families]
        self.weights=[math.sqrt(n) for n in self.family_counts];self.pool_cdfs={}
        for source,expected in OLD_COUNTS.items():
            total=0;cdf=[]
            for r in old_population['pools'][source]:total+=r['count'];cdf.append(total)
            if total!=expected:raise ValueError('frozen original population changed: '+source)
            self.pool_cdfs[source]=cdf
        self.restore(state)

    def restore(self,state):
        if state['population_version']!=VERSION or state['components']!=self.components:
            raise ValueError('trajectory population/catalog mismatch')
        self.template=copy.deepcopy(state);self.origin=state['origin'];self.rng=random.Random()
        self.rng.setstate(BASE.tuples(state['rng_state']));self.counts=copy.deepcopy(state['session_totals'])

    def next(self):
        d=super().next()
        if not d['component'].startswith('original:'):d['sampling_recipe']=VERSION
        return d

class FullPoolRouter(old.FullPoolRouter):
    VERSION=identifier("mixed-disjoint-families-64x4")

def migrate_frontier(frontier, *, optimizer_step, route_origin):
    if (frontier['version']!=FullPoolRouter.VERSION or type(route_origin) is not int or route_origin < 0
        or frontier['route_origin']!=route_origin
        or frontier['trajectory']['population_version']!=VERSION
        or frontier['trajectory']['components']!=catalog()
        or type(optimizer_step) is not int or not 245000<=optimizer_step<600000
        or optimizer_step%5000 or frontier['step']<route_origin+optimizer_step):
        raise ValueError('issued frontier for the disjoint population and accepted normal save required')
    if (frontier['world_size'],frontier['microbatch'],frontier['accum'],frontier['gbs'],
        frontier['vqa_fraction'],frontier['total_steps'])!=(64,4,1,256,[15,100],600000):
        raise ValueError('frozen mixed recipe required')
    state=copy.deepcopy(frontier);state['version']=FullPoolRouter.VERSION
    state['route_origin']=state['step']-optimizer_step
    assert state['trajectory']==frontier['trajectory']  # exact existing population/RNG, no redraw
    # Keep each live RNG, route step, trajectory/M1 counters, historical per-component
    # totals and termination bounds. Only the optimizer/input offset changes;
    # the admitted population is unchanged. No re-seed, replay or input redraw.
    return state
