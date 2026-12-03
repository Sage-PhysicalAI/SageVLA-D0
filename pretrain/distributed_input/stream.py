"""Same 256 global draws, physical-rank microsteps, drained save segments."""
from collections import deque
import copy
from contract import atomic


class Stream:
    def __init__(self, sampler, rank, root, total, world=16, publish=True):
        assert world in (16, 64) and 0 <= rank < world and 0 < total <= 5000
        self.sampler, self.rank, self.root = sampler, rank, root
        self.total, self.world, self.accum = total, world, 64 // world
        self.start, self.pending, self.started = sampler.step, deque(), False
        self.publish = publish

    def __len__(self):
        return self.total * self.accum

    def __iter__(self):
        assert not self.started, "no iterator replay"
        self.started = True
        for index in range(self.total):
            route, plans = self.sampler.issue()
            for micro in range(self.accum):
                plan = copy.deepcopy(plans[self.rank + self.world * micro])
                for row in plan:
                    row["close_worker"] = index * self.accum + micro >= len(self) - 4
                self.pending.append((route, micro, plan))
                assert len(self.pending) <= 9
                if self.publish:
                    atomic(self.root / f"RANK{self.rank}_ISSUED.json", self.sampler.issued_endpoint())
                yield plan

    def verify(self, audits):
        assert self.pending and len(audits) == 4
        for desc, audit in zip(self.pending[0][2], audits):
            assert desc["kind"] == audit["kind"]
            if desc["kind"] == "m1":
                assert all(desc[k] == audit[k] for k in ("manifest", "row", "ordinal"))
            else:
                assert desc["draw"]["sample_index"] == audit["sample_index"]
                assert all(audit[k] for k in ("condition_token_check", "progress_identity_verified", "no_resampling_on_failure"))

    def finish_micro(self, audits, optimizer_step, micro):
        self.verify(audits)
        route, actual_micro, _ = self.pending[0]
        assert actual_micro == micro and route == self.sampler.route_origin + optimizer_step
        self.pending.popleft()
        # Consumption commit is deliberately separate, after the global optimizer.

    def commit(self, optimizer_step):
        self.sampler.commit(self.sampler.route_origin + optimizer_step)

    def checkpoint(self):
        return self.sampler.checkpoint()

    def final(self):
        assert not self.pending and not self.sampler.pending
        assert self.sampler.step == self.start + self.total
        assert self.checkpoint() == self.sampler.issued_endpoint()
        return dict(passed=True, pending=0, route_step=self.sampler.step, updates=self.total)


def original(packet):
    from sampler import ProbabilitySampler
    from origin import restore

    class Original:
        def __init__(self):
            self.restore(packet)

        def restore(self, state):
            self.template = copy.deepcopy(state)
            self.s = restore(ProbabilitySampler, 20261004, state, state["origin"])

        def next(self):
            return self.s.draw()

        def snapshot(self):
            return dict(self.template, origin=self.s.draw_index, rng_state=self.s.rng.getstate())

    return Original()
