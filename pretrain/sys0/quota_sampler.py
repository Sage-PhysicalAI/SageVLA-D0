"""Exact source budgets with deterministic block shuffling and distributed resume."""

import math

import torch
from torch.utils.data import Sampler


class SourceQuotaShard(Sampler):
    """Cover each source once per cycle, then sample a shuffled partial cycle.

    Shuffle temporal blocks across sources to retain storage locality. All ranks
    share one global stream and take strided positions without padding/dropping.
    Quotas count sampled windows; oversampled sources repeat across cycles.
    """

    def __init__(self, lengths, quotas, rank, world_size, seed=42, block_size=256, skip_global=0):
        if len(lengths) != len(quotas) or not lengths:
            raise ValueError("Source lengths and quotas must match")
        if any(n < 1 for n in lengths) or any(n < 0 for n in quotas) or block_size < 1:
            raise ValueError("Invalid source size, quota or block size")
        total = sum(quotas)
        if total < 1 or total % world_size or not 0 <= rank < world_size:
            raise ValueError("Budget must divide evenly across ranks")
        if not 0 <= skip_global <= total or skip_global % world_size:
            raise ValueError("Resume must preserve rank alignment")
        self.rank, self.world_size, self.skip_global = rank, world_size, skip_global
        self.total, self.seed = total, seed
        self.plan = []
        offset = 0
        for sid, (length, quota) in enumerate(zip(lengths, quotas, strict=True)):
            remaining, cycle = quota, 0
            while remaining:
                cycle_seed = seed + sid * 100000007 + cycle * 1000003
                blocks = torch.randperm(
                    math.ceil(length / block_size), generator=torch.Generator().manual_seed(cycle_seed)
                ).tolist()
                for block in blocks:
                    start = block * block_size
                    available = min(block_size, length - start)
                    take = min(remaining, available)
                    self.plan.append((sid, offset + start, available, take, cycle_seed + block + 1))
                    remaining -= take
                    if not remaining:
                        break
                cycle += 1
            offset += length
        order = torch.randperm(len(self.plan), generator=torch.Generator().manual_seed(seed + 900000001))
        self.plan = [self.plan[i] for i in order.tolist()]

    def __len__(self):
        return (self.total - self.skip_global) // self.world_size

    def expected_source_counts(self):
        counts, position = {}, 0
        for sid, _, _, take, _ in self.plan:
            skipped = min(take, max(0, self.skip_global - position))
            counts[sid] = counts.get(sid, 0) + take - skipped
            position += take
        return counts

    def __iter__(self):
        position = 0
        for _, start, available, take, seed in self.plan:
            if position + take > self.skip_global:
                first = max(0, self.skip_global - position)
                first += (self.rank - position - first) % self.world_size
                order = torch.randperm(available, generator=torch.Generator().manual_seed(seed)).tolist()
                for local in range(first, take, self.world_size):
                    yield start + order[local]
            position += take
