"""Deterministic complete-batch distributed sampling."""

import math

import torch
from torch.utils.data import Sampler


class EpochShard(Sampler):
    """Shuffle blocks and windows inside blocks, then shard without padding or dropping.

    N and block_size must be divisible by world_size. This avoids silently repeating
    samples in DistributedSampler's padded tail; the production corpus satisfies it.
    """

    def __init__(self, length, rank, world_size, seed=42, block_size=256, skip_global=0):
        if not 0 <= rank < world_size or length < 1 or length % world_size:
            raise ValueError("Exact epoch needs nonempty equally divisible rank shards")
        if block_size < world_size or block_size % world_size:
            raise ValueError("Shuffle block must be divisible by world size")
        if not 0 <= skip_global <= length or skip_global % world_size:
            raise ValueError("Invalid global resume position")
        self.length, self.rank, self.world_size = length, rank, world_size
        self.seed, self.block_size, self.skip_global = seed, block_size, skip_global

    def __len__(self):
        return (self.length - self.skip_global) // self.world_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed)
        blocks = torch.randperm(math.ceil(self.length / self.block_size), generator=generator).tolist()
        seen = 0
        for block in blocks:
            start = block * self.block_size
            size = min(self.block_size, self.length - start)
            # Independent block seed makes resumed ordering independent of skipped blocks.
            if seen + size > self.skip_global:
                order = torch.randperm(
                    size, generator=torch.Generator().manual_seed(self.seed + block + 1)
                ).tolist()
                first = max(0, self.skip_global - seen)
                for i in range(first + self.rank, size, self.world_size):
                    yield start + order[i]
            seen += size


class RepeatedEpochShard(Sampler):
    """Repeat independently shuffled full epochs up to an exact global batch budget."""

    def __init__(self, length, rank, world_size, batch_size, steps, start=0, seed=42, block_size=256):
        if length < 1 or length % world_size:
            raise ValueError("Step-budget sampling requires equally sized rank shards")
        if not 0 <= start < steps:
            raise ValueError("Invalid step budget/resume position")
        self.length, self.rank, self.world_size = length, rank, world_size
        self.batch_size, self.steps, self.start = batch_size, steps, start
        self.seed, self.block_size = seed, block_size

    def __len__(self):
        return (self.steps - self.start) * self.batch_size

    def __iter__(self):
        position = self.start * self.batch_size * self.world_size
        epoch, offset = divmod(position, self.length)
        remaining = len(self)
        while remaining:
            shard = EpochShard(
                self.length, self.rank, self.world_size, self.seed + epoch * 1000003, self.block_size, offset
            )
            for index in shard:
                yield index
                remaining -= 1
                if not remaining:
                    return
            epoch += 1
            offset = 0
