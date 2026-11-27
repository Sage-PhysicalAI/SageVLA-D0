import bisect
import json
import os
from collections import OrderedDict
from pathlib import Path

import torch
from data98 import Episode
from pipeline98 import Pipeline98


class Dataset98(torch.utils.data.Dataset):
    def __init__(self, prepared, qwen, fast, stats):
        self.rows = json.loads((Path(prepared) / 'episodes.json').read_text())
        self.ends = []
        n = 0
        for row in self.rows:
            n += row['eligible_starts']
            self.ends.append(n)
        self.qwen, self.fast, self.stats = qwen, fast, stats
        self.owner = None
        self.pipeline = None
        self.episodes = OrderedDict()

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        if self.owner != os.getpid():
            self.pipeline = Pipeline98(self.qwen, self.fast, self.stats)
            self.episodes = OrderedDict()
            self.owner = os.getpid()
        ep = bisect.bisect_right(self.ends, index)
        if ep not in self.episodes:
            # Only arrays and metadata are cached, never image data or open HDF5
            # handles. This avoids reparsing every trajectory on random sampling.
            if len(self.episodes) >= 200:
                self.episodes.popitem(last=False)
            self.episodes[ep] = Episode(self.rows[ep]['path'])
            if len(self.episodes[ep].starts) != self.rows[ep]['eligible_starts']:
                raise ValueError('episode population changed')
        self.episodes.move_to_end(ep)
        local = index - (self.ends[ep - 1] if ep else 0)
        return self.pipeline(self.episodes[ep].read(local))
