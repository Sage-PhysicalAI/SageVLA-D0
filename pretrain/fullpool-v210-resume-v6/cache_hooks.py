"""Fresh CPU-service-only bounded caches; never changes validation or targets."""

from collections import OrderedDict
import copy
import json
import os
from pathlib import Path


class JsonCache:
    def __init__(self, original, limit=8 * 2**20, entries=64):
        self.original, self.limit, self.entries = original, limit, entries
        self.items = OrderedDict()
        self.bytes = self.hits = self.misses = 0

    def __call__(self, value, *args, **kwargs):
        # Custom decoders/hooks preserve their original execution and side effects.
        if args or kwargs or type(value) is not str or not 64 <= len(value) <= 262144:
            return self.original(value, *args, **kwargs)
        if value in self.items:
            self.hits += 1
            self.items.move_to_end(value)
            return copy.deepcopy(self.items[value][0])
        result = self.original(value)
        # Conservative object graph budget, including both key and cached tree.
        import sys

        def size(x):
            if isinstance(x, dict):
                return sys.getsizeof(x) + sum(size(k) + size(v) for k, v in x.items())
            if isinstance(x, list):
                return sys.getsizeof(x) + sum(size(v) for v in x)
            return sys.getsizeof(x)

        cost = sys.getsizeof(value) + size(result)
        self.misses += 1
        if cost <= self.limit:
            while self.items and (
                len(self.items) >= self.entries or self.bytes + cost > self.limit
            ):
                _, (_, old_cost) = self.items.popitem(last=False)
                self.bytes -= old_cost
            self.items[value] = (copy.deepcopy(result), cost)
            self.bytes += cost
        return result

    def clear(self):
        self.items.clear()
        self.bytes = 0


class DecoderCache:
    def __init__(self, original, entries=4):
        self.original, self.entries = original, entries
        self.items = OrderedDict()
        self.hits = self.misses = self.bypassed = self.evictions = 0

    def __call__(self, path, *args, **kwargs):
        # No bytes/tensors, CUDA, approximate seek or unknown constructor options.
        if (
            args
            or not isinstance(path, (str, Path))
            or kwargs != dict(device="cpu", num_ffmpeg_threads=1, seek_mode="exact")
        ):
            self.bypassed += 1
            return self.original(path, *args, **kwargs)
        path = str(path)
        st = os.stat(path)
        identity = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        if path in self.items:
            before, decoder = self.items[path]
            if before != identity:
                # Fail closed, never turn mutation into a cache miss/fallback.
                raise ValueError("cached decoder source identity changed")
            self.hits += 1
            self.items.move_to_end(path)
            return decoder
        self.misses += 1
        while len(self.items) >= self.entries:
            self.items.popitem(last=False)
            self.evictions += 1
        decoder = self.original(path, **kwargs)
        self.items[path] = (identity, decoder)
        return decoder

    def clear(self):
        self.items.clear()


class Hooks:
    def __init__(self):
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("fresh CPU service only")
        import torchcodec.decoders as decoders

        self.decoders = decoders
        self.json_original = json.loads
        self.decoder_original = decoders.VideoDecoder
        self.json = JsonCache(self.json_original)
        self.decoder = DecoderCache(self.decoder_original)
        json.loads = self.json
        decoders.VideoDecoder = self.decoder

    def summary(self):
        return dict(
            json_hits=self.json.hits,
            json_misses=self.json.misses,
            json_bytes=self.json.bytes,
            json_entries=len(self.json.items),
            decoder_hits=self.decoder.hits,
            decoder_misses=self.decoder.misses,
            decoder_bypassed=self.decoder.bypassed,
            decoder_entries=len(self.decoder.items),
            decoder_evictions=self.decoder.evictions,
        )

    def close(self):
        json.loads = self.json_original
        self.decoders.VideoDecoder = self.decoder_original
        self.json.clear()
        self.decoder.clear()
