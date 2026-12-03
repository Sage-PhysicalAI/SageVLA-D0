"""Atomic first publication; retain original subsequent phase and bounds."""
from lerobot.datasets.pretraining_layout import asset_name
import importlib.util
import json
import os
from pathlib import Path
import stat
import threading
import time

SOURCE = Path(os.environ["D0_TRAIN_QC_ROOT"]) / asset_name("phase_publication/atomic_volatile.py")
spec = importlib.util.spec_from_file_location('atomic_phase_writer', SOURCE)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
LIMIT = original.LIMIT


class PhaseSlot(original.PhaseSlot):
    def __init__(self, root, rank, worker):
        root = Path(root)
        s = root.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
            raise ValueError('private owned phase directory required')
        if type(rank) is not int or type(worker) is not int or not 0 <= rank < 64 or not 0 <= worker < 4:
            raise ValueError('rank/worker outside original topology')
        self.pid, self.thread = os.getpid(), threading.get_ident()
        self.identity = dict(pid=self.pid, rank=rank, worker=worker)
        self.context = {}; self.last_context = {}; self.stack = []; self.sequence = 0; self.closed = False
        self.path = root / f'RANK{rank}_WORKER{worker}.phase'
        pending = self.path.with_name(self.path.name + '.pending')
        fd = os.open(pending, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            packet = dict(self.identity, stage='phase.initialized', sequence=0,
                          monotonic=time.monotonic(), active=[])
            raw = json.dumps(packet, separators=(',', ':'), allow_nan=False).encode()
            if len(raw) > LIMIT or os.write(fd, raw.ljust(LIMIT, b' ')) != LIMIT:
                raise OSError('short atomic initial phase publication')
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size != LIMIT:
                raise ValueError('initial phase bound violated')
            # link is atomic AND no-clobber; unlike replace it rejects an existing owner.
            os.link(pending, self.path, follow_symlinks=False)
            self.fd = fd
            self.published_identity = (info.st_dev, info.st_ino)
        except BaseException:
            os.close(fd)
            raise
        finally:
            pending.unlink()
