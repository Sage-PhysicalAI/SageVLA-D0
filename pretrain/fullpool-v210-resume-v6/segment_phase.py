"""Retire only exited workers' own phase slots at a drained segment boundary."""
import json
import os
import stat
import re
from pathlib import Path


def retire_phase_slots(root, rank, workers):
    root = Path(root)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("private owned phase directory required")
    if type(rank) is not int or not 0 <= rank < 64 or len(workers) != 4:
        raise ValueError("rank/four-worker contract")
    if any(w.is_alive() or w.exitcode != 0 or not w.pid for w in workers):
        raise ValueError("all workers must join successfully before retirement")
    checked = []
    for worker, process in enumerate(workers):
        path = root / f"RANK{rank}_WORKER{worker}.phase"
        if os.path.lexists(path.with_name(path.name + ".pending")):
            raise ValueError("unfinished phase publication")
        if not os.path.lexists(path):
            continue  # A worker serving only M1 never creates a trajectory slot.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_size != 4096:
                raise ValueError("unexpected phase file")
            packet = json.loads(os.read(fd, 4097))
            if (packet.get("rank"), packet.get("worker"), packet.get("pid")) != (rank, worker, process.pid):
                raise ValueError("foreign phase owner")
            checked.append((path, st.st_dev, st.st_ino))
        finally:
            os.close(fd)
    for path, device, inode in checked:
        st = path.lstat()
        if (st.st_dev, st.st_ino) != (device, inode) or not stat.S_ISREG(st.st_mode):
            raise ValueError("phase identity changed after join")
        path.unlink()
    return dict(passed=True, retired=len(checked), workers=4, all_joined=True)


def retirement_aware_channels(base):
    class RetirementAwareChannels(base):
        def inspect(self, children):
            try:
                return super().inspect(children)
            except FileNotFoundError as error:
                path = Path(error.filename or '')
                match = re.fullmatch(r'RANK(\d+)_WORKER([0-3])\.phase', path.name)
                if path.parent != self.root or match is None or int(match[1]) not in self.ranks:
                    raise
                # Parent may retire a joined worker between exists/stat/read.
                # The next bounded supervisor tick inspects current slots.
                return None
    return RetirementAwareChannels
