"""Bounded per-process stall evidence. No retries, data reads or RNG operations."""
import json
import os
from pathlib import Path
import stat
import sys
import threading
import time
from contextlib import contextmanager

LIMIT = 16384
_LOCAL = None


def private_root(root):
    p = Path(root)
    s = p.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError('private diagnostic root required')
    return p


class Probe:
    def __init__(self, root, role, rank, slot, *, threshold=60., interval=5.):
        if role not in ('worker', 'service') or type(rank) is not int or not 0 <= rank < 64:
            raise ValueError('probe role/rank')
        if type(slot) is not int or not 0 <= slot < (4 if role == 'worker' else 64):
            raise ValueError('probe slot')
        if not 0 < interval < threshold <= 60:
            raise ValueError('bounded probe timing')
        self.root = private_root(root)
        self.pid = os.getpid()
        self.tid = threading.get_ident()
        self.identity = dict(role=role, rank=rank, slot=slot, pid=self.pid,
                             process_started=time.time())
        self.path = self.root / f'STALL_{role}_{rank}_{slot}.json'
        if os.path.lexists(self.path):
            raise FileExistsError('probe must belong to a fresh segment')
        self.threshold, self.interval = threshold, interval
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.current = None
        self.sequence = 0
        self.last_written = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def check(self):
        if self.pid != os.getpid() or self.tid != threading.get_ident() or self.stop.is_set():
            raise ValueError('closed/foreign probe owner')
        if self.error is not None:
            raise RuntimeError('stall probe publication failed') from self.error

    @contextmanager
    def operation(self, stage, identity):
        self.check()
        if stage not in ('worker_init', 'getitem', 'collate', 'source_read'):
            raise ValueError('bounded stage')
        if not isinstance(identity, dict) or len(json.dumps(identity)) > 2048:
            raise ValueError('bounded input identity')
        if set(identity) - {'kind', 'component', 'sample_index', 'ordinal', 'manifest', 'row', 'source'}:
            raise ValueError('scalar identity fields only')
        if any(type(v) not in (str, int, type(None)) or (isinstance(v, str) and len(v) > 256)
               for v in identity.values()):
            raise ValueError('scalar identity only')
        with self.lock:
            if self.current is not None:
                raise ValueError('nested probe operation')
            self.sequence += 1
            self.current = dict(sequence=self.sequence, stage=stage,
                                input=dict(identity), monotonic=time.monotonic(), time=time.time())
        try:
            yield
        finally:
            with self.lock:
                self.current = None
            # Never suppress or replace the original input exception.

    def _run(self):
        try:
            while not self.stop.wait(self.interval):
                with self.lock:
                    row = self.current
                    if row is None or row['sequence'] == self.last_written:
                        continue
                    if time.monotonic() - row['monotonic'] < self.threshold:
                        continue
                    frame = sys._current_frames().get(self.tid)
                    if frame is None:
                        raise RuntimeError('owner thread absent')
                    frames = []
                    for _ in range(48):
                        if frame is None: break
                        frames.append(f'{frame.f_code.co_filename}:{frame.f_lineno} in {frame.f_code.co_name}\n')
                        frame = frame.f_back
                    stack = ''.join(reversed(frames))
                    packet = dict(self.identity, operation=dict(row), captured_at=time.time(),
                                  elapsed=time.monotonic()-row['monotonic'],
                                  stack=stack[-10000:], possibly_truncated=len(stack)>10000)
                    raw = json.dumps(packet, ensure_ascii=True, allow_nan=False).encode()
                    if len(raw) > LIMIT:
                        packet['stack'] = stack[-3000:]
                        packet['possibly_truncated'] = True
                        raw = json.dumps(packet, ensure_ascii=True, allow_nan=False).encode()
                    if len(raw) > LIMIT:
                        raise ValueError('stall receipt bound')
                    temp = self.path.with_name(self.path.name + '.pending')
                    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                    try:
                        if os.write(fd, raw) != len(raw):
                            raise OSError('short diagnostic write')
                    finally:
                        os.close(fd)
                    if os.path.lexists(self.path):
                        info = self.path.lstat()
                        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid():
                            raise ValueError('foreign diagnostic destination')
                        old = json.loads(self.path.read_text())
                        if any(old.get(k) != v for k, v in self.identity.items()):
                            raise ValueError('foreign diagnostic owner')
                    os.replace(temp, self.path)
                    self.last_written = row['sequence']
        except BaseException as error:
            self.error = error

    def close(self):
        self.check()
        with self.lock:
            if self.current is not None:
                raise ValueError('active operation cannot close')
        self.stop.set()
        self.thread.join(timeout=max(1., self.interval*2))
        if self.thread.is_alive() or self.error:
            raise RuntimeError('probe did not close cleanly')


def install(root, role, rank, slot):
    global _LOCAL
    if _LOCAL is not None:
        raise ValueError('one diagnostic probe per process')
    _LOCAL = Probe(root, role, rank, slot)
    return _LOCAL


def input_identity(row):
    if row['kind'] == 'm1':
        return dict(kind='m1', manifest=row['manifest'], row=row['row'], ordinal=row['ordinal'])
    d = row['draw']
    return dict(kind='trajectory', component=d['component'], sample_index=d['sample_index'],
                ordinal=d.get('valid_window_ordinal'))


def current():
    if _LOCAL is None:
        raise ValueError('diagnostic worker initializer missing')
    _LOCAL.check()
    return _LOCAL


def retain(destination, segments, node):
    """Only after owned children have joined/stopped; fixed current evidence slots."""
    import re
    destination = Path(destination)
    segments = private_root(segments)
    count = 0
    dirs = list(segments.iterdir())
    if len(dirs) > 121:
        raise ValueError('segment count bound')
    for directory in dirs:
        if re.fullmatch(r'S[0-9]{1,6}', directory.name) is None:
            raise ValueError('segment name')
        private_root(directory)
        files = list(directory.iterdir())
        if len(files) > 136:
            raise ValueError('slot count bound')
        for path in files:
            match = re.fullmatch(r'STALL_(worker|service)_([0-9]{1,2})_([0-9]{1,2})\.json', path.name)
            if match is None:
                # An interrupted atomic write is not a completed receipt.
                if path.name.endswith('.json.pending'): continue
                raise ValueError('unknown probe file')
            role, rank, slot = match[1], int(match[2]), int(match[3])
            if rank//8 != node or not 0<=slot<(4 if role=='worker' else 64):
                raise ValueError('foreign node slot')
            fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
            try:
                info=os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid() or info.st_size>LIMIT:
                    raise ValueError('probe receipt bound')
                raw=os.read(fd,LIMIT+1)
            finally: os.close(fd)
            row=json.loads(raw)
            if (row['role'],row['rank'],row['slot'])!=(role,rank,slot):
                raise ValueError('probe identity mismatch')
            target=destination/f'NODE{node}_{path.name}'
            if target.exists():
                info=target.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size>LIMIT:raise ValueError('target bound')
                prior=json.loads(target.read_text())
                if prior['captured_at']>=row['captured_at']:continue
            tmp=target.with_name(target.name+'.pending')
            fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
            try:
                if os.write(fd,raw)!=len(raw):raise OSError('short retained receipt')
                os.fsync(fd)
            finally:os.close(fd)
            os.replace(tmp,target);count+=1
    return dict(retained=count,source_payload_reads=0)


def diagnostic_channels(base, destination):
    class Channels(base):
        def __init__(self, root, node):
            super().__init__(root,node)
            self.node=node
            self.segments=Path(root)/'stall-segments'
            self.segments.mkdir(mode=0o700)
        def close(self):
            try:
                retain(destination,self.segments,self.node)
            finally:
                packets=super().close()
            return packets
    return Channels
