"""Exact existing M1 objects from immutable GPFS packs, with the frozen row index.

No source mount access, network, fallback, retry, caching, or source writes.
The two index entries must bind the same key, length and modification identity.
"""
import os
from pathlib import Path
import re
import sqlite3
import stat

from candidate import safe_key
from record_adapter import PackedRecords


class GPFSRecords(PackedRecords):
    def __init__(self, index_root, pack_root, root_map):
        super().__init__(index_root, root_map)
        self.pack_root = Path(pack_root).resolve(strict=True)
        self.pack_db = None
        self.pack_pid = None

    def pack_connection(self):
        if self.pack_pid != os.getpid():
            if self.pack_db is not None:
                self.pack_db.close()
            self.pack_db = sqlite3.connect(
                (self.pack_root / 'index.sqlite').as_uri() + '?mode=ro', uri=True)
            self.pack_db.execute('PRAGMA query_only=ON')
            self.pack_pid = os.getpid()
        return self.pack_db

    def close(self):
        super().close()
        if getattr(self, 'pack_db', None) is not None:
            self.pack_db.close()
        self.pack_db = None
        self.pack_pid = None

    def __getstate__(self):
        state = super().__getstate__()
        state.update(pack_db=None, pack_pid=None)
        return state

    def fragment(self, key, start, length, limit=2**20):
        safe_key(key)
        if (type(start) is not int or type(length) is not int or start < 0
                or not 0 < length <= limit):
            raise ValueError('fragment bound')
        original = self.connection().execute(
            'SELECT length,modified FROM objects WHERE key=?', (key,)).fetchone()
        packed = self.pack_connection().execute(
            'SELECT pack,offset,length,modified FROM objects WHERE key=?', (key,)).fetchone()
        if original is None or packed is None:
            raise KeyError(key)
        name, base, size, modified = packed
        if (size, modified) != original:
            raise ValueError('GPFS object identity differs from frozen row index')
        if (not isinstance(name, str) or re.fullmatch(r'part[0-9]{5}\.pack', name) is None
                or type(base) is not int or base < 0 or type(size) is not int
                or size < 0 or start + length > size):
            raise ValueError('pack name or object extent')
        parent = os.open(self.pack_root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        fd = None
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or base + size > info.st_size:
                raise ValueError('pack missing or truncated')
            chunks = []
            remaining, offset = length, base + start
            while remaining:
                chunk = os.pread(fd, min(remaining, 2**20), offset)
                if not chunk:
                    raise ValueError('short GPFS pack read')
                chunks.append(chunk)
                offset += len(chunk)
                remaining -= len(chunk)
            return b''.join(chunks)
        finally:
            if fd is not None:
                os.close(fd)
            os.close(parent)
