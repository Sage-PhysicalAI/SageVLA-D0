"""Frozen loader constructor seam; the legacy mount argument is never accessed."""
import os
from pathlib import Path
from gpfs_records import GPFSRecords

ROOT = Path(os.environ.get("D0_TRAIN_DATA_ROOT", "/path/to/private-resource"))


class MountedRecords(GPFSRecords):
    def __init__(self, index_root, mount_root, root_map):
        if (Path(index_root) != ROOT / 'manifest-index-v2'
                or mount_root != '/mnt/linchengyu/m1-readonly'):
            raise ValueError('exact frozen M1 index and constructor required')
        super().__init__(index_root, ROOT / 'full-pack-v2', root_map)
