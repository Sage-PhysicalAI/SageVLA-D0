"""Open the row index and its corresponding immutable GPFS packs."""
import os
from pathlib import Path
from gpfs_records import GPFSRecords

ROOT = Path(os.environ["D0_TRAIN_DATA_ROOT"])


class IndexedPackRecords(GPFSRecords):
    def __init__(self, index_root, root_map):
        if Path(index_root) != ROOT / 'manifest-index-v2':
            raise ValueError('unexpected M1 row index')
        super().__init__(index_root, ROOT / 'full-pack-v2', root_map)
