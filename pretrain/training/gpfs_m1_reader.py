"""Open the row index and its corresponding immutable GPFS packs."""
from lerobot.datasets.pretraining_layout import asset_name
import os
from pathlib import Path
from gpfs_records import GPFSRecords

ROOT = Path(os.environ["D0_TRAIN_DATA_ROOT"])


class IndexedPackRecords(GPFSRecords):
    def __init__(self, index_root, root_map):
        if Path(index_root) != ROOT / asset_name("vision_language/index"):
            raise ValueError('unexpected M1 row index')
        super().__init__(index_root, ROOT / asset_name("vision_language/packs"), root_map)
