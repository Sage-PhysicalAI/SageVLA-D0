"""Track issued and consumed training inputs and verify source identity."""
from lerobot.datasets.pretraining_layout import asset_name
import importlib.util
import json
from pathlib import Path
from full_pool_sampler import FullPoolTrajectory, catalog, GR_COUNTS

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('original_stream',ROOT.parent/'distributed_input/stream.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)

class Stream(base.Stream):
    def verify(self,audits):
        assert self.pending and len(audits)==4
        for desc,a in zip(self.pending[0][2],audits):
            assert desc['kind']==a['kind']
            if desc['kind']=='m1':
                assert all(desc[k]==a[k] for k in ('manifest','row','ordinal'))
            elif desc['draw']['component'].startswith('original:'):
                assert desc['draw']['sample_index']==a['sample_index']
                assert all(a[k] for k in ('condition_token_check','progress_identity_verified','no_resampling_on_failure'))
            else:
                assert a['adapter']=='trajectory_adapter' and a['no_resampling_on_failure']
                assert all(desc['draw'][k]==a[k] for k in ('sample_index','component','valid_window_ordinal','profile'))
                assert a['trajectory_sequence']['protected_prefix_complete']
                assert not a['trajectory_sequence']['synthetic_eos']
                assert a['state_text']['full_state_visible'] and a['state_text']['state_dimensions']==98

def original(packet):
    from contract import R
    path=R/asset_name("sampling")/asset_name("population_windows.json")
    population=json.loads(path.read_text())
    return FullPoolTrajectory(catalog(GR_COUNTS),population,packet)
