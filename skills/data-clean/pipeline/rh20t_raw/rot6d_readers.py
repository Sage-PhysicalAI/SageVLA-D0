"""Opt-in rot6D adapters: preserve existing causal/native-wrench window semantics."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
from rot6d import pose_wxyz_to_rot6d,TCP_ORDER,LAYOUT


def read_native_window(root,episode,anchor):
    """FMB/ManuFacet legacy paired window, with relative xyz+rot6D and unchanged force."""
    root=Path(root);meta=json.loads((root/'manifest.json').read_text())
    upstream=Path(meta['upstream_quaternion_root'])
    module_path=upstream.parent/'tmp_read_native_window.py'
    # Existing audited helper has sibling imports; do not alter or duplicate its timing rules.
    sys.path.insert(0,str(module_path.parent))
    try:
        spec=importlib.util.spec_from_file_location('rh20t_rot6d_native_reader',module_path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        sample,contract=module.read_window(upstream,episode,anchor)
    finally:sys.path.pop(0)
    result=dict(sample)
    for key in ['history_pose','future_pose']:result[key]=pose_wxyz_to_rot6d(sample[key])
    return result,{**contract,'tcp_order':TCP_ORDER,'rotation_representation':LAYOUT,
                   'pose_frame':'decision-time TCP relative as in the upstream paired reader'}


class Rot6DDataset:
    """Wrap AsyncSys0Dataset. history/target are xyz+rot6D+wrench (15D), unnormalized."""
    def __init__(self,dataset):self.dataset=dataset
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        sample=self.dataset[index]
        if sample.get('provenance',{}).get('normalized',False):raise ValueError('Convert rotations before fitting/applying normalization')
        result=dict(sample)
        for key in ['history','target']:
            value=np.asarray(sample[key])
            if value.ndim!=2 or value.shape[1]!=13:raise ValueError('Expected xyz+wxyz+wrench (13D)')
            result[key]=np.c_[pose_wxyz_to_rot6d(value[:,:7]),value[:,7:]]
        result['task']=sample['task'].replace('xyz/wxyz','xyz/rot6D_columns')
        result['tcp_order']=TCP_ORDER
        result['provenance']={**sample.get('provenance',{}),
            'representation':'tcp_relative_pose_rot6d_columns_native_wrench_v1','normalized':False}
        # reference_pose intentionally remains xyz+wxyz as frame metadata, not a model input.
        result['reference_pose_order']=['x','y','z','qw','qx','qy','qz']
        return result
