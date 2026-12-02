"""Causal observations and offline future labels from RH20T 100Hz exports."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq
from resample_100hz import matrix,interpolate


def causal_history(native,cutoff_ms,query_ms,source_segment_id,first_source_row):
    ts=np.asarray(native['timestamp_ms']);sid=np.asarray(native['segment_id'])
    idx=np.flatnonzero((sid==source_segment_id)&(ts<=cutoff_ms)&(np.arange(len(ts))>=first_source_row))
    if not len(idx):raise ValueError('No causal native observations')
    pose=matrix(native,'tcp_native',7)[idx];force=matrix(native,'wrench_native_base_zeroed',6)[idx]
    p,f,left,right,alpha=interpolate(ts[idx],pose,force,query_ms,allow_tail_hold=True)
    assert np.all(ts[idx[right]]<=cutoff_ms)
    return p,f,ts[idx[left]],ts[idx[right]]


def read_window(scene,anchor_row,history=20,future=20):
    scene=Path(scene);manifest=json.loads((scene/'manifest.json').read_text())
    table=pq.read_table(scene/'arm_100hz.parquet')
    a=int(anchor_row);lo=a-history+1;hi=a+future+1
    if history<1 or future<1 or lo<0 or hi>len(table):raise ValueError('Incomplete window')
    ts=np.asarray(table['timestamp_ms']);sid=np.asarray(table['segment_id'])
    if not np.all(sid[lo:hi]==sid[a]) or not np.all(np.diff(ts[lo:hi])==10):raise ValueError('Window crosses a segment boundary')
    native=pq.read_table(Path(manifest['source_scene'])/'native.parquet')
    source_sid=int(table['source_segment_id'][a].as_py())
    first_source_row=int(table['source_left_row'][lo].as_py())
    hp,hf,left_ts,right_ts=causal_history(native,int(ts[a]),ts[lo:a+1],source_sid,first_source_row)
    if 'tcp_xyz_rot6d' in table.column_names:
        from rot6d import pose_wxyz_to_rot6d, TCP_ORDER
        hp=pose_wxyz_to_rot6d(hp)
        poses=matrix(table,'tcp_xyz_rot6d',9);tcp_order=TCP_ORDER
    else:
        poses=matrix(table,'tcp_xyz_wxyz',7);tcp_order=['x','y','z','qw','qx','qy','qz']
    forces=matrix(table,'force_torque',6)
    cameras=json.loads((scene/'cameras.json').read_text())
    image_refs={role:{'camera':serial,'raw_video':cameras['cameras'][serial]['video'],
        'raw_frame':int(table[role+'_raw_frame'][a].as_py()),
        'timestamp_ms':int(table[role+'_timestamp_ms'][a].as_py())} for role,serial in cameras['roles'].items()}
    return {'decision_timestamp_ms':int(ts[a]),'history_timestamp_ms':ts[lo:a+1],
        'future_timestamp_ms':ts[a+1:hi], 'observation_tcp':hp,'observation_force':hf,
        'action_tcp':poses[a+1:hi],'future_force':forces[a+1:hi],
        'history_source_left_timestamp_ms':left_ts,'history_source_right_timestamp_ms':right_ts,
        'future_is_interpolated':np.asarray(table['is_interpolated'])[a+1:hi],
        'images':image_refs,'tcp_order':tcp_order,
        'action_semantics':'future achieved absolute TCP poses; not recorded motor/controller commands',
        'coordinate_convention':'RH20T native base; torque reference not transformed'}
