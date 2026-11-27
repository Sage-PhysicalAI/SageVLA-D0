"""LIBERO observed eef body→OSC grip-site axes; frozen right-local -90deg Z."""
import numpy as np
from scipy.spatial.transform import Rotation
from .adapter import ACTIVE,SCALE,rot6,matrix,condition_text
VERSION='libero98-world-goal-grip-site-axes-v2'
OBSERVED_TO_GRIP_SITE=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
def native_rotation(raw):
 raw=np.asarray(raw,dtype=np.float64)
 return Rotation.from_rotvec(raw[...,3:6].reshape(-1,3)).as_matrix().reshape(raw.shape[:-1]+(3,3))@OBSERVED_TO_GRIP_SITE

def state98(raw):
 raw=np.asarray(raw,dtype=np.float64)
 if raw.shape[-1]!=8 or not np.isfinite(raw).all():raise ValueError('native_state8_finite')
 out=np.zeros(raw.shape[:-1]+(98,));out[...,25:28]=raw[...,:3];out[...,28:34]=rot6(native_rotation(raw));out[...,66]=raw[...,6]-raw[...,7];return out

def absolute_goals(states,actions):
 states=np.asarray(states,dtype=np.float64);actions=np.asarray(actions,dtype=np.float64)
 if states.shape[-1]!=8 or actions.shape[-1]!=7 or states.shape[:-1]!=actions.shape[:-1] or not np.isfinite(actions).all():raise ValueError('native_shapes')
 scaled=np.clip(actions[...,:6],-1,1)*SCALE;delta=Rotation.from_rotvec(scaled[...,3:6].reshape(-1,3)).as_matrix().reshape(states.shape[:-1]+(3,3))
 return states[...,:3]+scaled[...,:3],delta@native_rotation(states),actions[...,6]

def targets(anchor,goal_pos,goal_rot,grip):
 anchor=np.asarray(anchor,dtype=np.float64);r=native_rotation(anchor);out=np.zeros(np.shape(goal_pos)[:-1]+(98,));out[...,25:28]=goal_pos-anchor[...,:3];out[...,28:34]=rot6(goal_rot@np.swapaxes(r,-1,-2));out[...,66]=grip;return out

def decode(action98,anchor,current,*,clip=True):
 a=np.asarray(action98,dtype=np.float64);anchor=np.asarray(anchor,dtype=np.float64);current=np.asarray(current,dtype=np.float64)
 if a.shape!=(98,) or anchor.shape!=(8,) or current.shape!=(8,) or not np.isfinite(a).all():raise ValueError('decode_shape')
 goal_r=matrix(a[28:34])@native_rotation(anchor);goal_p=anchor[:3]+a[25:28];native=np.r_[(goal_p-current[:3])/.05,Rotation.from_matrix(goal_r@native_rotation(current).T).as_rotvec()/.5,a[66]]
 return np.clip(native,-1,1) if clip else native
