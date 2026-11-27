"""LIBERO OSC_POSE to fixed98; physical goals anchored at observation t."""
import numpy as np
from scipy.spatial.transform import Rotation
ACTIVE=np.array(list(range(25,34))+[66])
SCALE=np.array([.05,.05,.05,.5,.5,.5],dtype=np.float64)
VERSION='libero98-world-goal-rot6d-parallel-aperture-v1'
def rot6(r):return np.concatenate((r[..., :,0],r[..., :,1]),axis=-1)
def matrix(v):
 v=np.asarray(v,dtype=np.float64);x=v[...,:3];x=x/np.linalg.norm(x,axis=-1,keepdims=True);y=v[...,3:6]-(x*v[...,3:6]).sum(-1,keepdims=True)*x;y=y/np.linalg.norm(y,axis=-1,keepdims=True);r=np.stack((x,y,np.cross(x,y)),axis=-1)
 if not np.isfinite(r).all():raise ValueError('degenerate_rot6d')
 return r
def state98(raw):
 raw=np.asarray(raw,dtype=np.float64)
 if raw.shape[-1]!=8 or not np.isfinite(raw).all():raise ValueError('native_state8_finite')
 out=np.zeros(raw.shape[:-1]+(98,));out[...,25:28]=raw[...,:3];out[...,28:34]=rot6(Rotation.from_rotvec(raw[...,3:6].reshape(-1,3)).as_matrix().reshape(raw.shape[:-1]+(3,3)));out[...,66]=raw[...,6]-raw[...,7]
 return out

def absolute_goals(states,actions):
 states=np.asarray(states,dtype=np.float64);actions=np.asarray(actions,dtype=np.float64)
 if states.shape[-1]!=8 or actions.shape[-1]!=7 or states.shape[:-1]!=actions.shape[:-1] or not np.isfinite(actions).all():raise ValueError('native_shapes')
 scaled=np.clip(actions[...,:6],-1,1)*SCALE
 current=Rotation.from_rotvec(states[...,3:6].reshape(-1,3)).as_matrix().reshape(states.shape[:-1]+(3,3));delta=Rotation.from_rotvec(scaled[...,3:6].reshape(-1,3)).as_matrix().reshape(states.shape[:-1]+(3,3))
 return states[...,:3]+scaled[...,:3],delta@current,actions[...,6]
def targets(anchor,goal_pos,goal_rot,grip):
 anchor=np.asarray(anchor,dtype=np.float64);r=Rotation.from_rotvec(anchor[...,3:6].reshape(-1,3)).as_matrix().reshape(anchor.shape[:-1]+(3,3))
 out=np.zeros(np.shape(goal_pos)[:-1]+(98,));out[...,25:28]=goal_pos-anchor[...,:3];out[...,28:34]=rot6(goal_rot@np.swapaxes(r,-1,-2));out[...,66]=grip
 return out

def decode(action98,anchor,current,*,clip=True):
 a=np.asarray(action98,dtype=np.float64);anchor=np.asarray(anchor,dtype=np.float64);current=np.asarray(current,dtype=np.float64)
 if a.shape!=(98,) or anchor.shape!=(8,) or current.shape!=(8,) or not np.isfinite(a).all():raise ValueError('decode_shape')
 r0=Rotation.from_rotvec(anchor[3:6]).as_matrix();rn=Rotation.from_rotvec(current[3:6]).as_matrix();goal_r=matrix(a[28:34])@r0;goal_p=anchor[:3]+a[25:28]
 native=np.r_[(goal_p-current[:3])/.05,Rotation.from_matrix(goal_r@rn.T).as_rotvec()/.5,a[66]]
 return np.clip(native,-1,1) if clip else native

def condition_text(robot_type,camera_count):
 if robot_type not in ['libero_spatial','libero_object','libero_goal','libero_10'] or camera_count!=2:raise ValueError('libero_suite_camera_contract')
 return 'Output: eef_faas; Requested blocks: eef_right,faas_right; Embodiment: articulated_robot; Joint schema: none; Hands: left=none,right=parallel_gripper; Joint action: none; Joint units: none; EEF action: relative_pose; EEF frame: simulator_world_delta; EEF point: grip_site; Rotation: rot6d; Hand state: parallel_gripper_aperture_m; Hand action: signed_gripper_command; Observed cameras: 2'
