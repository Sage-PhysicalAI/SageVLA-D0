"""Column-based rotation 6D: [R00,R10,R20,R01,R11,R21], column-vector rotations."""
import numpy as np
from scipy.spatial.transform import Rotation

TCP_ORDER=['x','y','z','r00','r10','r20','r01','r11','r21']
LAYOUT='first_two_columns_concatenated: R00,R10,R20,R01,R11,R21'


def pose_wxyz_to_rot6d(pose):
    pose=np.asarray(pose,dtype=np.float64)
    if pose.ndim!=2 or pose.shape[1]!=7 or not np.isfinite(pose).all():
        raise ValueError('Expected finite (N,7) xyz+wxyz poses')
    if not len(pose):return np.empty((0,9),np.float64)
    q=pose[:,3:];norm=np.linalg.norm(q,axis=1)
    if np.any(norm<1e-8):raise ValueError('Invalid quaternion')
    q=q/norm[:,None]
    r=Rotation.from_quat(q[:,[1,2,3,0]]).as_matrix()
    return np.concatenate([pose[:,:3],r[:,:,0],r[:,:,1]],axis=1)


def rot6d_to_matrix(rotation):
    d=np.asarray(rotation,dtype=np.float64)
    if d.ndim!=2 or d.shape[1]!=6 or not np.isfinite(d).all():
        raise ValueError('Expected finite (N,6) column-based rotations')
    a,b=d[:,:3],d[:,3:];n=np.linalg.norm(a,axis=1)
    if np.any(n<1e-8):raise ValueError('Degenerate first rotation column')
    x=a/n[:,None];y=b-np.sum(x*b,axis=1)[:,None]*x;n=np.linalg.norm(y,axis=1)
    if np.any(n<1e-8):raise ValueError('Collinear rotation columns')
    y/=n[:,None];z=np.cross(x,y)
    return np.stack([x,y,z],axis=2)
