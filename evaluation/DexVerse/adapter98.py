"""Floating Shadow -> state98/action98: robot-base EEF delta and absolute FAAS.

All source q/action positions are physical units. Runtime action terms supply
exact scale/offset and ordering. URDF wrist FK avoids treating virtual joints
as real arm joints. This module never calculates provenance hashes.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

PROFILE='floating_shadow_faas_v1'
FINGER_SLOTS={
 'FFJ1':9,'FFJ2':8,'FFJ3':6,'FFJ4':7,
 'MFJ1':14,'MFJ2':13,'MFJ3':11,'MFJ4':12,
 'RFJ1':19,'RFJ2':18,'RFJ3':16,'RFJ4':17,
 'LFJ1':24,'LFJ2':23,'LFJ3':21,'LFJ4':22,'LFJ5':20,
 'THJ1':4,'THJ2':2,'THJ3':3,'THJ4':0,'THJ5':1,
}

def rot6(matrix):
 # Existing Ego98 uses the first two columns, in column-major pair order.
 return np.asarray(matrix)[...,:,:2].swapaxes(-1,-2).reshape(*np.shape(matrix)[:-2],6)

def matrix6(vector):
 v=np.asarray(vector,dtype=np.float64).reshape(2,3)
 if not np.isfinite(v).all():raise ValueError('nonfinite_rotation')
 n=np.linalg.norm(v[0]);a=v[0]/max(n,1e-12);b=v[1]-np.dot(a,v[1])*a;m=np.linalg.norm(b)
 if n<1e-8 or m<1e-8:raise ValueError('degenerate_rotation6d')
 b/=m;return np.stack((a,b,np.cross(a,b)),axis=1)

def transform(xyz=(0,0,0),rpy=(0,0,0)):
 t=np.eye(4);t[:3,:3]=Rotation.from_euler('xyz',rpy).as_matrix();t[:3,3]=xyz;return t

def vector(element,key,default='0 0 0'):
 return np.array([float(v) for v in (element.get(key,default) if element is not None else default).split()])

class WristChain:
 def __init__(self,urdf,palm,prefix="",mount=(0,0,0)):
  root=ET.parse(urdf).getroot();by_child={j.find('child').get('link'):j for j in root.findall('joint')}
  chain=[];link=palm;seen=set()
  while link in by_child:
   if link in seen:raise ValueError('cyclic_urdf')
   seen.add(link);j=by_child[link];chain.append(j);link=j.find('parent').get('link')
  self.root=link;self.chain=[];self.names=[];self.mount=transform(mount)
  for j in reversed(chain):
   typ=j.get('type');name=prefix+j.get('name');origin=j.find('origin');axis=vector(j.find('axis'),'xyz','1 0 0')
   if typ not in ('fixed','prismatic','revolute','continuous'):raise ValueError('unsupported_wrist_joint')
   if typ!='fixed':self.names.append(name)
   self.chain.append((name,typ,transform(vector(origin,'xyz'),vector(origin,'rpy')),axis))
  if len(self.names)!=6 or not all('translation_joint' in n or 'rotation_joint' in n for n in self.names):
   raise ValueError('expected_six_virtual_wrist_joints:'+repr(self.names))
 def fk(self,q):
  t=self.mount.copy()
  for name,typ,origin,axis in self.chain:
   t=t@origin
   if typ=='fixed':continue
   v=np.eye(4)
   if typ=='prismatic':v[:3,3]=axis*q[name]
   else:v[:3,:3]=Rotation.from_rotvec(axis*q[name]).as_matrix()
   t=t@v
  return t
 def inverse(self,target,initial,limits,strict=False):
  low=np.array([limits[n][0] for n in self.names]);high=np.array([limits[n][1] for n in self.names])
  x=np.clip([initial[n] for n in self.names],low+1e-8,high-1e-8)
  def residual(v):
   t=self.fk(dict(zip(self.names,v)))
   return np.r_[t[:3,3]-target[:3,3],Rotation.from_matrix(target[:3,:3]@t[:3,:3].T).as_rotvec()]
  sol=least_squares(residual,x,bounds=(low,high),max_nfev=45,ftol=1e-9,xtol=1e-9,gtol=1e-9)
  error=float(np.linalg.norm(residual(sol.x)))
  if strict and error>1e-5:raise ValueError('wrist_inverse_residual:'+str(error))
  return dict(zip(self.names,sol.x)),error

class Shadow98:
 def __init__(self,contract,urdf):
  self.contract=contract;self.names=tuple(contract['joint_names']);self.index={n:i for i,n in enumerate(self.names)}
  if len(self.names)!=len(self.index):raise ValueError('duplicate_joint_names')
  typ=contract['robot_type']
  if typ=='floating_shadow_bimanual':self.sides={'left':'lh_','right':'rh_'}
  elif typ=='floating_shadow_right':self.sides={'right':''}
  elif typ=='floating_shadow_left':self.sides={'left':''}
  else:raise ValueError('unqualified_robot:'+typ)
  self.action_names=[];self.scale=[];self.offset=[]
  for term in contract['terms']:
   if term.get('action_type','JointPositionAction')!='JointPositionAction' or term.get('clip') is not None:raise ValueError('unsupported_native_action_processing')
   self.action_names+=term['joint_names'];self.scale+=term['scale'];self.offset+=term['offset']
  if len(set(self.action_names))!=len(self.action_names):raise ValueError('duplicate_action_names')
  self.scale=np.asarray(self.scale);self.offset=np.asarray(self.offset)
  if (self.scale==0).any():raise ValueError('zero_action_scale')
  self.limits=dict(zip(self.names,np.asarray(contract['joint_limits'],dtype=np.float64)))
  self.chains={s:WristChain(Path(urdf)/'retarget'/('floating_shadow_'+s+'.urdf'),'palm',p, (0,0.3 if s=='left' else -0.3,0) if len(self.sides)==2 else (0,0,0)) for s,p in self.sides.items()}
  self.mask=np.zeros(98,bool);expected=set()
  for side,prefix in self.sides.items():
   eef,hand=(16,34) if side=='left' else (25,66)
   self.mask[eef:eef+9]=True
   for name,slot in FINGER_SLOTS.items():
    full=prefix+name
    if full not in self.index:raise ValueError('missing_shadow_finger:'+full)
    self.mask[hand+slot]=True;expected.add(full)
   expected.update(self.chains[side].names)
  if expected!=set(self.action_names):raise ValueError('runtime_action_schema_differs_from_URDF_profile')
 def qdict(self,q):
  q=np.asarray(q,dtype=np.float64)
  if q.shape!=(len(self.names),) or not np.isfinite(q).all():raise ValueError('invalid_q')
  return dict(zip(self.names,q))
 def pack_state(self,q):
  q=self.qdict(q);out=np.zeros(98,np.float32)
  for side,prefix in self.sides.items():
   eef,hand=(16,34) if side=='left' else (25,66);t=self.chains[side].fk(q)
   out[eef:eef+3]=t[:3,3];out[eef+3:eef+9]=rot6(t[:3,:3])
   for name,slot in FINGER_SLOTS.items():out[hand+slot]=q[prefix+name]
  return out
 def target_q(self,command,q):
  command=np.asarray(command,dtype=np.float64)
  if command.shape!=(len(self.action_names),) or not np.isfinite(command).all():raise ValueError('invalid_command')
  target=self.qdict(q);target.update(zip(self.action_names,command*self.scale+self.offset));return target
 def pack_action(self,command,q):
  current=self.qdict(q);target=self.target_q(command,q);out=np.zeros(98,np.float32)
  for side,prefix in self.sides.items():
   eef,hand=(16,34) if side=='left' else (25,66);a=self.chains[side].fk(current);b=self.chains[side].fk(target)
   out[eef:eef+3]=b[:3,3]-a[:3,3];out[eef+3:eef+9]=rot6(b[:3,:3]@a[:3,:3].T)
   for name,slot in FINGER_SLOTS.items():out[hand+slot]=target[prefix+name]
  return out
 def unpack_action(self,action,q,strict=False):
  action=np.asarray(action,dtype=np.float64)
  if action.shape!=(98,) or not np.isfinite(action).all():raise ValueError('invalid_action98')
  current=self.qdict(q);target=dict(current);errors=[]
  for side,prefix in self.sides.items():
   eef,hand=(16,34) if side=='left' else (25,66);a=self.chains[side].fk(current);b=np.eye(4)
   b[:3,3]=a[:3,3]+action[eef:eef+3];b[:3,:3]=matrix6(action[eef+3:eef+9])@a[:3,:3]
   wrist,error=self.chains[side].inverse(b,current,self.limits,strict);target.update(wrist);errors.append(error)
   for name,slot in FINGER_SLOTS.items():
    key=prefix+name;target[key]=float(action[hand+slot])  # Native PD position targets are not joint-limit clipped.
  native=(np.array([target[n] for n in self.action_names])-self.offset)/self.scale
  return native.astype(np.float32),max(errors)
