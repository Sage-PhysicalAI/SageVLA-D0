"""Prepared numeric trajectories with original DexVerse observation/action timing."""
import json
from pathlib import Path
import h5py
import numpy as np
from adapter98 import PROFILE, Shadow98, rot6
ROBOT=PROFILE
VIDEO_OFFSETS=np.array([0,12,25,37,50])
from suite import INSTRUCTIONS

def matrices(v):
 a=v[...,:3];b=v[...,3:6];return np.stack((a,b,np.cross(a,b)),axis=-1)

class Episode:
 def __init__(self,path):
  self.path=Path(path)
  with np.load(path,allow_pickle=False) as f:
   self.meta=json.loads(str(f['metadata']));self.states=f['states'];self.targets=f['targets'];self.native_q=f['native_q'];self.commands=f['commands']
   self.state_mask=f['mask'].astype(bool);self.action_mask=self.state_mask.copy()
  self.length=len(self.states);self.starts=np.arange(self.length);self.scene=self.meta['task'];self.instruction=INSTRUCTIONS[self.scene]
  self.adapter=Shadow98(self.meta['runtime'],self.meta['urdf'])
  if self.states.shape!=(self.length,98) or not np.isfinite(self.states).all() or not np.isfinite(self.targets).all():raise ValueError('invalid_prepared_numeric')
  if not np.array_equal(self.state_mask,self.adapter.mask):raise ValueError('mask_changed')
 def summary(self):
  return {'path':str(self.path),'scene':self.scene,'eligible_starts':self.length,'episode_index':self.meta['episode_index'],'cameras':self.meta['cameras'],'fps':1/self.meta['runtime']['step_dt']}
 def read(self,index,images=True):
  start=int(index);requested=start+np.arange(50);indices=np.minimum(requested,self.length-1);pad=requested>=self.length
  actions=self.targets[indices].copy()
  for side in self.adapter.sides:
   eef=16 if side=='left' else 25
   actions[:,eef:eef+3]-=self.states[start,eef:eef+3]
   relative=matrices(actions[:,eef+3:eef+9])@matrices(self.states[start,eef+3:eef+9]).T
   actions[:,eef+3:eef+9]=rot6(relative)
  mask=np.broadcast_to(self.action_mask,(50,98)).copy();mask[pad]=False;actions[~mask]=0
  video_requested=start+VIDEO_OFFSETS;video_indices=np.minimum(video_requested,self.length-1)
  result={'observation.state':self.states[start].copy(),'action':actions,'state_mask':self.state_mask.copy(),'action_mask':mask,'action_is_pad':pad,'video_frames_is_pad':video_requested>=self.length,'task':self.instruction,'robot_type':ROBOT,'scene':self.scene,'sides':list(self.adapter.sides),'camera_names':self.meta['cameras'],'native_q':self.native_q[start].copy()}
  if images:
   with h5py.File(self.meta['h5'],'r') as f:
    group=f[self.meta['group']+'/obs/rgb'];result['images']=[group[k][start][...,:3] for k in self.meta['cameras']]
    result['video']=[group[self.meta['cameras'][0]][int(i)][...,:3] for i in video_indices]
   for im in result['images']+result['video']:
    if im.dtype!=np.uint8 or im.ndim!=3 or im.shape[-1]!=3:raise ValueError('real_uint8_RGB_required')
  return result

def statistics(episodes):
 result={}
 for key in ('observation.state','action'):
  count=np.zeros(98,np.int64);mean=np.zeros(98,np.float64);m2=np.zeros(98,np.float64)
  def add(x,mask):
   nonlocal count,mean,m2
   for slot in np.flatnonzero(mask.any(0)):
    v=x[mask[:,slot],slot].astype(np.float64);n=len(v)
    if not n:continue
    avg=v.mean();delta=avg-mean[slot];total=count[slot]+n
    m2[slot]+=np.square(v-avg).sum()+delta*delta*count[slot]*n/total
    mean[slot]+=delta*n/total;count[slot]=total
  for ep in episodes:
   if key=='observation.state':add(ep.states,np.broadcast_to(ep.state_mask,ep.states.shape))
   else:
    for begin in range(0,ep.length,128):
     samples=[ep.read(i,images=False) for i in range(begin,min(begin+128,ep.length))]
     add(np.concatenate([s['action'] for s in samples]),np.concatenate([s['action_mask'] for s in samples]))
  std=np.sqrt(np.divide(m2,count,out=np.zeros(98),where=count>0))
  result[key]={'mean':mean.tolist(),'std':std.tolist(),'count':count.tolist()}
 return {ROBOT:result}
