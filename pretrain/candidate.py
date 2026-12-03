"""Independent prototype only: packed reads, routing state and VQA98 masks.

No production imports, source traversal, checkpoint loading, or training hooks.
"""
from lerobot.datasets.pretraining_layout import identifier
from collections import deque
import copy
import os
from pathlib import Path, PurePosixPath
import random
import sqlite3

def safe_key(key):
    if not isinstance(key,str) or not key or '\\' in key or '\x00' in key:
        raise ValueError('invalid object key')
    p=PurePosixPath(key)
    if p.is_absolute() or any(x in ('','.', '..') for x in key.split('/')):
        raise ValueError('noncanonical or escaping key')
    return key

class PackedReader:
    """Read exact original bytes from immutable pack offsets; never extract."""
    def __init__(self, root):
        self.root=Path(root).resolve(strict=True)
        self.db=sqlite3.connect((self.root/'index.sqlite').as_uri()+'?mode=ro',uri=True)
    def read(self,key,max_bytes=16*2**20):
        safe_key(key)
        row=self.db.execute('SELECT pack,offset,length FROM objects WHERE key=?',(key,)).fetchone()
        if row is None: raise KeyError(key)
        pack,offset,length=row
        if not isinstance(pack,str) or '/' in pack or not pack.endswith('.pack') or pack.startswith('.'):
            raise ValueError('invalid pack identity')
        if type(offset) is not int or type(length) is not int or offset<0 or not 0<length<=max_bytes:
            raise ValueError('invalid read extent')
        fd=os.open(self.root/pack,os.O_RDONLY|os.O_NOFOLLOW)
        try:
            if offset+length>os.fstat(fd).st_size: raise ValueError('pack extent outside file')
            pieces=[];remaining=length;at=offset
            while remaining:
                part=os.pread(fd,min(remaining,2**20),at)
                if not part: raise ValueError('short pack read')
                pieces.append(part);remaining-=len(part);at+=len(part)
            return b''.join(pieces)
        finally: os.close(fd)
    def close(self): self.db.close()

class MixedRoute:
    """15% Bernoulli route with atomic global-batch consumption.

Trajectory cursor identifies the next unchanged old-stream draw. M1 ordinal is
NOT a dataset row/seed: its production resolver remains separately gated.
"""
    def __init__(self,trajectory_cursor,route_seed,*,gbs=256,prefetch_batches=9):
        if gbs!=256 or type(trajectory_cursor) is not int or trajectory_cursor<0:
            raise ValueError('frozen GBS or cursor')
        if not 1<=prefetch_batches<=9: raise ValueError('prefetch bound')
        self.gbs=gbs;self.limit=prefetch_batches
        r=random.Random(route_seed)
        self.consumed=dict(version=identifier("vision-language-mixture"),gbs=256,vqa_numerator=15,denominator=100,
            mixed_count=0,trajectory_cursor=trajectory_cursor,m1_ordinal=0,rng=r.getstate())
        self.issued=copy.deepcopy(self.consumed);self.pending=deque()
    def issue(self):
        if len(self.pending)>=self.limit: raise ValueError('prefetch bound exceeded')
        s=copy.deepcopy(self.issued);r=random.Random(0);r.setstate(s['rng']);rows=[]
        for _ in range(self.gbs):
            m1=r.randrange(100)<15
            if m1:
                rows.append(('m1',s['m1_ordinal']));s['m1_ordinal']+=1
            else:
                rows.append(('trajectory',s['trajectory_cursor']));s['trajectory_cursor']+=1
            s['mixed_count']+=1
        s['rng']=r.getstate();batch_id=s['mixed_count']//self.gbs
        self.pending.append((batch_id,s));self.issued=s
        return batch_id,tuple(rows)
    def commit(self,batch_id):
        if not self.pending or self.pending[0][0]!=batch_id:
            raise ValueError('out-of-order/double batch commit')
        _,s=self.pending.popleft();self.consumed=copy.deepcopy(s)
    def snapshot(self): return copy.deepcopy(self.consumed)
    @classmethod
    def restore(cls,snapshot):
        s=copy.deepcopy(snapshot)
        if s.get('version')!=identifier("vision-language-mixture") or (s.get('gbs'),s.get('vqa_numerator'),s.get('denominator'))!=(256,15,100):
            raise ValueError('foreign routing state')
        for key in ('mixed_count','trajectory_cursor','m1_ordinal'):
            if type(s.get(key)) is not int or s[key]<0: raise ValueError('invalid cursor')
        if s['mixed_count']%256 or s['m1_ordinal']>s['mixed_count']:
            raise ValueError('non-boundary state')
        # JSON decoding turns RNG tuples into lists; this is state restoration,
        # not seed-based reconstruction of earlier draws.
        def tuples(v): return tuple(tuples(x) for x in v) if isinstance(v,(tuple,list)) else v
        s['rng']=tuples(s['rng'])
        r=random.Random(0);r.setstate(s['rng'])
        obj=cls(s['trajectory_cursor'],0)
        obj.consumed=s;obj.issued=copy.deepcopy(s)
        return obj

def vqa98_placeholders(batch_size):
    """New VQA inputs only, not a workaround for invalid trajectory samples."""
    import torch
    if type(batch_size) is not int or not 1<=batch_size<=8: raise ValueError('batch bound')
    return {'observation.state':torch.zeros(batch_size,98),
        'action':torch.zeros(batch_size,50,98),
        'state_mask':torch.zeros(batch_size,98,dtype=torch.bool),
        'action_mask':torch.zeros(batch_size,50,98,dtype=torch.bool),
        'vqa_type':torch.ones(batch_size,dtype=torch.long),
        'video_supervision_mask':torch.zeros(batch_size,dtype=torch.bool)}

def action_loss_full_batch(raw,mask,vqa_type):
    """Candidate per-item mean, VQA zero, then whole-batch mean.

Identical to existing full-batch mean when every item has trajectory targets.
Global averaging works with fixed equal local batch sizes and uneven VQA counts.
"""
    import torch
    if raw.ndim!=3 or raw.shape[1:]!=(50,98) or mask.shape!=raw.shape or mask.dtype!=torch.bool:
        raise ValueError('98D loss/mask shape')
    if vqa_type.shape!=(raw.shape[0],) or not ((vqa_type==0)|(vqa_type==1)|(vqa_type==2)).all():
        raise ValueError('task type')
    trajectory=vqa_type!=1
    if mask[~trajectory].any() or (mask.sum((1,2))[trajectory]==0).any():
        raise ValueError('invalid task-specific supervision')
    if not torch.isfinite(raw).all(): raise ValueError('nonfinite raw loss')
    sums=torch.where(mask,raw,0).sum((1,2))
    return (sums/mask.sum((1,2)).clamp_min(1)).mean()
