"""Independent packed M1 record reader; no production loader integration.

Decoder and the original conversation converter are injected explicitly. This
module never invents prompts, resolves arbitrary filesystem roots, or rescans
JSONL in each worker. The immutable records table must be built during import.
"""
import json
import os
from pathlib import Path
import sqlite3
from candidate import safe_key,vqa98_placeholders

class PackedRecords:
    def __init__(self,root,root_map):
        self.root=Path(root).resolve(strict=True)
        self.root_map={safe_key(k):safe_key(v) for k,v in root_map.items()}
        self.pid=None;self.db=None
    def connection(self):
        if self.pid!=os.getpid():
            self.close()
            self.db=sqlite3.connect((self.root/'index.sqlite').as_uri()+'?mode=ro',uri=True)
            self.pid=os.getpid()
        return self.db
    def close(self):
        if self.db is not None:self.db.close()
        self.db=None;self.pid=None
    def __getstate__(self):
        state=self.__dict__.copy();state.update(db=None,pid=None);return state
    def fragment(self,key,start,length,limit=2**20):
        safe_key(key)
        if type(start) is not int or type(length) is not int or start<0 or not 0<length<=limit:
            raise ValueError('fragment bound')
        row=self.connection().execute('SELECT pack,offset,length FROM objects WHERE key=?',(key,)).fetchone()
        if row is None:raise KeyError(key)
        pack,base,size=row
        if not isinstance(pack,str) or '/' in pack or '\\' in pack or pack.startswith('.') or not pack.endswith('.pack'):
            raise ValueError('pack name')
        if type(base) is not int or type(size) is not int or base<0 or start+length>size:
            raise ValueError('object extent')
        fd=os.open(self.root/pack,os.O_RDONLY|os.O_NOFOLLOW)
        try:
            if base+size>os.fstat(fd).st_size:raise ValueError('pack extent')
            out=[];remaining=length;offset=base+start
            while remaining:
                part=os.pread(fd,min(remaining,2**20),offset)
                if not part:raise ValueError('short read')
                out.append(part);offset+=len(part);remaining-=len(part)
            return b''.join(out)
        finally:os.close(fd)
    def record(self,manifest,row_id):
        safe_key(manifest)
        if type(row_id) is not int or row_id<0:raise ValueError('row id')
        row=self.connection().execute('SELECT offset,length FROM records WHERE manifest=? AND row_id=?',(manifest,row_id)).fetchone()
        if row is None:raise IndexError(row_id)
        record=json.loads(self.fragment(manifest,*row))
        if not isinstance(record,dict):raise ValueError('record object')
        return record
    def image_keys(self,record):
        root=record.get('data_path')
        if root not in self.root_map:raise ValueError('unmapped data_path; no filesystem fallback')
        paths=record.get('image');paths=paths if isinstance(paths,list) else [paths]
        if not paths or any(not isinstance(p,str) for p in paths):raise ValueError('image paths')
        return [safe_key(self.root_map[root]+'/'+safe_key(p)) for p in paths]
    def sample98(self,manifest,row_id,*,decode_image,convert_conversation):
        import torch
        record=self.record(manifest,row_id);keys=self.image_keys(record)
        conversations=record.get('conversations')
        if not isinstance(conversations,list) or not conversations:raise ValueError('missing conversations')
        sample={k:v[0] for k,v in vqa98_placeholders(1).items()}
        for i,key in enumerate(keys):
            row=self.connection().execute('SELECT length FROM objects WHERE key=?',(key,)).fetchone()
            if row is None:raise KeyError(key)
            sample['observation.images.image'+str(i)]=decode_image(self.fragment(key,0,row[0],16*2**20))
            sample['mask'+str(i)]=torch.tensor(True)
        sample['conversation']=convert_conversation(conversations)
        # data_path/meta_data/source/QC never become model condition text here.
        sample['robot_type']='vqa'
        return sample
