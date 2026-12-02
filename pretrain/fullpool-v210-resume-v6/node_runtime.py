"""Formal64 node-local integration. Draft until external launch admission.

One node owns eight rank process groups and32worker channels. Global ranks
never alias another node's identity. No model, data or platform API imports.
"""
import json,os,signal,stat,tempfile,time
from pathlib import Path

RAM_BASE=Path('/dev/shm')
SCRATCH_BASE=Path(os.environ["D0_TRAIN_SCRATCH_ROOT"])

def ranks_for(node):
    if type(node) is not int or not 0<=node<8:raise ValueError('node rank outside0..7')
    return tuple(range(node*8,node*8+8))

def rank_environment(base,node,local,ram,trace,scratch,master,port):
    ranks=ranks_for(node)
    if type(local) is not int or not 0<=local<8:raise ValueError('local rank outside0..7')
    if not master or type(port) is not int or not 0<port<65536:raise ValueError('rendezvous missing')
    return dict(base,RANK=str(ranks[local]),LOCAL_RANK=str(local),WORLD_SIZE='64',
        MASTER_ADDR=master,MASTER_PORT=str(port),PT_SCREEN_LANE='candidate',
        PT_FORMAL_RAM=str(ram),PT_FORMAL_TELEMETRY=str(trace),TMPDIR=str(scratch/local.__str__()))

def create_roots(node,ram_base=RAM_BASE,scratch_base=SCRATCH_BASE):
    ranks_for(node)
    if not ram_base.is_dir() or not scratch_base.is_dir():raise ValueError('original runtime bases missing')
    made=[]
    try:
        for base,prefix in ((ram_base,f'pt-ego98-shared-segments-formal64-n{node}-'),
                            (ram_base,f'pt-ego98-formal64-trace-n{node}-'),
                            (scratch_base,f'pt-compiler-owned-formal64-n{node}-')):
            made.append(Path(tempfile.mkdtemp(prefix=prefix,dir=base)))
        for local in range(8):(made[2]/str(local)).mkdir(mode=0o700)
        return tuple(made)
    except BaseException:
        # Only empty objects this invocation created, never an existing cache.
        if len(made)==3:
            for local in range(8):
                p=made[2]/str(local)
                if p.exists():p.rmdir()
        for p in reversed(made):p.rmdir()
        raise

class StackChannels:
    def __init__(self,root,node):
        self.root=Path(root);self.ranks=ranks_for(node)
        self.readers={};self.buffers={};self.requested={};self.closed=False
        s=self.root.lstat()
        if not stat.S_ISDIR(s.st_mode) or s.st_uid!=os.getuid() or s.st_mode&0o077:
            raise ValueError('private telemetry root required')
        try:
            for rank in self.ranks:
                for worker in range(4):
                    key=(rank,worker);p=self.root/f'RANK{rank}_WORKER{worker}.stack'
                    os.mkfifo(p,0o600)
                    self.readers[key]=os.open(p,os.O_RDONLY|os.O_NONBLOCK|os.O_NOFOLLOW)
                    self.buffers[key]=bytearray()
        except BaseException:
            for fd in self.readers.values():os.close(fd)
            raise

    def drain(self):
        if self.closed:raise ValueError('closed channels')
        for key,fd in self.readers.items():
            for _ in range(4):
                try:chunk=os.read(fd,4096)
                except BlockingIOError:break
                if not chunk:break
                room=16384-len(self.buffers[key]);self.buffers[key].extend(chunk[:room])

    def inspect(self,children):
        if len(children)>8:raise ValueError('node owns at most8rank groups')
        for (rank,worker) in self.readers:
            local=rank-self.ranks[0]
            if (rank,worker) in self.requested or local>=len(children):continue
            p=self.root/f'RANK{rank}_WORKER{worker}.phase'
            if not p.exists():continue
            if p.stat().st_size!=4096:raise ValueError('phase bound violated')
            try:row=json.loads(p.read_bytes())
            except json.JSONDecodeError:continue
            if row['rank']!=rank or row['worker']!=worker:raise ValueError('phase identity mismatch')
            if row['stage'] in ('draw.complete','draw.return') or time.monotonic()-row['monotonic']<60:continue
            pid=row['pid']
            try:
                if os.getpgid(pid)!=children[local].pid:raise ValueError('worker outside owned rank group')
                os.kill(pid,signal.SIGUSR1)
            except ProcessLookupError:continue
            self.requested[(rank,worker)]=row

    def close(self):
        self.drain();packets=[]
        for key,row in self.requested.items():
            packets.append(dict(rank=key[0],worker=key[1],phase=row,
                stack=self.buffers[key].decode(errors='replace'),stack_bytes=len(self.buffers[key]),
                possibly_truncated=True))
        for fd in self.readers.values():os.close(fd)
        self.closed=True
        return packets
