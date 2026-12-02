"""Disjoint scene shards, reusing the exact running cleaning policy and verified outputs."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import argparse
import fcntl
import json
import time
import clean


def shard_items(items, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError('Invalid shard index')
    return items[shard::shards]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True);p.add_argument('--campaign',required=True)
    p.add_argument('--shard',type=int,required=True);p.add_argument('--shards',type=int,default=4)
    p.add_argument('--workers',type=int,default=8)
    args=p.parse_args()
    root=Path(args.output)
    policy=json.loads((root/'policy.json').read_text())
    code_hash=clean.digest(clean.__file__)
    if code_hash != policy['code_sha256'] or not policy['require_three_views'] or not policy['decode_selected']:
        raise ValueError('Code/policy mismatch; refusing to mix different cleaning runs')
    items=json.loads((root/'inventory.json').read_text())
    chosen=shard_items(items,args.shard,args.shards)
    control=root/'parallel'/args.campaign;control.mkdir(parents=True,exist_ok=True)
    with (control/f'shard-{args.shard}.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        completed=0;counts=Counter();started=time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(clean.process_scene,item,str(root),policy['gap_ms'],True,code_hash,True):item for item in chosen}
            for future in as_completed(futures):
                result=future.result();completed+=1;counts[result['status']]+=1
                clean.write_json(control/f'progress-{args.shard}.json',{
                    'shard':args.shard,'shards':args.shards,'completed':completed,'total':len(chosen),
                    'status_counts':dict(counts),'started_at':started,'updated_at':time.time()})
                if completed%50==0 or completed==len(chosen):
                    print(f'shard {args.shard}: {completed}/{len(chosen)} {dict(counts)}',flush=True)
        clean.write_json(control/f'done-{args.shard}.json',{'code_sha256':code_hash,'completed':completed})
    if all((control/f'done-{s}.json').exists() for s in range(args.shards)):
        with (control/'aggregate.lock').open('w') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:return
            results=[]
            for item in items:
                result=json.loads((root/'scenes'/item['id']/'manifest.json').read_text())
                if result['code_sha256']!=code_hash or not result['require_three_views']:
                    raise ValueError('Manifest code/policy mismatch')
                results.append(result)
            summary=clean.aggregate(results,root)
            clean.write_json(root/'progress.json',{'completed':len(results),'total':len(items),
                'status_counts':dict(Counter(r['status'] for r in results)),'parallel_campaign':args.campaign,'finished':True})
            print('All shards complete:',json.dumps(summary['totals']),flush=True)

if __name__=='__main__':main()
