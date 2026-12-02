"""RH20T 100Hz labels with explicit xyz+wxyz, provenance, and causal camera alignment."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import argparse,json,traceback
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from clean import digest,write_json,write_table

ROLES=('eye_in_hand','cam_1','cam_2')
POSE_ORDER=['x','y','z','qw','qx','qy','qz']


def matrix(table,name,width):
    a=table[name].combine_chunks()
    if pa.types.is_fixed_size_list(a.type):return a.values.to_numpy().reshape(-1,width)
    return np.asarray(a.to_pylist(),float).reshape(-1,width)


def interpolate(ts,pose,force,query,allow_tail_hold=False):
    ts=np.asarray(ts,np.int64);query=np.asarray(query,np.int64)
    if not len(ts) or np.any(np.diff(ts)<=0):raise ValueError('Nonincreasing/empty source')
    if np.any(query<ts[0]) or (not allow_tail_hold and np.any(query>ts[-1])):
        raise ValueError('Query outside source interval')
    if allow_tail_hold and np.any(query>ts[-1]+30):raise ValueError('Causal observation too old')
    right=np.searchsorted(ts,query,side='left').clip(0,len(ts)-1)
    exact=ts[right]==query
    left=np.where(exact,right,np.maximum(0,right-1))
    if allow_tail_hold:left=np.where(query>ts[-1],right,left)
    dt=ts[right]-ts[left]
    alpha=np.divide(query-ts[left],dt,out=np.zeros(len(query),float),where=dt>0)
    q=pose[:,3:].copy();norm=np.linalg.norm(q,axis=1)
    if np.any(~np.isfinite(norm)|(norm<1e-8)):raise ValueError('Invalid quaternion')
    q/=norm[:,None]
    q0,q1=q[left],q[right].copy();dot=np.sum(q0*q1,axis=1)
    q1[dot<0]*=-1;dot=np.clip(np.abs(dot),0,1)
    theta=np.arccos(dot);sin=np.sin(theta);near=dot>.9995
    w0=np.divide(np.sin((1-alpha)*theta),sin,out=1-alpha.copy(),where=~near)
    w1=np.divide(np.sin(alpha*theta),sin,out=alpha.copy(),where=~near)
    quat=w0[:,None]*q0+w1[:,None]*q1;quat/=np.linalg.norm(quat,axis=1)[:,None]
    # Canonical sign makes q and -q numerically consistent across independent windows.
    quat*=np.where(quat[:,:1]<0,-1.,1.)
    xyz=pose[left,:3]*(1-alpha[:,None])+pose[right,:3]*alpha[:,None]
    wrench=force[left]*(1-alpha[:,None])+force[right]*alpha[:,None]
    return np.c_[xyz,quat],wrench,left,right,alpha


def grids(ts,source_ids,valid):
    """10ms grids anchored at each valid native subsegment start, no gap bridging."""
    keep=np.flatnonzero(valid)
    if not len(keep):return np.array([],np.int64),np.array([],np.int64),[]
    breaks=np.r_[True,(np.diff(keep)>1)|(np.diff(source_ids[keep])!=0)|(np.diff(ts[keep])>30)|(np.diff(ts[keep])<=0)]
    starts=np.flatnonzero(breaks);ends=np.r_[starts[1:],len(keep)]
    times=[];groups=[];ranges=[]
    for sid,(a,b) in enumerate(zip(starts,ends)):
        lo,hi=int(keep[a]),int(keep[b-1])+1
        grid=np.arange(ts[lo],ts[hi-1]+1,10,dtype=np.int64)
        times.append(grid);groups.append(np.full(len(grid),sid,np.int64));ranges.append((lo,hi))
    return np.concatenate(times),np.concatenate(groups),ranges


def align_images(source_scene,query):
    cols={};good=np.ones(len(query),bool);stamps=[]
    for role in ROLES:
        p=source_scene/f'{role}_frames.parquet'
        if not p.exists():raise ValueError('Missing required camera frame table: '+role)
        frame=pq.read_table(p);ts=np.asarray(frame['timestamp_ms']);ok=np.asarray(frame['decoded_nonblack'])
        if not len(ts) or np.any(np.diff(ts)<=0):raise ValueError('Invalid camera time axis')
        j=np.searchsorted(ts,query,side='right')-1;safe=j.clip(0,len(ts)-1);stamp=ts[safe]
        age=query-stamp;good&=(j>=0)&(age>=0)&(age<=150)&ok[safe];stamps.append(stamp)
        cols[role+'_raw_frame']=j;cols[role+'_timestamp_ms']=stamp;cols[role+'_age_ms']=age
    skew=np.ptp(stamps,axis=0);good&=skew<=100
    cols['inter_camera_skew_ms']=skew
    return good,cols


def build_table(native,source_scene):
    ts=np.asarray(native['timestamp_ms']);old_sid=np.asarray(native['segment_id'])
    pose=matrix(native,'tcp_native',7);force=matrix(native,'wrench_native_base_zeroed',6)
    norm=np.linalg.norm(pose[:,3:],axis=1)
    valid=np.isfinite(pose).all(axis=1)&np.isfinite(force).all(axis=1)&np.isfinite(norm)&(norm>=1e-8)
    query,groups,ranges=grids(ts,old_sid,valid)
    # Interpolate all pairs in one vectorized call per scene, after retaining boundaries.
    if len(query):
        # A globally nonmonotonic scene is legal across segments: pair search is segment-local.
        left=np.empty(len(query),np.int64);right=left.copy()
        offsets=np.r_[0,np.flatnonzero(np.diff(groups))+1,len(query)]
        for sid,(lo,hi) in enumerate(ranges):
            a,b=offsets[sid:sid+2];r=np.searchsorted(ts[lo:hi],query[a:b],side='left')+lo
            right[a:b]=r;left[a:b]=np.where(ts[r]==query[a:b],r,np.maximum(lo,r-1))
        dt=ts[right]-ts[left];alpha=np.divide(query-ts[left],dt,out=np.zeros(len(query)),where=dt>0)
        # Pair-local SLERP, supports duplicate/reversed times between different segments.
        q0=pose[left,3:]/norm[left,None];q1=pose[right,3:]/norm[right,None]
        dot=np.sum(q0*q1,axis=1);q1[dot<0]*=-1;dot=np.clip(np.abs(dot),0,1)
        theta=np.arccos(dot);sn=np.sin(theta);near=dot>.9995
        w0=np.divide(np.sin((1-alpha)*theta),sn,out=1-alpha.copy(),where=~near)
        w1=np.divide(np.sin(alpha*theta),sn,out=alpha.copy(),where=~near)
        q=w0[:,None]*q0+w1[:,None]*q1;q/=np.linalg.norm(q,axis=1)[:,None];q*=np.where(q[:,:1]<0,-1.,1.)
        tcp=np.c_[pose[left,:3]*(1-alpha[:,None])+pose[right,:3]*alpha[:,None],q]
        ft=force[left]*(1-alpha[:,None])+force[right]*alpha[:,None]
        camera_ok,cameras=align_images(source_scene,query)
    else:
        left=right=np.array([],np.int64);alpha=np.array([],float);tcp=np.empty((0,7));ft=np.empty((0,6));camera_ok=np.array([],bool)
        cameras={key:np.array([],np.int64) for role in ROLES for key in [role+'_raw_frame',role+'_timestamp_ms',role+'_age_ms']}
        cameras['inter_camera_skew_ms']=np.array([],np.int64)
    chosen=np.flatnonzero(camera_ok)
    ids=np.zeros(len(chosen),np.int64)
    if len(chosen)>1:ids[1:]=np.cumsum((np.diff(chosen)>1)|(np.diff(groups[chosen])!=0))
    source_records=np.asarray(native['source_record'])
    cols={'timestamp_ms':pa.array(query[chosen]),'segment_id':pa.array(ids),
          'source_segment_id':pa.array(old_sid[left[chosen]]),
          'tcp_xyz_wxyz':pa.FixedSizeListArray.from_arrays(pa.array(tcp[chosen].reshape(-1)),7),
          'force_torque':pa.FixedSizeListArray.from_arrays(pa.array(ft[chosen].reshape(-1)),6),
          'source_left_row':pa.array(left[chosen]),'source_right_row':pa.array(right[chosen]),
          'source_left_record':pa.array(source_records[left[chosen]]),'source_right_record':pa.array(source_records[right[chosen]]),
          'source_left_timestamp_ms':pa.array(ts[left[chosen]]),'source_right_timestamp_ms':pa.array(ts[right[chosen]]),
          'interpolation_alpha':pa.array(alpha[chosen]),'is_interpolated':pa.array(left[chosen]!=right[chosen])}
    cols.update({k:pa.array(v[chosen]) for k,v in cameras.items()})
    table=pa.table(cols);segments=[];windows=[]
    if len(chosen):
        starts=np.r_[0,np.flatnonzero(np.diff(ids))+1];ends=np.r_[starts[1:],len(ids)]
        for sid,(a,b) in enumerate(zip(starts,ends)):
            assert np.all(np.diff(query[chosen[a:b]])==10)
            segments.append({'segment_id':sid,'row_start':int(a),'row_end':int(b),'duration_s':float((b-a-1)/100)})
            if b-a>=40:windows.append({'segment_id':sid,'anchor_row_start':int(a+19),'anchor_row_end_exclusive':int(b-20),'count':int(b-a-39)})
    return table,segments,windows,{'source_rows':len(native),'invalid_quaternion_or_numeric_rows':int((~valid).sum()),
        'grid_rows_before_camera_check':len(query),'camera_rejected_grid_rows':int((~camera_ok).sum()),
        'rows_100hz':len(table),'interpolated_rows':int(np.sum(left[chosen]!=right[chosen])),
        'duration_s':sum(x['duration_s'] for x in segments),'window_candidates_h20_n20':sum(x['count'] for x in windows),
        'max_source_quaternion_norm_error':float(np.max(np.abs(norm[valid]-1))) if valid.any() else 0.}


def process(item,source_root,output,code_hash):
    scene=Path(source_root)/'scenes'/item['id'];dest=Path(output)/'scenes'/item['id'];dest.mkdir(parents=True,exist_ok=True)
    result={'id':item['id'],'cfg':item['cfg'],'source_scene':str(scene),'raw_source_scene':item['source_scene'],
            'code_sha256':code_hash,'tcp_order':POSE_ORDER,'training_ready':False}
    try:
        source=scene/'native.parquet'
        result['input_sha256']=digest(source)
        if result['input_sha256']!=item['output_sha256']['native.parquet']:raise ValueError('Source hash mismatch')
        native=pq.read_table(source)
        table,segments,windows,stats=build_table(native,scene)
        write_table(dest/'arm_100hz.parquet',table);write_json(dest/'segments.json',segments);write_json(dest/'window_ranges_h20_n20.json',windows)
        # Image identities/paths retained without duplicating raw video.
        if (scene/'cameras.json').exists():write_json(dest/'cameras.json',json.loads((scene/'cameras.json').read_text()))
        if len(table):
            assert np.allclose(np.linalg.norm(matrix(table,'tcp_xyz_wxyz',7)[:,3:],axis=1),1,atol=1e-10)
            assert np.isfinite(matrix(table,'tcp_xyz_wxyz',7)).all() and np.isfinite(matrix(table,'force_torque',6)).all()
        result.update(status='processed',**stats,output_sha256=digest(dest/'arm_100hz.parquet'))
    except Exception as e:result.update(status='error',error=repr(e),traceback=traceback.format_exc())
    write_json(dest/'manifest.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--pilot-per-cfg',type=int,default=0);args=p.parse_args()
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    policy={'code_sha256':digest(__file__),'source':str(Path(args.source).resolve()),'fps':100,'tcp_order':POSE_ORDER,
        'source_quaternion_order':'wxyz','force':'source base zeroed convention preserved; torque reference not changed',
        'interpolation':'xyz/wrench linear; unit quaternion shortest-path SLERP; no crossing segments; no extrapolation',
        'source_evidence':['https://github.com/rh20t/rh20t_api/blob/main/rh20t_api/transforms.py','https://matthew-brett.github.io/transforms3d/reference/transforms3d.quaternions.html'],
        'pilot_per_cfg':args.pilot_per_cfg,'input_manifest_sha256':digest(Path(args.source)/'canonical_manifest.json')}
    if (output/'policy.json').exists():raise ValueError('Choose a new output directory; no overwrite')
    write_json(output/'policy.json',policy)
    items=json.loads((Path(args.source)/'canonical_manifest.json').read_text())
    if args.pilot_per_cfg:items=[r for cfg in range(1,8) for r in [x for x in items if x['cfg']==cfg and x['retained_records']>0][:args.pilot_per_cfg]]
    write_json(output/'input_manifest.json',items);results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(process,item,args.source,str(output),policy['code_sha256']) for item in items]
        for f in as_completed(futures):
            results.append(f.result())
            if len(results)%25==0 or len(results)==len(items):
                progress={'completed':len(results),'total':len(items),'status_counts':dict(Counter(x['status'] for x in results))}
                write_json(output/'progress.json',progress);print(json.dumps(progress),flush=True)
    good=[r for r in results if r['status']=='processed']
    keys=['source_rows','rows_100hz','interpolated_rows','duration_s','invalid_quaternion_or_numeric_rows','camera_rejected_grid_rows','window_candidates_h20_n20']
    report={'status':'complete' if len(good)==len(items) else 'complete_with_errors','training_ready':False,
        'scenes':len(items),'status_counts':dict(Counter(x['status'] for x in results)),
        'totals':{k:sum(x[k] for x in good) for k in keys},'errors':[r for r in results if r['status']!='processed']}
    write_json(output/'canonical_manifest.json',good);write_json(output/'report.json',report)
    print(json.dumps(report['totals']),flush=True)

if __name__=='__main__':main()
