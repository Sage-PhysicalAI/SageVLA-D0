"""Convert a completed 100Hz xyz+wxyz dataset into a separate xyz+rot6D export."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import Counter
import argparse,json,shutil,traceback
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from clean import digest,write_json,write_table
from resample_100hz import matrix
from rot6d import pose_wxyz_to_rot6d,rot6d_to_matrix,TCP_ORDER,LAYOUT


def process(item,source_root,output,code_hash):
    src=Path(source_root)/'scenes'/item['id'];dst=Path(output)/'scenes'/item['id'];dst.mkdir(parents=True,exist_ok=True)
    result=dict(item)
    result.update(status='error',code_sha256=code_hash,tcp_order=TCP_ORDER,rotation_representation=LAYOUT,
                  quaternion_export_scene=str(src),quaternion_export_code_sha256=item['code_sha256'])
    try:
        input_hash=digest(src/'arm_100hz.parquet')
        if input_hash!=item['output_sha256']:raise ValueError('Quaternion source hash mismatch')
        table=pq.read_table(src/'arm_100hz.parquet');pose=matrix(table,'tcp_xyz_wxyz',7)
        converted=pose_wxyz_to_rot6d(pose)
        error=0.
        if len(table):
            r=rot6d_to_matrix(converted[:,3:]);reference=Rotation.from_quat(pose[:,[4,5,6,3]]).as_matrix()
            error=float(np.max(np.abs(r-reference)))
            if error>1e-10:raise ValueError('Rotation roundtrip mismatch')
            assert np.array_equal(converted[:,:3],pose[:,:3])
        out=table.set_column(table.schema.get_field_index('tcp_xyz_wxyz'),'tcp_xyz_rot6d',
            pa.FixedSizeListArray.from_arrays(pa.array(converted.reshape(-1)),9))
        for name in table.column_names:
            if name!='tcp_xyz_wxyz':assert out[name].equals(table[name])
        write_table(dst/'arm_100hz.parquet',out)
        for name in ['segments.json','window_ranges_h20_n20.json','cameras.json']:
            if (src/name).exists():shutil.copy2(src/name,dst/name)
        result.update(status='processed',quaternion_export_sha256=input_hash,output_sha256=digest(dst/'arm_100hz.parquet'),
                      max_rotation_roundtrip_matrix_error=error)
        result.pop('error',None);result.pop('traceback',None)
    except Exception as e:result.update(error=repr(e),traceback=traceback.format_exc())
    write_json(dst/'manifest.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--pilot-per-cfg',type=int,default=0);args=p.parse_args()
    source=Path(args.source).resolve();output=Path(args.output).resolve()
    if output.exists():raise ValueError('Output already exists; refusing overwrite')
    upstream=json.loads((source/'report.json').read_text())
    if upstream['status']!='complete':raise ValueError('Source conversion incomplete')
    items=json.loads((source/'canonical_manifest.json').read_text())
    if args.pilot_per_cfg:items=[r for cfg in range(1,8) for r in [x for x in items if x['cfg']==cfg and x['rows_100hz']>0][:args.pilot_per_cfg]]
    output.mkdir(parents=True)
    code_hash=digest(__file__)
    write_json(output/'policy.json',{'source':str(source),'source_manifest_sha256':digest(source/'canonical_manifest.json'),
        'code_sha256':code_hash,'rotation_helper_sha256':digest(Path(__file__).with_name('rot6d.py')),
        'fps':100,'tcp_order':TCP_ORDER,'rotation_representation':LAYOUT,
        'conversion':'pointwise from already SLERP-interpolated unit quaternions; no rot6D component interpolation',
        'pilot_per_cfg':args.pilot_per_cfg,'training_ready':False})
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(process,item,str(source),str(output),code_hash) for item in items]
        for job in as_completed(jobs):
            results.append(job.result())
            if len(results)%50==0 or len(results)==len(items):
                progress={'completed':len(results),'total':len(items),'status_counts':dict(Counter(r['status'] for r in results))}
                write_json(output/'progress.json',progress);print(json.dumps(progress),flush=True)
    good=[r for r in results if r['status']=='processed']
    keys=['source_rows','rows_100hz','interpolated_rows','duration_s','invalid_quaternion_or_numeric_rows','camera_rejected_grid_rows','window_candidates_h20_n20']
    report={'status':'complete' if len(good)==len(items) else 'complete_with_errors','scenes':len(items),
        'status_counts':dict(Counter(r['status'] for r in results)),'training_ready':False,
        'totals':{k:sum(r[k] for r in good) for k in keys},
        'max_rotation_roundtrip_matrix_error':max([r['max_rotation_roundtrip_matrix_error'] for r in good],default=0),
        'errors':[r for r in results if r['status']!='processed']}
    write_json(output/'canonical_manifest.json',good);write_json(output/'report.json',report)
    print(json.dumps(report['totals']),flush=True)

if __name__=='__main__':main()
