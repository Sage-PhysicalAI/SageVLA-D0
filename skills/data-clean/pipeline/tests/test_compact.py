from copy import deepcopy
import json
import numpy as np
import pyarrow.parquet as pq

from data_clean.compact import compact_output,table_digest
import pyarrow as pa
from data_clean.config import load_config
from data_clean.demo import create_demo
from data_clean.engine import run
from data_clean.io import inspect_dataset, read_episode
from data_clean.video import validate_video


def test_compaction_filters_split_segments_and_preserves_alignment(tmp_path):
    cfg=load_config(create_demo(tmp_path/'source',video=True))
    ds=cfg['datasets'][0];ds['id']='task';ds['episodes']=[0,1]
    ds['rules']=[];ds['transforms']=[]
    # Force an intermediate gap, creating segments of lengths 16,23,40.
    ds['rules']=[{'id':'black','name':'black_frame','params':{},'on_hit':'drop_invalid_frames','on_unable':'report'}]
    ds['output']['video_mode']='copy_shards'
    previous=tmp_path/'published';cfg['run']['output_dir']=str(previous)
    assert run(cfg)['datasets']['task']['output_segments']==3
    result=compact_output(previous,tmp_path/'stage',{'timebase_fps':5,'min_segment_duration_s':4})
    proof=result['proof']
    assert proof['removed_segments']==1 and proof['removed_frames']==16
    assert proof['all_retained_numeric_and_source_rows_verified']==63
    assert proof['video_encode_calls']==0
    output=deepcopy(ds);output['input']=str(tmp_path/'stage/task/dataset');output['rules']=[]
    info,refs,_=inspect_dataset(output)
    assert info['fps']==5 and [r.length for r in refs]==[23,40]
    assert np.allclose(read_episode(refs[0])['timestamp'].to_numpy(),np.arange(23)/5)
    mapping=pq.read_table(tmp_path/'stage/task/source_map.parquet').to_pylist()
    assert mapping[0]['source_frame']==17 and mapping[0]['frame_index']==0
    assert mapping[23]['source_episode']==1 and mapping[23]['index']==23 and mapping[23]['episode_index']==1
    reasons=pq.read_table(tmp_path/'stage/task/frame_reasons.parquet').to_pylist()
    assert any(r['rule_id']=='post_minimum_duration' and r['start']==0 and r['stop']==16 for r in reasons)
    reports=[json.loads(line) for line in (tmp_path/'stage/task/episodes.jsonl').read_text().splitlines()]
    assert reports[0]['segments']==[[17,40]]


def test_digest_is_independent_of_nested_slice_buffer_offsets():
    values=pa.table({'state':pa.array([[float(i),float(i+1)] for i in range(1000)],type=pa.list_(pa.float32(),2))})
    sliced=values.slice(209,373)
    recreated=pa.Table.from_pylist(sliced.to_pylist(),schema=sliced.schema)
    assert sliced.equals(recreated)
    assert table_digest(sliced)==table_digest(recreated)


def test_compaction_trims_boundaries_resets_mapping_and_recomputes_video_stats(tmp_path):
    cfg=load_config(create_demo(tmp_path/'source',video=True))
    ds=cfg['datasets'][0];ds.update(id='task',episodes=[0],rules=[],transforms=[])
    ds['schema']={'state':{'field':'observation.state','dims':[0],'representation':'linear'}}
    _,refs,_=inspect_dataset(ds)
    table=read_episode(refs[0]);state=np.asarray(table['observation.state'].to_pylist())
    state[:,0]=np.r_[np.zeros(10),np.arange(20)*.1,np.full(10,2)]
    table=table.set_column(table.column_names.index('observation.state'),'observation.state',
        pa.array(state.tolist(),type=table['observation.state'].type))
    pq.write_table(table,refs[0].path)
    previous=tmp_path/'published';cfg['run']['output_dir']=str(previous)
    ds['output']['video_mode']='copy_shards'
    run(cfg)
    rule={'id':'trim_noise_boundaries','name':'robust_boundary_static','params':{
        'signals':{'state':{'max_span':.001,'max_noise':.001}},'median_window':3,
        'keep_frames':1,'min_duration_s':.5,'boundaries':'both'},
        'on_hit':'drop_redundant_frames','on_unable':'error'}
    result=compact_output(previous,tmp_path/'stage',{'min_segment_frames':1},[rule])
    assert result['proof']['trimmed_segments']==1
    clean={**ds,'input':str(tmp_path/'stage/task/dataset'),'rules':[]}
    info,refs,_=inspect_dataset(clean);ref=refs[0]
    mapping=pq.read_table(tmp_path/'stage/task/source_map.parquet')
    assert np.array_equal(mapping['frame_index'],np.arange(ref.length))
    assert mapping['source_frame'][0].as_py()==10
    assert result['proof']['all_retained_numeric_and_source_rows_verified']==ref.length
    video=ref.videos['observation.images.front']
    stats,_=validate_video(video['path'],ref.length,info['fps'],info['features']['observation.images.front']['shape'],video['start'],video['stop'])
    from data_clean.io_v3 import episode_metadata
    metadata=episode_metadata(tmp_path/'stage/task/dataset')[0]
    assert metadata['stats/observation.images.front/count']==[ref.length]
    assert np.allclose(metadata['stats/observation.images.front/mean'],stats['mean'])
    reports=[json.loads(s) for s in (tmp_path/'stage/task/episodes.jsonl').read_text().splitlines()]
    assert reports[0]['segments']==[[10,31]]
