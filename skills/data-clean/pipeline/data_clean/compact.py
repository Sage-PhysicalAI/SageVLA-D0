"""Filter published v3 segments and correct their declared playback timebase.

This operates on already-clean continuous episodes. Source mappings and numeric
state/action values are preserved; only output indices and timestamps change.
"""
from copy import deepcopy
from pathlib import Path
import json
import hashlib
import math
import os
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .config import load_config
from .engine import validate_output_tables
from .io import inspect_dataset, json_write, numeric_stats, read_episode, replace_column, StatsAccumulator
from .io_v3 import V3Writer, episode_metadata, write_tasks, task_metadata, shard_path
from .timing import minimum_segment_frames, output_fps, retime_video


def table_digest(table):
    # take canonicalizes nested-array offsets and validity-bitmap padding.
    # Equivalent sliced arrays can otherwise have different IPC buffers.
    table=table.take(pa.array(np.arange(len(table)),type=pa.int64()))
    sink=pa.BufferOutputStream()
    with pa.ipc.new_stream(sink,table.schema) as stream:
        stream.write_table(table.combine_chunks())
    return hashlib.sha256(sink.getvalue()).hexdigest()


def compact_output(previous, stage, settings, boundary_rules=None, video_stats_cache=None):
    previous, stage = Path(previous), Path(stage)
    if stage.exists():
        raise ValueError('Compaction staging output already exists')
    started=time.time()
    config=load_config(previous/'resolved_config.yaml')
    dataset=config['datasets'][0]
    root=previous/'task/dataset'
    clean=deepcopy(dataset);clean.update(input=str(root),rules=[],schema={},transforms=[],required_fields=[])
    clean.pop('episodes',None);clean.pop('cameras',None);clean['output']['drop_fields']=[]
    info,refs,tasks=inspect_dataset(clean)
    source_fps=info['fps']
    dataset['output'].update(settings)
    target_fps=output_fps(dataset,source_fps)
    minimum=minimum_segment_frames(dataset,source_fps)
    boundary_rules = boundary_rules or []
    if any(r['name']!='robust_boundary_static' or r['on_hit']!='drop_redundant_frames' for r in boundary_rules):
        raise ValueError('Compaction accepts explicit robust boundary trimming rules')
    boundary_dataset = deepcopy(clean)
    boundary_dataset['schema'] = deepcopy(dataset['schema'])
    boundary_dataset['synchronization'] = None
    boundary_dataset['rules'] = boundary_rules
    for rule in boundary_rules:
        dataset['rules'] = [r for r in dataset['rules'] if r['id']!=rule['id']] + [rule]
    config = load_config(config)
    dataset = config['datasets'][0]
    from .context import EpisodeContext
    from .filters import evaluate
    from .types import contiguous_ranges
    candidates, boundary_checks = {}, {}
    if boundary_rules:
        columns = sorted({dataset['schema'][s]['field'] for r in boundary_rules for s in r['params']['signals']} | {'timestamp'})
        signals = pa.concat_tables([pq.read_table(p, columns=columns) for p in sorted((root/'data').rglob('*.parquet'))])
        for ref in refs:
            context = EpisodeContext(ref, signals.slice(ref.data_from_index, ref.length), boundary_dataset, info)
            checks = [evaluate(context, r) for r in boundary_rules]
            mask = np.zeros(ref.length, dtype=bool)
            for check in checks:
                if check.status in {'failed','unable'}:raise ValueError('Unable to judge published boundary')
                if check.redundant is not None:mask |= check.redundant
            ranges = contiguous_ranges(~mask)
            if len(ranges)>1:raise ValueError('Boundary trimming created an interior gap')
            candidates[ref.episode_index] = ranges[0] if ranges else (0,0)
            boundary_checks[ref.episode_index] = checks
        del signals
    else:
        candidates = {r.episode_index: (0,r.length) for r in refs}
    retained=[r for r in refs if candidates[r.episode_index][1]-candidates[r.episode_index][0]>=minimum]
    retained_ids={r.episode_index for r in retained}
    removed=[r for r in refs if r.episode_index not in retained_ids]
    cropped=[r for r in retained if candidates[r.episode_index]!=(0,r.length)]
    metadata={r['episode_index']:r for r in episode_metadata(root)}
    mapping=pq.read_table(previous/'task/source_map.parquet')
    if len(mapping)!=info['total_frames']:
        raise ValueError('Input source-map length differs from metadata')
    reports=[json.loads(line) for line in (previous/'task/episodes.jsonl').open()]
    removed_ranges, replacements, extra_reasons = {}, {}, []
    for ref in [*removed,*cropped]:
        fragment=mapping.slice(ref.data_from_index,ref.length)
        source=fragment['source_episode'][0].as_py()
        if len(set(fragment['source_episode'].to_pylist()))!=1:
            raise ValueError('Published episode contains multiple source episodes')
        interval=(fragment['source_frame'][0].as_py(),fragment['source_frame'][-1].as_py()+1)
        a,b = candidates[ref.episode_index]
        new_interval=(interval[0]+a,interval[0]+b) if ref.episode_index in retained_ids else None
        replacements.setdefault(source,{})[interval] = new_interval
        if ref.episode_index not in retained_ids:
            removed_ranges.setdefault(source,set()).add(interval)
            extra_reasons.append({'source_episode':source,'rule_id':'post_minimum_duration',
                'kind':'short_segment','start':interval[0]+a,'stop':interval[0]+b})
        for check in boundary_checks.get(ref.episode_index,[]):
            if check.redundant is not None:
                extra_reasons.extend({'source_episode':source,'rule_id':check.rule_id,'kind':'redundant',
                    'start':interval[0]+x,'stop':interval[0]+y} for x,y in contiguous_ranges(check.redundant))
    stage.mkdir(parents=True)
    for name in ['provenance.json','reuse_provenance.json','postprocess_provenance.json']:
        if (previous/name).exists():shutil.copy2(previous/name,stage/name)
    config['run']['output_dir']=str(previous)
    (stage/'resolved_config.yaml').write_text(yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
    out=stage/'task/dataset';out.mkdir(parents=True)
    info=deepcopy(info);info.pop('_episodes',None);info['fps']=target_fps
    for spec in info['features'].values():
        if spec['dtype']=='video':spec.setdefault('info',{})['video.fps']=target_fps
    writer=V3Writer(out,info)
    map_writer=pq.ParquetWriter(stage/'task/source_map.parquet',mapping.schema)
    statistics=StatsAccumulator();video_cache={};video_proofs=[]
    new_index=0;expected_rows=[]
    unchanged=[name for name in mapping.column_names if name not in {'index','episode_index'}]
    if boundary_rules:unchanged.remove('frame_index')
    for new_episode,ref in enumerate(retained):
        a,b = candidates[ref.episode_index]
        table=read_episode(ref).slice(a,b-a)
        resets={'index','episode_index','timestamp'} | ({'frame_index'} if boundary_rules else set())
        fields=[name for name in table.column_names if name not in resets]
        expected_rows.append((fields,table_digest(table.select(fields)),
            table_digest(mapping.slice(ref.data_from_index+a,b-a).select(unchanged))))
        n=len(table)
        table=replace_column(table,'index',np.arange(new_index,new_index+n))
        table=replace_column(table,'episode_index',np.full(n,new_episode))
        table=replace_column(table,'timestamp',np.arange(n)/target_fps)
        if boundary_rules:table=replace_column(table,'frame_index',np.arange(n))
        location=writer.write_data(table,new_episode,new_index)
        row=metadata[ref.episode_index]
        stats={}
        for key,value in row.items():
            if key.startswith('stats/'):
                field,kind=key[6:].rsplit('/',1);stats.setdefault(field,{})[kind]=value
        changed = (a,b)!=(0,ref.length)
        if changed:
            stats = numeric_stats(table, info['features'])
        else:
            stats.update(numeric_stats(table.select(['index','episode_index','timestamp']),info['features']))
        scale=source_fps/target_fps
        for camera,video in ref.videos.items():
            key=(camera,video['path'])
            if key not in video_cache:
                number=sum(c==camera for c,_ in video_cache)
                chunk,file=divmod(number,info['chunks_size'])
                target=shard_path(out,info['video_path'],chunk,file,camera)
                target.parent.mkdir(parents=True,exist_ok=True)
                if scale==1:
                    os.link(video['path'],target)
                    assert target.stat().st_ino==Path(video['path']).stat().st_ino
                else:
                    proof=retime_video(video['path'],target,scale,source_fps)
                    video_proofs.append({'source':video['path'],'output_relative':str(target.relative_to(stage)),**proof})
                video_cache[key]=(chunk,file)
            chunk,file=video_cache[key];prefix='videos/'+camera+'/'
            target=shard_path(out,info['video_path'],chunk,file,camera)
            start=(video['start']+a/source_fps)*scale
            stop=(video['start']+b/source_fps)*scale
            location.update({prefix+'chunk_index':chunk,prefix+'file_index':file,
                prefix+'from_timestamp':start,prefix+'to_timestamp':stop})
            if changed:
                from .video import validate_video
                stats[camera],_ = validate_video(target,n,target_fps,info['features'][camera]['shape'],start,stop,
                                               cache_dir=video_stats_cache)
        statistics.update(stats)
        writer.write_episode({'episode_index':new_episode,'length':n,'tasks':row['tasks']},stats,location)
        fragment=mapping.slice(ref.data_from_index+a,n)
        fragment=replace_column(fragment,'index',np.arange(new_index,new_index+n))
        fragment=replace_column(fragment,'episode_index',np.full(n,new_episode))
        if boundary_rules:fragment=replace_column(fragment,'frame_index',np.arange(n))
        map_writer.write_table(fragment)
        new_index+=n
    writer.close();map_writer.close()
    info.update(total_frames=new_index,total_episodes=len(retained),total_videos=len(video_cache),
        total_chunks=math.ceil(len(retained)/info['chunks_size']),
        total_tasks=len(tasks) if retained else 0,splits={'train':f'0:{len(retained)}'} if retained else {})
    json_write(out/'meta/info.json',info)
    json_write(out/'meta/stats.json',statistics.result())
    write_tasks(out,task_metadata(root) if retained else [])
    for row in reports:
        ranges=removed_ranges.get(row['source_episode'],set())
        edits=replacements.get(row['source_episode'],{})
        if edits:
            old=[tuple(s) for s in row['segments']]
            if not set(edits)<=set(old):raise ValueError('Source report does not contain replaced output segments')
            row['segments']=[list(edits.get(s,s)) for s in old if edits.get(s,s) is not None]
            row['status']='kept' if row['segments'] else 'dropped'
            row['metrics']['removed_frames']=row['input_frames']-sum(y-x for x,y in row['segments'])
            if boundary_rules:
                hits=[r for r in extra_reasons if r['source_episode']==row['source_episode'] and r['kind']=='redundant']
                if hits:
                    row['rules'].append({'id':'trim_noise_boundaries','status':'hit',
                        'reason':'Unit-specific filtered span and raw noise boundary check',
                        'drop_episode':False,'invalid_frames':0,'redundant_frames':sum(h['stop']-h['start'] for h in hits),
                        'protect_frames':0,'metrics':{'ranges':[[h['start'],h['stop']] for h in hits]}})
        if ranges:
            row['rules'].append({'id':'post_minimum_duration','status':'hit','reason':'Published continuous segment shorter than threshold',
                'drop_episode':not row['segments'],'invalid_frames':sum(b-a for a,b in ranges),
                'redundant_frames':0,'protect_frames':0,'metrics':{'minimum_frames':minimum,'fps':target_fps,
                'removed_segments':[list(s) for s in sorted(ranges)]}})
    (stage/'task/episodes.jsonl').write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in reports))
    problems=[json.loads(line) for line in (previous/'task/problem_episodes.jsonl').open()]
    by_source={p['source_episode']:p for p in problems}
    raw_by_episode=None
    # Existing source addresses stay raw; refresh their final retained ranges.
    for row in reports:
        if row['source_episode'] in by_source:
            p=by_source[row['source_episode']];p.update(status=row['status'],retained_ranges=row['segments'])
            if row['source_episode'] in replacements:
                added=[r for r in row['rules'] if r['id'] in {'trim_noise_boundaries','post_minimum_duration'}]
                p['rule_ids']=list(dict.fromkeys(p['rule_ids']+[r['id'] for r in added]));p['reasons'].extend(added)
        elif row['source_episode'] in replacements:
            if raw_by_episode is None:
                _,raw_refs,_=inspect_dataset(dataset)
                raw_by_episode={r.episode_index:r for r in raw_refs}
            ref=raw_by_episode[row['source_episode']]
            p={'source_root':dataset['input'],'source_episode':row['source_episode'],'source_parquet':str(ref.path),
               'dataset_from_index':ref.data_from_index,'dataset_to_index':ref.data_to_index,'source_videos':ref.videos,
               'status':row['status'],'retained_ranges':row['segments'],
               'rule_ids':[r['id'] for r in row['rules'] if r['id'] in {'trim_noise_boundaries','post_minimum_duration'}],
               'reasons':[r for r in row['rules'] if r['id'] in {'trim_noise_boundaries','post_minimum_duration'}],
               'error':None};problems.append(p)
    (stage/'task/problem_episodes.jsonl').write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in problems))
    import csv
    with (stage/'task/problem_episodes.csv').open('w',newline='') as h:
        w=csv.writer(h);w.writerow(['source_root','source_episode','source_parquet','dataset_from_index','dataset_to_index','status','rule_ids'])
        for p in problems:w.writerow([p['source_root'],p['source_episode'],p['source_parquet'],p.get('dataset_from_index'),p.get('dataset_to_index'),p['status'],','.join(p['rule_ids'])])
    for name in ['errors.jsonl','frame_reasons.parquet']:
        if (previous/'task'/name).exists():shutil.copy2(previous/'task'/name,stage/'task'/name)
    (stage/'task/problem_paths.txt').write_text(''.join(p+'\n' for p in sorted({p['source_parquet'] for p in problems})))
    frame_path=stage/'task/frame_reasons.parquet'
    if frame_path.exists() and extra_reasons:
        reasons=pq.read_table(frame_path)
        pq.write_table(pa.concat_tables([reasons,pa.Table.from_pylist(extra_reasons,schema=reasons.schema)]),frame_path)
    summary=json.loads((previous/'summary.json').read_text());counts=summary['datasets']['task']
    before=deepcopy(counts)
    kept=sum(row['status']=='kept' for row in reports)
    counts.update(kept_episodes=kept,dropped_episodes=sum(row['status']=='dropped' for row in reports),
        retained_frames=new_index,output_segments=len(retained))
    counts.setdefault('rule_status_counts',{})['post_minimum_duration']={'hit':len(removed_ranges),'passed':len(reports)-len(removed_ranges)}
    summary['output_dir']=str(previous)
    summary['postprocessing']={'source_fps':source_fps,'fps':target_fps,'minimum_frames':minimum,
        'min_segment_duration_s':settings.get('min_segment_duration_s'),'removed_segments':len(removed),
        'removed_frames':mapping.num_rows-new_index,'trimmed_segments':len(cropped),
        'previous_counts':before,'video_encode_calls':0}
    json_write(stage/'summary.json',summary)
    proof={'input_frames':mapping.num_rows,'retained_frames':new_index,'removed_segments':len(removed),
        'removed_frames':mapping.num_rows-new_index,'trimmed_segments':len(cropped),
        'boundary_rules':boundary_rules,'source_fps':source_fps,'fps':target_fps,
        'minimum_frames':minimum,'video_proofs':video_proofs,'unchanged_video_links':len(video_cache)-len(video_proofs),
        'video_encode_calls':0,'elapsed_s':time.time()-started}
    validate_output_tables(out,info)
    # Reopen the written shards and check every retained numeric/provenance row.
    clean['input']=str(out)
    _,new_refs,_=inspect_dataset(clean)
    if len(new_refs)!=len(expected_rows):raise ValueError('Written episode count differs from retained segments')
    new_mapping=pq.read_table(stage/'task/source_map.parquet')
    verified=0
    for (fields,numeric_digest,source_digest),new_ref in zip(expected_rows,new_refs):
        after_table=read_episode(new_ref)
        if numeric_digest!=table_digest(after_table.select(fields)):
            raise ValueError('Written state/action or frame metadata changed during compaction')
        b=new_mapping.slice(new_ref.data_from_index,new_ref.length).select(unchanged)
        if source_digest!=table_digest(b):raise ValueError('Written raw source mapping changed during compaction')
        verified+=new_ref.length
    if verified!=new_index:raise ValueError('Not all retained rows were verified')
    proof['all_retained_numeric_and_source_rows_verified']=verified
    json_write(stage/'postprocess_provenance.json',proof)
    return {'output':str(previous),'stage':str(stage),'summary':summary,'config':config,'proof':proof}
