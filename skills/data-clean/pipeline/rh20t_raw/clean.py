"""Traceable RH20T raw temporal cleaning; native physical conventions, no time compression."""
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from types import SimpleNamespace
import argparse
import hashlib
import io
import json
import os
import sys
import traceback
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_clean.filters.video import VideoRule

VERSION = 'rh20t-native-v1'
WRIST = {1: ['043322070878'], 2: ['104422070042'], 3: ['045322071843'],
         4: ['045322071843'], 5: ['104422070042', '135122079702'],
         6: ['135122075425', '135122070361'], 7: ['135122075425', '135122070361']}
SCHEMA = pa.schema([('source_record', pa.int64()), ('timestamp_ms', pa.int64()),
                    ('segment_id', pa.int64()), ('tcp_native', pa.list_(pa.float64(), 7)),
                    ('wrench_native_base_zeroed', pa.list_(pa.float64(), 6))])


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def write_table(path, table):
    tmp = path.with_suffix('.tmp.parquet')
    pq.write_table(table, tmp, compression='zstd')
    assert pq.read_table(tmp).equals(table), f'Parquet readback mismatch: {path}'
    tmp.replace(path)


def clean_records(rows, gap_ms=30):
    groups = defaultdict(list)
    rejected, duplicates = [], []
    for i, row in enumerate(rows):
        try:
            t = float(row['timestamp'])
            pose, force = np.asarray(row['tcp'], float), np.asarray(row['zeroed'], float)
            if (pose.shape != (7,) or force.shape != (6,) or
                not np.isfinite(np.r_[t, pose, force]).all() or t != int(t) or
                t < 0 or t >= np.iinfo(np.int64).max):
                raise ValueError('invalid time/shape/value')
            groups[int(t)].append((i, np.r_[pose, force]))
        except (KeyError, ValueError, TypeError, OverflowError, IndexError):
            rejected.append({'source_record': i, 'reason': 'invalid_time_shape_or_value'})
    kept, nconflict = [], 0
    for t, group in groups.items():
        if any(not np.array_equal(v, group[0][1]) for _, v in group[1:]):
            nconflict += 1
            rejected.extend({'source_record': i, 'timestamp_ms': t, 'reason': 'conflicting_timestamp'} for i, _ in group)
        else:
            kept.append((group[0][0], t, group[0][1]))
            duplicates.extend({'source_record': i, 'retained_source_record': group[0][0], 'timestamp_ms': t} for i, _ in group[1:])
    kept.sort(key=lambda x: x[0])
    rejected_ids = np.zeros(len(rows), dtype=np.int64)
    for r in rejected:
        rejected_ids[r['source_record']] = 1
    prefix = np.r_[0, np.cumsum(rejected_ids)]
    records, boundaries = [], []
    sid, prev = 0, None
    for i, t, v in kept:
        reasons = []
        if prev is not None:
            pi, pt = prev
            if t <= pt: reasons.append('time_reversal')
            if t - pt > gap_ms: reasons.append('time_gap')
            if prefix[i] - prefix[pi + 1] > 0: reasons.append('removed_records')
            if reasons: sid += 1
        if prev is None or reasons:
            boundaries.append({'segment_id': sid, 'source_record': i, 'reasons': reasons or ['start']})
        records.append({'source_record': i, 'timestamp_ms': t, 'segment_id': sid,
                        'tcp_native': v[:7].tolist(), 'wrench_native_base_zeroed': v[7:].tolist()})
        prev = i, t
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    segments = []
    if records:
        ids = np.asarray(table['segment_id'])
        ts = np.asarray(table['timestamp_ms'])
        starts = np.r_[0, np.flatnonzero(np.diff(ids)) + 1]
        ends = np.r_[starts[1:], len(ts)]
        for start, end, boundary in zip(starts, ends, boundaries):
            assert np.all((np.diff(ts[start:end]) > 0) & (np.diff(ts[start:end]) <= gap_ms))
            segments.append({**boundary, 'row_start': int(start), 'row_end': int(end),
                             'records': int(end-start), 'duration_s': float(ts[end-1]-ts[start])/1000})
    assert len(rows) == len(records) + len(rejected) + len(duplicates)
    stats = {'raw_records': len(rows), 'retained_records': len(records),
             'isolated_records': len(rejected), 'exact_duplicates': len(duplicates),
             'conflicting_timestamp_groups': nconflict,
             'retained_duration_s': sum(s['duration_s'] for s in segments),
             'duration_in_segments_ge390ms_s': sum(s['duration_s'] for s in segments if s['duration_s'] >= .39)}
    return table, rejected, duplicates, segments, stats


def audit_camera(path, ts, decode):
    result = {'video': str(path), 'timestamp_count': len(ts), 'decode_status': 'not_requested'}
    bad = np.ones(len(ts), dtype=bool)
    if not decode:
        return result, bad
    import av
    rule = VideoRule(SimpleNamespace(length=len(ts)), {
        'id': 'black_frame', 'name': 'black_frame', 'on_hit': 'drop_invalid_frames',
        'params': {'dark_pixel_threshold': 10, 'min_dark_fraction': .98,
                   'aggregation': 'any_required_camera'}}, ['rgb'])
    count = 0
    try:
        with av.open(str(path)) as container:
            container.streams.video[0].thread_count = 1
            for frame in container.decode(video=0):
                if count < len(ts):
                    gray = frame.to_ndarray(format='gray')
                    rule.consume('rgb', count, {'dark_fraction': {10: float(np.mean(gray <= 10))}})
                count += 1
        result['decode_status'] = 'ok' if count == len(ts) and count > 0 else 'frame_count_mismatch'
    except Exception as e:
        result['decode_status'] = 'error'
        result['error'] = str(e)
    evaluated = rule.finish()
    bad = rule.bad['rgb'] | ~rule.seen['rgb']
    result.update(decoded_frames=count, black_or_missing_frames=int(bad.sum()),
                  count_matches=count == len(ts), rule_metrics=evaluated.metrics)
    if result['decode_status'] != 'ok': bad[:] = True
    return result, bad


def camera_tables(scene, table, target, cfg, decode):
    cameras, arrays = {}, {}
    for cam in sorted(scene.glob('cam_*')):
        try:
            raw_ts = np.asarray(np.load(cam/'timestamps.npy', allow_pickle=True).item()['color'])
            if raw_ts.ndim != 1 or not np.isfinite(raw_ts).all() or not np.equal(raw_ts, np.floor(raw_ts)).all():
                raise ValueError('invalid timestamps')
            ts = raw_ts.astype(np.int64)
            valid = len(ts) > 0 and bool(np.all(np.diff(ts) > 0)) and (cam/'color.mp4').is_file()
            cameras[cam.name] = {'timestamp_status': 'ok' if valid else 'empty_nonmonotonic_or_missing_video',
                                 'timestamp_sha256': digest(cam/'timestamps.npy'),
                                 'frames': len(ts), 'max_gap_ms': int(np.diff(ts).max()) if len(ts)>1 else None}
            if valid: arrays[cam.name] = ts
        except Exception as e:
            cameras[cam.name] = {'timestamp_status': 'error', 'error': str(e)}
    # Choose a fixed set per scene by joint causal coverage on retained numeric timestamps.
    # Camera serials stay explicit; cam_1/cam_2 are not assumed to mean front/side.
    from itertools import combinations, product
    t = np.asarray(table['timestamp_ms'])
    def rank(name):
        return (-len(arrays[name]), cameras[name]['max_gap_ms'] or 0, name)
    wrists = sorted((c for c in arrays if c[4:] in WRIST[cfg]), key=rank)
    globals_ = sorted((c for c in arrays if c[4:] not in WRIST[cfg]), key=rank)
    cache = {}
    for name, ts in arrays.items():
        j = np.searchsorted(ts, t, side='right') - 1
        stamp = ts[np.clip(j, 0, len(ts)-1)]
        cache[name] = (stamp, (j >= 0) & (t-stamp <= 150))
    candidates = []
    external_sets = list(combinations(globals_, min(2, len(globals_))))
    for wrist, external in product(wrists or [None], external_sets):
        names = ([wrist] if wrist else []) + list(external)
        if not names: continue
        stamps = np.asarray([cache[n][0] for n in names])
        fresh = np.asarray([cache[n][1] for n in names])
        joint = fresh.all(axis=0)
        skew = np.ptp(stamps, axis=0)
        score = (int((joint & (skew <= 100)).sum()), int((joint & (skew <= 50)).sum()),
                 int(joint.sum()), int(fresh.sum()))
        candidates.append((score, names))
    best = max(candidates, key=lambda x: x[0]) if candidates else ((0,0,0,0), [])
    roles = {}
    selected_external = []
    for name in best[1]:
        if name in wrists: roles['eye_in_hand'] = name
        else: selected_external.append(name)
    for i, name in enumerate(selected_external, 1): roles[f'cam_{i}'] = name
    cols = {k: table[k] for k in ['source_record', 'timestamp_ms', 'segment_id']}
    ages, stamps, past_masks, quality_masks = [], [], [], []
    for role, name in roles.items():
        ts = arrays[name]
        audit, bad = audit_camera(scene/name/'color.mp4', ts, decode)
        cameras[name].update(audit)
        write_table(target/f'{role}_frames.parquet', pa.table({'raw_frame': np.arange(len(ts)),
                    'timestamp_ms': ts, 'decoded_nonblack': ~bad}))
        j = np.searchsorted(ts, t, side='right') - 1
        has_past = j >= 0
        safe = np.clip(j, 0, len(ts)-1)
        stamp = ts[safe]
        age = t - stamp
        assert np.all(age[has_past] >= 0)
        cols.update({role+'_raw_frame': pa.array(j),
                     role+'_timestamp_ms': pa.array(stamp, mask=~has_past),
                     role+'_age_ms': pa.array(age, mask=~has_past),
                     role+'_decoded_nonblack': pa.array(has_past & ~bad[safe])})
        ages.append(age); stamps.append(stamp); past_masks.append(has_past); quality_masks.append(~bad[safe])
    has_three = len(roles) == 3
    valid = np.all(past_masks, axis=0) if has_three else np.zeros(len(t), bool)
    quality = valid & np.all(quality_masks, axis=0) if has_three else valid.copy()
    maxage = np.max(ages, axis=0) if has_three else np.zeros(len(t), np.int64)
    skew = np.ptp(stamps, axis=0) if has_three else np.zeros(len(t), np.int64)
    # Partial views remain available; downstream readers must consume explicit masks.
    per_view_fresh = [past & (age <= 150) for past, age in zip(past_masks, ages)]
    per_view_quality = [fresh & quality for fresh, quality in zip(per_view_fresh, quality_masks)]
    fresh_count = np.sum(per_view_fresh, axis=0).astype(np.int64) if roles else np.zeros(len(t), np.int64)
    quality_count = np.sum(per_view_quality, axis=0).astype(np.int64) if roles else np.zeros(len(t), np.int64)
    cols['fresh_view_count_age150'] = pa.array(fresh_count)
    cols['decoded_nonblack_view_count_age150'] = pa.array(quality_count)
    cols['all_three_have_past'] = pa.array(valid)
    cols['max_image_age_ms'] = pa.array(maxage, mask=~valid)
    cols['inter_camera_skew_ms'] = pa.array(skew, mask=~valid)
    coverage = {'partial_views_age150': {str(n): {'temporal_rows': int((fresh_count >= n).sum()), 'decoded_nonblack_rows': int((quality_count >= n).sum())} for n in [1, 2, 3]}}
    for skew_limit in [50, 100]:
        temporal = valid & (maxage <= 150) & (skew <= skew_limit)
        key = f'age150_skew{skew_limit}'
        cols['temporal_'+key] = pa.array(temporal)
        cols['decoded_nonblack_'+key] = pa.array(temporal & quality)
        coverage[key] = {'temporal_rows': int(temporal.sum()), 'decoded_nonblack_rows': int((temporal & quality).sum())}
    write_table(target/'camera_alignment.parquet', pa.table(cols))
    return {'roles': roles, 'cameras': cameras, 'coverage': coverage,
            'selection': {'rule': 'maximize_joint_causal_age150_skew100_then_skew50', 'score': best[0], 'candidate_sets': len(candidates), 'uses_decode_quality_for_selection': False},
            'thresholds_are_diagnostic': True, 'unselected_videos_decoded': False}



def retain_visual_segments(table, alignment):
    """Keep only accepted three-view rows, splitting at every rejected row or old boundary."""
    for key in ['source_record', 'timestamp_ms', 'segment_id']:
        if not table[key].equals(alignment[key]):
            raise ValueError('Numeric/camera alignment mismatch: '+key)
    mask = np.asarray(alignment['decoded_nonblack_age150_skew100'], dtype=bool)
    indices = np.flatnonzero(mask)
    rejected = np.asarray(table['source_record'])[~mask].tolist()
    old_ids = np.asarray(table['segment_id'])
    kept = table.take(pa.array(indices, type=pa.int64()))
    cameras = alignment.take(pa.array(indices, type=pa.int64()))
    new_ids = np.zeros(len(indices), dtype=np.int64)
    if len(indices)>1:
        new_ids[1:] = np.cumsum((np.diff(indices)>1) | (np.diff(old_ids[indices])!=0))
    for name in ['native', 'camera']:
        current = kept if name == 'native' else cameras
        current = current.set_column(current.schema.get_field_index('segment_id'), 'segment_id', pa.array(new_ids))
        if name == 'native': kept = current
        else: cameras = current
    segments = []
    if len(indices):
        ts = np.asarray(kept['timestamp_ms'])
        starts = np.r_[0, np.flatnonzero(np.diff(new_ids))+1]
        ends = np.r_[starts[1:],len(ts)]
        for sid,(start,end) in enumerate(zip(starts,ends)):
            segments.append({'segment_id':sid,'row_start':int(start),'row_end':int(end),
                             'source_record':int(kept['source_record'][int(start)].as_py()),
                             'records':int(end-start),'duration_s':float(ts[end-1]-ts[start])/1000})
    return kept, cameras, segments, rejected


def process_scene(item, output, gap_ms, decode, code_hash, require_three_views=False):
    scene = Path(item['source_scene'])
    target = Path(output)/'scenes'/item['id']
    target.mkdir(parents=True, exist_ok=True)
    manifest = target/'manifest.json'
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if (old.get('code_sha256') == code_hash and old.get('gap_ms') == gap_ms
                and old.get('require_three_views',False) == require_three_views
                and old.get('decode_selected') == decode and old.get('status') == 'processed'):
            if all((target/p).is_file() and digest(target/p)==h for p,h in old['output_sha256'].items()) and digest(scene/'transformed/high_freq_data.npy') == old['source_sha256']:
                return old
    base = {**item, 'code_sha256': code_hash, 'gap_ms': gap_ms, 'decode_selected': decode,
            'version': VERSION, 'training_ready': False, 'require_three_views': require_three_views}
    try:
        source = scene/'transformed/high_freq_data.npy'
        if not source.is_file():
            base.update(status='unavailable_high_freq_base', reason='missing_file')
            write_json(manifest, base)
            return base
        data = source.read_bytes()
        base['source_sha256'] = hashlib.sha256(data).hexdigest()
        obj = np.load(io.BytesIO(data), allow_pickle=True).item()
        del data
        if 'base' not in obj or len(obj['base']) == 0:
            base.update(status='unavailable_high_freq_base', available_streams={str(k): len(v) for k,v in obj.items()},
                        reason='missing_base' if 'base' not in obj else 'empty_base')
            write_json(manifest, base)
            return base
        rows = obj['base']
        table, rejected, duplicates, segments, stats = clean_records(rows, gap_ms)
        write_json(target/'rejected.json', rejected)
        write_json(target/'duplicates.json', duplicates)
        try:
            camera = camera_tables(scene, table, target, item['cfg'], decode)
        except Exception as e:
            if require_three_views:
                raise RuntimeError('Required camera audit failed') from e
            camera = {'status': 'error', 'error': repr(e), 'coverage': {}}
        camera['thresholds_are_diagnostic'] = not require_three_views
        write_json(target/'cameras.json', camera)
        # Physical jump distributions are measured, not silently thresholded across robot families.
        diagnostics = {}
        if len(table)>1:
            t = np.asarray(table['timestamp_ms']); s = np.asarray(table['segment_id'])
            pose = np.asarray(table['tcp_native'].to_pylist()); force = np.asarray(table['wrench_native_base_zeroed'].to_pylist())
            same = np.diff(s)==0
            dt = np.diff(t)[same]/1000
            for key, v in [('translation_speed_native_per_s', np.linalg.norm(np.diff(pose[:,:3],axis=0)[same],axis=1)/dt),
                           ('force_rate_native_per_s', np.linalg.norm(np.diff(force[:,:3],axis=0)[same],axis=1)/dt),
                           ('torque_rate_native_per_s', np.linalg.norm(np.diff(force[:,3:],axis=0)[same],axis=1)/dt)]:
                diagnostics[key] = np.quantile(v,[0,.5,.95,.99,1]).tolist() if len(v) else []
        sensitivity = {str(gap_ms): {'retained_duration_s': stats['retained_duration_s'], 'duration_in_segments_ge390ms_s': stats['duration_in_segments_ge390ms_s']}}
        for candidate_gap in sorted({20, 30, 50, 100} - {gap_ms}):
            _, _, _, _, trial = clean_records(rows, candidate_gap)
            sensitivity[str(candidate_gap)] = {k: trial[k] for k in ['retained_duration_s', 'duration_in_segments_ge390ms_s']}
        base['gap_sensitivity_ms'] = sensitivity
        base['numeric_only_stats'] = dict(stats)
        source_times = []
        for row in rows:
            try:
                t = float(row['timestamp'])
                if np.isfinite(t): source_times.append(t)
            except (KeyError,ValueError,TypeError): pass
        base['source_time_extent_s'] = (max(source_times)-min(source_times))/1000 if source_times else 0.
        stats['visual_rejected_records'] = 0
        if require_three_views:
            alignment = pq.read_table(target/'camera_alignment.parquet')
            table, alignment, segments, visual_rejected = retain_visual_segments(table, alignment)
            write_table(target/'camera_alignment.parquet', alignment)
            write_json(target/'visual_rejected.json', {'policy':'three_views_decoded_nonblack_age150_skew100',
                                                       'source_records':visual_rejected})
            stats.update(visual_rejected_records=len(visual_rejected), retained_records=len(table),
                         retained_duration_s=sum(x['duration_s'] for x in segments),
                         duration_in_segments_ge390ms_s=sum(x['duration_s'] for x in segments if x['duration_s']>=.39))
        assert stats['raw_records'] == stats['retained_records'] + stats['isolated_records'] + stats['exact_duplicates'] + stats['visual_rejected_records']
        write_table(target/'native.parquet', table)
        write_json(target/'segments.json', segments)
        base['camera_audit_status'] = camera.get('status', 'processed')
        base.update(status='processed', **stats, segments=len(segments), camera_coverage=camera['coverage'],
                    physical_diagnostics=diagnostics)
        base['output_sha256'] = {p.name: digest(p) for p in sorted(target.iterdir()) if p.name != 'manifest.json' and not p.name.endswith('.tmp')}
    except Exception as e:
        base.update(status='error', error=repr(e), traceback=traceback.format_exc())
    write_json(manifest, base)
    return base


def discover(raw):
    raw = Path(raw)
    items = []
    for parent in [raw, raw/'patch']:
        for cfg in sorted(parent.glob('RH20T_cfg*')):
            if not cfg.is_dir(): continue
            for scene in sorted(cfg.glob('task_*')):
                if not scene.is_dir() or '_human' in scene.name: continue
                rel = str(scene.relative_to(raw))
                items.append({'id': hashlib.sha256(rel.encode()).hexdigest()[:20], 'source_scene': str(scene),
                              'source_relative': rel, 'scene_key': cfg.name+'/'+scene.name,
                              'cfg': int(cfg.name.replace('RH20T_cfg','')), 'is_patch': parent.name=='patch',
                              'high_freq_exists': (scene/'transformed/high_freq_data.npy').is_file()})
    return items


def aggregate(results, output):
    groups = defaultdict(list)
    for r in results: groups[r['scene_key']].append(r)
    selected, exclusions = [], []
    for group in groups.values():
        good = [r for r in group if r['status']=='processed']
        hashes = {r['source_sha256'] for r in good}
        if len(hashes)>1:
            exclusions.extend({'id': r['id'], 'reason': 'main_patch_content_conflict'} for r in good)
        elif good:
            good.sort(key=lambda r: (r['is_patch'], r['source_relative']))
            selected.append(good[0])
            exclusions.extend({'id': r['id'], 'reason': 'identical_scene_high_freq', 'canonical_id': good[0]['id']} for r in good[1:])
    totals = {}
    keys = ['raw_records','retained_records','isolated_records','exact_duplicates','conflicting_timestamp_groups',
            'retained_duration_s','duration_in_segments_ge390ms_s', 'visual_rejected_records', 'source_time_extent_s']
    for cfg in range(1,8):
        subset = [r for r in selected if r['cfg']==cfg]
        totals[str(cfg)] = {'scenes':len(subset), **{k:sum(r[k] for r in subset) for k in keys}}
    summary = {'status': 'raw_temporal_clean_complete_physical_contract_pending', 'training_ready': False,
               'source_scene_count': len(results), 'status_counts': dict(Counter(r['status'] for r in results)),
               'canonical_scenes': len(selected), 'dedup_exclusions': exclusions,
               'totals': {k:sum(r[k] for r in selected) for k in keys}, 'by_cfg': totals,
               'notes': ['Native TCP and base zeroed wrench preserved; no canonical physical conversion.',
                         'No static removal, no gripper repetition, no time compression.',
                         '30ms temporal gap is a conservative candidate policy, not a validated per-robot physical threshold.',
                         'If require_three_views is enabled, final native rows pass decoded three-view age150/skew100 masks; gaps split segments.',
                         'Complete 390ms segment duration is not a count of valid training windows.',
                         'Source files remain read-only; raw video references are external dependencies.']}
    write_json(Path(output)/'report.json', summary)
    write_json(Path(output)/'canonical_manifest.json', selected)
    return summary


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--require-three-views', action='store_true', help='Export only decoded, nonblack three-view rows with age<=150ms and skew<=100ms')
    p.add_argument('--inventory', help='Reuse a previously frozen source inventory')
    p.add_argument('--raw', required=True); p.add_argument('--output', required=True)
    p.add_argument('--workers', type=int, default=8); p.add_argument('--gap-ms', type=int, default=30)
    p.add_argument('--pilot-per-cfg', type=int, default=0); p.add_argument('--decode-selected', action='store_true')
    args=p.parse_args()
    if args.require_three_views and not args.decode_selected:
        p.error('--require-three-views requires --decode-selected')
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    code_hash=digest(__file__)
    policy={'version':VERSION,'code_sha256':code_hash,'raw':str(Path(args.raw).resolve()),'gap_ms':args.gap_ms,
            'require_three_views':args.require_three_views,'decode_selected':args.decode_selected,'pilot_per_cfg':args.pilot_per_cfg,'inventory_sha256':digest(args.inventory) if args.inventory else None}
    if (output/'policy.json').exists() and json.loads((output/'policy.json').read_text()) != policy:
        raise ValueError('Output belongs to a different code/policy; choose a new output directory')
    write_json(output/'policy.json',policy)
    print('discovering raw scene directories', flush=True)
    items=json.loads(Path(args.inventory).read_text()) if args.inventory else discover(args.raw)
    if args.pilot_per_cfg:
        items=[r for cfg in range(1,8) for r in [x for x in items if x['cfg']==cfg and x['high_freq_exists']][:args.pilot_per_cfg]]
    write_json(output/'inventory.json',items)
    print(f'inventory: {len(items)} source scenes',flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(process_scene,r,str(output),args.gap_ms,args.decode_selected,code_hash,args.require_three_views):r for r in items}
        for future in as_completed(futures):
            r=future.result(); results.append(r)
            write_json(output/'progress.json',{'completed':len(results),'total':len(items),'status_counts':dict(Counter(x['status'] for x in results)),'last_scene':r['source_relative']})
            if len(results)%25==0 or len(results)==len(items):
                print(f'{len(results)}/{len(items)} {dict(Counter(x["status"] for x in results))}',flush=True)
    summary=aggregate(results,output)
    print(json.dumps(summary['totals']),flush=True)

if __name__=='__main__': main()
