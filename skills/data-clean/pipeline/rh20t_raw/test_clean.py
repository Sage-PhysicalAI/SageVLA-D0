import unittest
import numpy as np
from clean import clean_records

def row(t, force=1, pose=0):
    return {'timestamp': t, 'tcp': [pose,0,0,0,0,0,1], 'zeroed':[force]*6}

class CleaningTest(unittest.TestCase):
    def test_stationary_force_is_preserved(self):
        table, rejected, dup, segments, stats=clean_records([row(t, t+1) for t in range(0,401,10)])
        self.assertEqual(len(table),41)
        self.assertAlmostEqual(stats['retained_duration_s'], .4)
        self.assertEqual(len(segments),1)

    def test_conflicts_and_invalid_create_boundaries(self):
        table, rejected, dup, segments, stats=clean_records([row(0),row(10),row(10,2),row(20),row(30,np.nan),row(40)])
        self.assertEqual(table['timestamp_ms'].to_pylist(),[0,20,40])
        self.assertEqual(table['segment_id'].to_pylist(),[0,1,2])
        self.assertEqual(len(rejected),3)

    def test_exact_duplicates_do_not_break_continuity(self):
        table, rejected, dup, segments, stats=clean_records([row(0),row(10),row(10),row(20)])
        self.assertEqual(len(dup),1)
        self.assertEqual(len(segments),1)

    def test_reversal_and_long_gap_not_sorted_or_compressed(self):
        table, rejected, dup, segments, stats=clean_records([row(100),row(110),row(90),row(500)])
        self.assertEqual(table['timestamp_ms'].to_pylist(),[100,110,90,500])
        self.assertEqual(table['segment_id'].to_pylist(),[0,0,1,2])
        self.assertAlmostEqual(stats['retained_duration_s'],.01)

    def test_empty_schema_and_conservation(self):
        table, rejected, dup, segments, stats=clean_records([{},row(float('inf'))])
        self.assertEqual(len(table),0)
        self.assertEqual(len(rejected),2)
        self.assertIn('timestamp_ms',table.column_names)

if __name__=='__main__': unittest.main()

class CameraTest(unittest.TestCase):
    def test_no_future_frames_and_partial_view_retained(self):
        import tempfile
        from pathlib import Path
        import pyarrow.parquet as pq
        from clean import camera_tables
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scene=root/'source'; out=root/'out'; out.mkdir()
            cam=scene/'cam_043322070878'; cam.mkdir(parents=True)
            np.save(cam/'timestamps.npy',{'color':[100,200]})
            (cam/'color.mp4').touch()
            table,*_=clean_records([row(90),row(100),row(110),row(300)])
            result=camera_tables(scene,table,out,1,False)
            actual=pq.read_table(out/'camera_alignment.parquet').to_pydict()
            self.assertEqual(actual['eye_in_hand_raw_frame'],[-1,0,0,1])
            self.assertEqual(actual['eye_in_hand_timestamp_ms'],[None,100,100,200])
            self.assertEqual(actual['fresh_view_count_age150'],[0,1,1,1])
            self.assertFalse(any(actual['all_three_have_past']))
            self.assertEqual(result['coverage']['partial_views_age150']['1']['temporal_rows'],3)

class SelectionTest(unittest.TestCase):
    def test_joint_coverage_beats_total_frame_count(self):
        import tempfile
        from pathlib import Path
        from clean import camera_tables
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); scene=root/'source'; out=root/'out'; out.mkdir()
            for name, times in {'043322070878':[100,110,120], 'many_frames_bad_overlap':list(range(10)),
                                'good_a':[100,110,120], 'good_b':[100,110,120]}.items():
                cam=scene/('cam_'+name);cam.mkdir(parents=True)
                np.save(cam/'timestamps.npy',{'color':times});(cam/'color.mp4').touch()
            table,*_=clean_records([row(t) for t in [100,110,120]])
            result=camera_tables(scene,table,out,1,False)
            self.assertEqual(set(result['roles'].values()),{'cam_043322070878','cam_good_a','cam_good_b'})
            self.assertEqual(result['selection']['score'][0],3)

class VisualExportTest(unittest.TestCase):
    def test_visual_drop_splits_without_compressing_time(self):
        import pyarrow as pa
        from clean import retain_visual_segments
        table,*_=clean_records([row(t) for t in [0,10,20,30,40,100]])
        alignment=table.select(['source_record','timestamp_ms','segment_id']).append_column(
            'decoded_nonblack_age150_skew100',pa.array([True,True,False,True,True,True]))
        kept, cameras, segments, rejected=retain_visual_segments(table,alignment)
        self.assertEqual(kept['timestamp_ms'].to_pylist(),[0,10,30,40,100])
        self.assertEqual(kept['segment_id'].to_pylist(),[0,0,1,1,2])
        self.assertEqual(rejected,[2])
        self.assertAlmostEqual(sum(s['duration_s'] for s in segments),.02)
        self.assertEqual(kept['segment_id'].to_pylist(),cameras['segment_id'].to_pylist())

    def test_all_visual_invalid_exports_empty(self):
        import pyarrow as pa
        from clean import retain_visual_segments
        table,*_=clean_records([row(0),row(10)])
        alignment=table.select(['source_record','timestamp_ms','segment_id']).append_column(
            'decoded_nonblack_age150_skew100',pa.array([False,False]))
        kept,cameras,segments,rejected=retain_visual_segments(table,alignment)
        self.assertEqual(len(kept),0)
        self.assertEqual(segments,[])
        self.assertEqual(rejected,[0,1])

class ShardingTest(unittest.TestCase):
    def test_shards_partition_without_overlap(self):
        from parallel_run import shard_items
        items=list(range(12776))
        shards=[shard_items(items,s,4) for s in range(4)]
        combined=[x for group in shards for x in group]
        self.assertEqual(len(combined),len(set(combined)))
        self.assertEqual(sorted(combined),items)
