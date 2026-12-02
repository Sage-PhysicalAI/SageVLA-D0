import unittest
from pathlib import Path
import tempfile
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation
from clean import SCHEMA
from resample_100hz import interpolate,build_table,matrix

class ResampleTest(unittest.TestCase):
    def test_linear_xyz_force_and_slerp(self):
        pose=np.array([[0,0,0,1,0,0,0],[2,0,0,0,0,0,1]],float)
        p,f,l,r,a=interpolate([0,20],pose,np.array([[0]*6,[4]*6]),[0,10,20])
        np.testing.assert_allclose(p[:,0],[0,1,2]);np.testing.assert_allclose(f[:,0],[0,2,4])
        np.testing.assert_allclose(p[1,3:],[np.sqrt(.5),0,0,np.sqrt(.5)],atol=1e-12)
        np.testing.assert_allclose(Rotation.from_quat(p[1,[4,5,6,3]]).apply([1,0,0]),[0,1,0],atol=1e-12)

    def test_antipodal_quaternions_do_not_spin(self):
        pose=np.array([[0,0,0,1,0,0,0],[0,0,0,-1,0,0,0]],float)
        p,*_=interpolate([0,20],pose,np.zeros((2,6)),[10])
        np.testing.assert_allclose(p[0,3:],[1,0,0,0])

    def test_no_extrapolation_and_bounded_causal_hold(self):
        pose=np.array([[0,0,0,1,0,0,0],[2,0,0,1,0,0,0]],float)
        with self.assertRaises(ValueError):interpolate([0,20],pose,np.zeros((2,6)),[30])
        p,*_=interpolate([0,20],pose,np.zeros((2,6)),[30],True)
        self.assertEqual(p[0,0],2)
        with self.assertRaises(ValueError):interpolate([0,20],pose,np.zeros((2,6)),[51],True)

    def test_segment_gaps_and_new_grid_camera_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            # At 149 and 169ms all source rows are fresh; at 159ms frame 0 is stale until 169ms.
            for role in ['eye_in_hand','cam_1','cam_2']:
                pq.write_table(pa.table({'timestamp_ms':[0,169,1000], 'decoded_nonblack':[True]*3}),root/f'{role}_frames.parquet')
            rows=[{'source_record':i,'timestamp_ms':t,'segment_id':sid,'tcp_native':[t,0,0,1,0,0,0],
                   'wrench_native_base_zeroed':[float(t)]*6} for i,(t,sid) in enumerate([(149,0),(169,0),(1000,1),(1020,1)])]
            table,segments,windows,stats=build_table(pa.Table.from_pylist(rows,schema=SCHEMA),root)
            self.assertEqual(table['timestamp_ms'].to_pylist(),[149,169,1000,1010,1020])
            self.assertEqual(table['segment_id'].to_pylist(),[0,1,2,2,2])
            self.assertEqual(stats['camera_rejected_grid_rows'],1)
            self.assertEqual(stats['interpolated_rows'],1)

    def test_empty_input(self):
        table,*_=build_table(pa.Table.from_pylist([],schema=SCHEMA),Path('/unused'))
        self.assertEqual(len(table),0)
        self.assertEqual(matrix(table,'tcp_xyz_wxyz',7).shape,(0,7))

if __name__=='__main__':unittest.main()

class CausalityTest(unittest.TestCase):
    def test_future_sensor_values_cannot_change_history(self):
        from read_100hz import causal_history
        def native(future_value):
            return pa.Table.from_pylist([{'source_record':i,'timestamp_ms':t,'segment_id':0,
                'tcp_native':[v,0,0,1,0,0,0],'wrench_native_base_zeroed':[v]*6}
                for i,(t,v) in enumerate([(0,0.),(12,1.),(24,future_value)])],schema=SCHEMA)
        p1,f1,l,r=causal_history(native(2.),20,np.array([0,10,20]),0,0)
        p2,f2,_,_=causal_history(native(999.),20,np.array([0,10,20]),0,0)
        np.testing.assert_array_equal(p1,p2);np.testing.assert_array_equal(f1,f2)
        self.assertTrue(np.all(r<=20));self.assertEqual(p1[-1,0],1.)
