import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from rot6d import pose_wxyz_to_rot6d,rot6d_to_matrix

class Rot6DTest(unittest.TestCase):
    def test_layout_z90(self):
        pose=np.array([[1,2,3,np.sqrt(.5),0,0,np.sqrt(.5)]])
        actual=pose_wxyz_to_rot6d(pose)
        np.testing.assert_allclose(actual,[[1,2,3,0,1,0,-1,0,0]],atol=1e-14)
        np.testing.assert_allclose(rot6d_to_matrix(actual[:,3:])[0]@[1,0,0],[0,1,0],atol=1e-14)

    def test_random_and_antipodal_roundtrip(self):
        rotations=Rotation.random(1000,random_state=41);q=rotations.as_quat()[:,[3,0,1,2]]
        p=np.c_[np.zeros((1000,3)),q]
        np.testing.assert_allclose(rot6d_to_matrix(pose_wxyz_to_rot6d(p)[:,3:]),rotations.as_matrix(),atol=1e-14)
        p[:,3:]*=-1
        np.testing.assert_allclose(rot6d_to_matrix(pose_wxyz_to_rot6d(p)[:,3:]),rotations.as_matrix(),atol=1e-14)

    def test_empty_and_degenerate(self):
        self.assertEqual(pose_wxyz_to_rot6d(np.empty((0,7))).shape,(0,9))
        with self.assertRaises(ValueError):pose_wxyz_to_rot6d(np.zeros((1,7)))
        with self.assertRaises(ValueError):rot6d_to_matrix(np.array([[1,0,0,2,0,0]]))

if __name__=='__main__':unittest.main()

class AsyncAdapterTest(unittest.TestCase):
    def test_force_and_frame_metadata_preserved(self):
        from rot6d_readers import Rot6DDataset
        pose=np.tile([1,2,3,1,0,0,0],(20,1));force=np.arange(120).reshape(20,6)
        sample={'history':np.c_[pose,force],'target':np.c_[pose,force],
            'task':'Pose: xyz/wxyz','reference_pose':pose[0],'provenance':{'normalized':False},
            'history_right_source_time':np.arange(20)}
        result=Rot6DDataset([sample])[0]
        self.assertEqual(result['history'].shape,(20,15))
        np.testing.assert_array_equal(result['history'][:,9:],force)
        np.testing.assert_array_equal(result['reference_pose'],pose[0])
        np.testing.assert_array_equal(result['history_right_source_time'],sample['history_right_source_time'])
        self.assertIn('rot6D_columns',result['task'])

    def test_reject_normalized_quaternions(self):
        from rot6d_readers import Rot6DDataset
        with self.assertRaises(ValueError):Rot6DDataset([{'provenance':{'normalized':True}}])[0]
