import numpy as np
from scipy.spatial.transform import Rotation
import pytest
import torch

from guidance import trajectory
from windows import grouped


@pytest.mark.parametrize("rate", [10, 15, 30])
def test_source_trajectory_samples_match_physical_time(rate):
    # Constant linear/angular velocity exercises the observation-time identity knot,
    # column order, quaternion convention, and each source's native time base.
    times = np.arange(1, 51) / rate
    rot = Rotation.from_rotvec(np.c_[times, times * 0, times * 0] * 0.4).as_matrix()
    native = np.c_[times, times * 0, times * 0, rot[:, :, 0], rot[:, :, 1]]
    mean, scale = np.full((1, 9), 0.25), np.full((1, 9), 2.0)
    actions = torch.zeros(1, 50, 98)
    actions[0, :, 25:34] = torch.tensor((native - mean) / scale)
    result = trajectory(actions, mean, scale, [rate])[0, :, 25:32].numpy()
    query = np.arange(1, 51) / 30
    np.testing.assert_allclose(result[:, 0], query, atol=1e-6)
    np.testing.assert_allclose(
        Rotation.from_quat(result[:, 3:], scalar_first=True).as_rotvec()[:, 0], query * 0.4, atol=1e-6
    )


def test_later_force_cannot_enter_first_decision_history():
    times = np.arange(-100, 101) / 100
    poses = np.zeros((len(times), 7))
    poses[:, 3] = 1
    force = np.zeros((len(times), 6))
    history, future, refs = grouped((times, poses), (times, force), 0.011, 0.011)
    force[times > 0.1] = 1
    other, changed, other_refs = grouped((times, poses), (times, force), 0.011, 0.011)
    np.testing.assert_array_equal(history[0], other[0])
    np.testing.assert_array_equal(refs, other_refs)
    assert np.any(future[0] != changed[0])
    assert other[-1, -1, 7] == 1
