# Flexiv SDK method names use CamelCase.
# ruff: noqa: N802

import threading

import numpy as np
import pytest

from deployment.client import run_controller
from deployment.protocol import HORIZON, LOOPBACK, SLOT_NS
from deployment.runtime import FixedSlots
from deployment.serve import PolicyService, create_server


class MockPolicy:
    cameras = ("camera_1", "camera_2", "camera_3")
    identity = {}
    pose = np.array([0, 0, 0, 1, 0, 0, 0], np.float32)

    def __init__(self, hand_dim):
        self.hand_dim = hand_dim
        self.received_hands = []
        self.prepared_requests = 0

    def observation_inputs(self, images, pose, hand):
        return hand.copy()

    def infer_sys1(self, images, pose, hand, observed, *, prepared=None):
        if prepared is not None:
            self.prepared_requests += 1
            hand = prepared
        self.received_hands.append(hand.copy())
        return observed, np.ones((HORIZON, self.hand_dim), np.float32)

    def infer_sys0(self, cache, poses, wrench, decision):
        assert cache < decision
        return np.tile(self.pose, (HORIZON, 1)), np.zeros((HORIZON, 6), np.float32)


@pytest.mark.parametrize(("hand", "hand_dim"), [("revo2", 6), ("wuji", 20)])
def test_mock_station_uses_same_local_transport_and_executes(hand, hand_dim):
    policy = MockPolicy(hand_dim)
    config = {
        "hand": hand,
        "cameras": list(policy.cameras),
        "hardware": {"width": 16, "height": 16},
    }
    with create_server(PolicyService(policy), 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            address = f"ws://{LOOPBACK}:{server.socket.getsockname()[1]}"
            counts = run_controller(config, address, mock=True, duration=1.2)
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert not thread.is_alive()
    assert counts["sys1"] >= 3
    assert counts["plans"] >= 3
    assert policy.prepared_requests >= 3
    np.testing.assert_array_equal(policy.received_hands[0], np.zeros(hand_dim))
    assert any(np.array_equal(target, np.ones(hand_dim)) for target in policy.received_hands)


def test_fixed_slots_skip_missed_decisions():
    origin = 1_000_000_000
    clock = FixedSlots(origin, max_lateness_ns=5_000_000)
    assert clock.take(origin - 1) is None
    assert clock.take(origin).index == 0
    assert clock.take(origin + 3 * SLOT_NS + 8_000_000) is None
    assert clock.skipped == 3
    assert clock.take(origin + 4 * SLOT_NS).group == 1


def test_revo2_uses_sdk_serial_and_releases_lease(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from deployment.hardware.devices import Revo2Hand

    port = tmp_path / "serial"
    port.touch()
    monkeypatch.setattr("deployment.hardware.devices.tempfile.gettempdir", lambda: str(tmp_path))
    calls = []

    class Context:
        async def set_finger_unit_mode(self, slave, mode):
            calls.append(("mode", slave, mode))

        async def get_motor_status(self, slave):
            return SimpleNamespace(positions=[slave] * 6)

        async def set_finger_positions_and_speeds(self, slave, positions, speeds):
            calls.append(("command", slave, positions, speeds))

        async def set_finger_speeds(self, slave, speeds):
            calls.append(("stop", slave, speeds))

    async def detect(*, scan_all, port):
        assert scan_all
        return [SimpleNamespace(port_name=port, slave_id=7, hardware_type="Revo2")]

    async def connect(device):
        assert device.port_name == str(port)
        return Context()

    async def close(context):
        calls.append(("close", context))

    sdk = SimpleNamespace(
        auto_detect=detect,
        init_from_detected=connect,
        close_device_handler=close,
        FingerUnitMode=SimpleNamespace(Normalized="normalized"),
    )
    monkeypatch.setitem(sys.modules, "bc_stark_sdk", SimpleNamespace(main_mod=sdk))
    hand = Revo2Hand(port, 7)
    try:
        np.testing.assert_array_equal(hand.read_qpos(), [7] * 6)
        with pytest.raises(RuntimeError, match="already in use"):
            Revo2Hand(port, 7)
        hand.command([-1, 1001, 3.1, 4.0, 5.0, 6.0])
    finally:
        hand.close()
    assert calls[0] == ("mode", 7, "normalized")
    assert calls[1] == ("command", 7, [0, 1000, 3, 4, 5, 6], [1000] * 6)
    assert calls[2] == ("stop", 7, [0] * 6)
    Revo2Hand(port, 7).close()


def test_wuji_native_joint_order_and_limits(monkeypatch):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace

    from deployment.hardware.devices import WujiHand

    calls = []
    measured = np.arange(20, dtype=np.float64).reshape(5, 4)

    class Hand:
        def write_joint_enabled(self, enabled):
            calls.append(enabled)

        @contextmanager
        def realtime_controller(self, *, enable_upstream, filter):
            assert enable_upstream and filter == 5.0
            yield SimpleNamespace(
                get_joint_actual_position=lambda: measured,
                set_joint_target_position=calls.append,
            )
            calls.append("controller closed")

    sdk = SimpleNamespace(Hand=Hand, filter=SimpleNamespace(LowPass=lambda cutoff_freq: cutoff_freq))
    monkeypatch.setitem(sys.modules, "wujihandpy", sdk)
    monkeypatch.setattr("deployment.hardware.devices.time.sleep", lambda _: None)
    hand = WujiHand(np.zeros(20), np.full(20, 8))
    try:
        np.testing.assert_array_equal(hand.read_qpos(), measured.ravel())
        hand.command(measured.ravel())
    finally:
        hand.close()
    assert calls[0] is True
    np.testing.assert_array_equal(calls[1], np.minimum(measured, 8))
    assert calls[2:] == ["controller closed", False]


@pytest.mark.parametrize("mode", ["joint-position", "cartesian-impedance"])
def test_flexiv_control_modes_and_cleanup(monkeypatch, mode):
    import sys
    from types import SimpleNamespace

    from deployment.hardware import arm

    calls = []
    pose = np.array([0, 0, 0, 1, 0, 0, 0], np.float32)
    rdk_mode = SimpleNamespace(
        IDLE="idle", NRT_JOINT_POSITION="joint", NRT_CARTESIAN_MOTION_FORCE="impedance"
    )

    class Robot:
        def __init__(self, serial):
            assert serial == "sample"

        def fault(self):
            return False

        def Enable(self):
            pass

        def operational(self):
            return True

        def SwitchMode(self, value):
            calls.append(value)

        def states(self):
            return SimpleNamespace(q=[0.0] * 7, tcp_pose=pose, flange_pose=pose, ext_wrench_in_tcp=[0.0] * 6)

        def info(self):
            return SimpleNamespace(q_min=[-2.0] * 7, q_max=[2.0] * 7, dq_max=[1.0] * 7, K_x_nom=[1.0] * 6)

        def SetForceControlAxis(self, values):
            assert not any(values)

        def SetCartesianImpedance(self, values):
            assert len(values) == 6

        def SetMaxContactWrench(self, values):
            assert len(values) == 6

        def SendJointPosition(self, positions, *_):
            calls.append(("joints", positions))

        def SendCartesianMotionForce(self, target, wrench, **_):
            assert not any(wrench)
            calls.append(("pose", target))

        def Stop(self):
            calls.append("stop")

        def stopped(self):
            return True

    def solver(serial, *, timeout_ms):
        assert mode == "joint-position" and serial == "sample" and timeout_ms == 20
        return SimpleNamespace(
            reachable=lambda *_: (True, [0.01] * 7), close=lambda: calls.append("ik closed")
        )

    monkeypatch.setitem(sys.modules, "flexivrdk", SimpleNamespace(Robot=Robot, Mode=rdk_mode))
    monkeypatch.setattr(arm, "ProcessIK", solver)
    device = arm.FlexivArm("sample", control_mode=mode)
    try:
        np.testing.assert_allclose(device.read_tool_tcp_pose([0, 0, 0]), pose)
        with pytest.raises(RuntimeError, match="calibration mismatch"):
            device.read_tool_tcp_pose([0, 0, 0.1])
        device.prepare_cartesian_motion()
        device.send_cartesian_motion_target(pose, max_linear_velocity=0.05, max_angular_velocity=0.25)
        device.stop_motion()
    finally:
        device.close()
    if mode == "joint-position":
        assert calls == ["joint", ("joints", [0.01] * 7), "stop", "ik closed"]
    else:
        assert calls == ["impedance", ("pose", pose.tolist()), "stop"]
