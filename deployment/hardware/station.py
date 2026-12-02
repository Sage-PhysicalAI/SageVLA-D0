"""Build and own the observation and execution lanes for real or mock devices."""

import threading
import time
from contextlib import ExitStack, contextmanager

import numpy as np

from ..execution import ArmExecutor, MeasuredHand
from ..observations import CameraSampler, PairedStateSampler, StateHistory
from ..protocol import array

HAND_DIM = {"revo2": 6, "wuji": 20}


def device_factories(config, *, mock):
    kind, roles = config["hand"], config["cameras"]
    hand_dim = HAND_DIM[kind]
    settings = config.get("hardware", {})
    image_settings = {"width": settings.get("width", 640), "height": settings.get("height", 360)}
    if mock:
        return MockArm, lambda: MockHand(hand_dim), lambda: MockCameras(roles, **image_settings)

    from .arm import FlexivArm
    from .devices import RealSenseCameras, Revo2Hand, WujiHand

    serials = settings["camera_serials"]
    if set(serials) != set(roles) or len(set(serials.values())) != 3 or not all(serials.values()):
        raise ValueError("Expected one distinct physical camera serial for each model role")
    tool_offset = array(settings["tcp_offset_meters"], (3,))
    hand_options = settings["hand"]

    def arm():
        device = FlexivArm(
            settings["robot_serial"],
            tool_name=settings["tool_name"],
            control_mode=settings.get("arm_control_mode", "joint-position"),
        )
        try:
            device.read_tool_tcp_pose(tool_offset)
        except BaseException:
            device.close()
            raise
        return device

    hand = {
        "revo2": lambda: Revo2Hand(hand_options["port"], hand_options["slave_id"]),
        "wuji": lambda: WujiHand(hand_options["lower_rad"], hand_options["upper_rad"]),
    }[kind]
    return arm, hand, lambda: RealSenseCameras(serials, **image_settings)


@contextmanager
def motion_devices(config, mailbox, *, mock):
    arm_factory, hand_factory, camera_factory = device_factories(config, mock=mock)
    with ExitStack() as stack:
        arm = arm_factory()
        stack.callback(arm.close)
        history = StateHistory()
        state = PairedStateSampler(arm, history)
        cameras = CameraSampler(camera_factory)
        hand = MeasuredHand(hand_factory, mailbox)
        motion = ArmExecutor(arm, history, mailbox)
        for worker in (state, cameras):
            stack.callback(worker.close)
            worker.start()
        if not mock:
            stack.callback(arm.stop_motion)
        for worker in (hand, motion):
            stack.callback(worker.close)
            worker.start()
        hand.enable(time.monotonic_ns())
        yield history, cameras, hand, motion


class MockArm:
    def __init__(self):
        self.pose = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        self.lock = threading.Lock()

    def read_joint_tcp_pose_and_wrench(self):
        with self.lock:
            return np.zeros(7, np.float32), self.pose.copy(), np.zeros(6, np.float32)

    def prepare_cartesian_motion(self):
        pass

    def send_cartesian_motion_target(self, target, **_limits):
        with self.lock:
            self.pose = target.copy()

    def close(self):
        pass


class MockHand:
    def __init__(self, hand_dim):
        self.target = np.zeros(hand_dim, np.float32)

    def read_qpos(self):
        return self.target.copy()

    def command(self, target):
        self.target = array(target, self.target.shape).copy()

    def close(self):
        pass


class MockCameras:
    def __init__(self, roles, *, width, height):
        self.images = {role: np.zeros((height, width, 3), dtype=np.uint8) for role in roles}

    def read(self):
        time.sleep(1 / 30)
        return self.images

    def close(self):
        pass
