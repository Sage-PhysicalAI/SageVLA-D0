"""RealSense, Revo2 and Wuji adapters for the SDK-owning threads."""

import asyncio
import fcntl
import hashlib
import os
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..protocol import array


class Revo2Hand:
    """Read and command six normalized joint positions through the Stark SDK."""

    def __init__(self, port, slave_id):
        from bc_stark_sdk import main_mod as sdk

        path = Path(port).resolve(strict=True)
        if not os.access(path, os.R_OK | os.W_OK):
            raise PermissionError(f"Revo2 serial device must be readable and writable: {path}")
        self.slave_id = int(slave_id)
        with ExitStack() as resources:
            identity = hashlib.sha256(os.fsencode(path)).hexdigest()
            lock_path = Path(tempfile.gettempdir()) / f"sagevla-d0-revo2-{identity}.lock"
            fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            resources.callback(os.close, fd)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Revo2 serial device is already in use: {path}") from exc
            self.loop = asyncio.new_event_loop()
            resources.callback(self.loop.close)
            self.context = self.loop.run_until_complete(self._connect(sdk, str(path)))
            resources.callback(lambda: self.loop.run_until_complete(sdk.close_device_handler(self.context)))
            self.loop.run_until_complete(
                self.context.set_finger_unit_mode(self.slave_id, sdk.FingerUnitMode.Normalized)
            )
            resources.callback(self._stop)
            self.resources = resources.pop_all()

    async def _connect(self, sdk, port):
        devices = await sdk.auto_detect(scan_all=True, port=port)
        matches = [
            device
            for device in devices
            if Path(device.port_name).resolve() == Path(port) and device.slave_id == self.slave_id
        ]
        if len(matches) != 1 or "Revo2" not in str(matches[0].hardware_type):
            raise RuntimeError(f"Expected one Revo2 on {port} with slave ID {self.slave_id}")
        return await sdk.init_from_detected(matches[0])

    def read_qpos(self):
        status = self.loop.run_until_complete(self.context.get_motor_status(self.slave_id))
        positions = array(status.positions, (6,)).astype(np.float32)
        if np.any((positions < 0) | (positions > 1000)):
            raise ValueError("Revo2 observations must be within 0..1000")
        return positions

    def command(self, target):
        positions = np.rint(np.clip(array(target, (6,)), 0, 1000)).astype(int).tolist()
        self.loop.run_until_complete(
            self.context.set_finger_positions_and_speeds(self.slave_id, positions, [1000] * 6)
        )

    def _stop(self):
        self.loop.run_until_complete(self.context.set_finger_speeds(self.slave_id, [0] * 6))

    def close(self):
        self.resources.close()


class WujiHand:
    """Read and command the native five-by-four joint positions in radians."""

    def __init__(self, lower, upper):
        import wujihandpy

        self.lower = array(lower, (20,))
        self.upper = array(upper, (20,))
        if not (self.lower < self.upper).all():
            raise ValueError("Wuji joint limits must increase")
        with ExitStack() as resources:
            self.hand = wujihandpy.Hand()
            resources.callback(self.hand.write_joint_enabled, False)
            self.hand.write_joint_enabled(True)
            time.sleep(0.5)
            self.controller = resources.enter_context(
                self.hand.realtime_controller(
                    enable_upstream=True, filter=wujihandpy.filter.LowPass(cutoff_freq=5.0)
                )
            )
            self.resources = resources.pop_all()

    def read_qpos(self):
        return array(self.controller.get_joint_actual_position(), (5, 4)).astype(np.float32).reshape(-1)

    def command(self, target):
        target = np.clip(array(target, (20,)), self.lower, self.upper)
        self.controller.set_joint_target_position(target.astype(np.float32).reshape(5, 4))

    def close(self):
        self.resources.close()


class RealSenseCameras:
    """Read one RGB frame for each configured model camera role."""

    def __init__(self, serials, *, width, height):
        import pyrealsense2 as rs

        self.pipelines = {}
        with ExitStack() as resources:
            for role, serial in serials.items():
                pipeline = rs.pipeline()
                config = rs.config()
                config.enable_device(serial)
                config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, 30)
                pipeline.start(config)
                resources.callback(pipeline.stop)
                self.pipelines[role] = pipeline
            self.resources = resources.pop_all()

    def read(self):
        images = {}
        for role, pipeline in self.pipelines.items():
            color = pipeline.wait_for_frames().get_color_frame()
            if not color:
                raise RuntimeError(f"Missing RealSense color frame for {role}")
            images[role] = np.asanyarray(color.get_data())[:, :, ::-1].copy()
        return images

    def close(self):
        self.resources.close()
