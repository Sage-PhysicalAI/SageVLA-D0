"""Flexiv state and motion, with isolated IK for joint-position control."""

import threading
import time
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..protocol import array
from .geometry import pose_array, rotation
from .joint_position import CartesianJointPosition, ProcessIK, validate_options

ARM_DIM = 7
FORCE_DIM = 6
MAX_CONTACT_WRENCH = [65.0, 65.0, 65.0, 5.0, 5.0, 5.0]


class FlexivArm:
    """Read actual Flexiv state and stream bounded TCP targets."""

    def __init__(
        self,
        robot_sn: str,
        *,
        tool_name: str | None = None,
        impedance_scale: float = 1.0,
        control_mode: str = "joint-position",
        joint_max_velocity: float = 0.2,
        joint_max_acceleration: float = 1.5,
        ik_max_joint_step: float = 0.1,
        ik_max_time_ms: float = 20.0,
    ) -> None:
        validate_options(
            control_mode=control_mode,
            joint_max_velocity=joint_max_velocity,
            joint_max_acceleration=joint_max_acceleration,
            ik_max_joint_step=ik_max_joint_step,
            ik_max_time_ms=ik_max_time_ms,
        )
        try:
            import flexivrdk
        except ImportError as exc:  # pragma: no cover - requires robot host
            raise ImportError("Flexiv RDK is required for arm control") from exc

        self._robot_io_lock = threading.RLock()
        self._joint_command_lock = threading.Lock()
        self._ik_solver = None
        self._sdk = flexivrdk
        self._robot = flexivrdk.Robot(robot_sn)
        self._mode = flexivrdk.Mode
        self._current_mode: Any | None = None
        self._cartesian_motion_prepared = False
        self._impedance_scale = float(impedance_scale)
        self._control_mode = control_mode
        self._ik_solver_factory = lambda: ProcessIK(robot_sn, timeout_ms=ik_max_time_ms)
        self._joint_position_options = {
            "max_velocity": joint_max_velocity,
            "max_acceleration": joint_max_acceleration,
            "max_joint_step": ik_max_joint_step,
            "max_ik_time_ms": ik_max_time_ms,
            "contact_wrench": MAX_CONTACT_WRENCH,
        }
        self._ensure_operational()
        if tool_name is not None:
            self.select_tool(tool_name)

    @staticmethod
    def _qpos_from_states(states: Any) -> np.ndarray:
        qpos = np.array(states.q, dtype=np.float32, copy=True).reshape(-1)
        if qpos.size != ARM_DIM or not np.isfinite(qpos).all():
            raise ValueError(f"Expected {ARM_DIM} Flexiv joints, got {qpos.size}")
        return qpos

    @staticmethod
    def _wrench_from_states(states: Any) -> np.ndarray:
        wrench = np.array(states.ext_wrench_in_tcp, dtype=np.float32, copy=True).reshape(-1)
        if wrench.size != FORCE_DIM or not np.isfinite(wrench).all():
            raise ValueError(f"Flexiv ext_wrench_in_tcp must contain {FORCE_DIM} finite values")
        return wrench

    def read_joint_tcp_pose_and_wrench(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Read actual joints, TCP pose and TCP wrench from one RDK state."""

        with self._robot_io_lock:
            states = self._robot.states()
            return (
                self._qpos_from_states(states),
                pose_array(states.tcp_pose),
                self._wrench_from_states(states),
            )

    def select_tool(self, tool_name: str) -> None:
        """Select the RDK tool used for collection-side force compensation."""

        if not tool_name:
            raise ValueError("Flexiv tool name must not be empty")
        self._switch_mode(self._mode.IDLE)
        self._tool = self._sdk.Tool(self._robot)
        self._tool.Switch(tool_name)
        if self._tool.name() != tool_name:
            raise RuntimeError(
                f"Failed to select Flexiv tool {tool_name!r}; active tool is {self._tool.name()!r}"
            )

    def read_tool_tcp_pose(
        self,
        tcp_offset_meters: Any,
        *,
        position_tolerance: float = 0.005,
        rotation_tolerance: float = 0.05,
    ) -> np.ndarray:
        """Read the configured TCP only after verifying the tool calibration."""

        with self._robot_io_lock:
            return self._tcp_pose_from_states(
                self._robot.states(),
                tcp_offset_meters,
                position_tolerance=position_tolerance,
                rotation_tolerance=rotation_tolerance,
            )

    @staticmethod
    def _tcp_pose_from_states(
        states: Any,
        tcp_offset_meters: Any,
        *,
        position_tolerance: float = 0.005,
        rotation_tolerance: float = 0.05,
    ) -> np.ndarray:
        flange_pose = pose_array(states.flange_pose)
        tcp_pose = pose_array(states.tcp_pose)
        flange_rotation = rotation(flange_pose)
        expected_position = flange_pose[:3] + flange_rotation.apply(array(tcp_offset_meters, (3,)))
        position_error = np.linalg.norm(tcp_pose[:3] - expected_position)
        rotation_error = (flange_rotation.inv() * rotation(tcp_pose)).magnitude()
        if position_error > position_tolerance or rotation_error > rotation_tolerance:
            raise RuntimeError(
                "Flexiv tool TCP calibration mismatch: "
                f"position_error={position_error:.4f} m, rotation_error={rotation_error:.4f} rad"
            )
        return tcp_pose

    def _prepare_cartesian_motion_locked(self) -> None:
        if self._control_mode == "joint-position":
            self._prepare_joint_position_motion_locked()
            return
        self._cartesian_motion_prepared = False
        self._switch_mode(self._mode.NRT_CARTESIAN_MOTION_FORCE)
        self._robot.SetForceControlAxis([False] * 6)
        stiffness = np.asarray(self._robot.info().K_x_nom) * self._impedance_scale
        self._robot.SetCartesianImpedance(stiffness.tolist())
        self._robot.SetMaxContactWrench(MAX_CONTACT_WRENCH)
        self._cartesian_motion_prepared = True

    def _prepare_joint_position_motion_locked(self) -> None:
        if not self._cartesian_motion_prepared or self._current_mode != self._mode.NRT_JOINT_POSITION:
            # Resolve SDK/license availability before switching control modes.
            if self._ik_solver is None:
                self._ik_solver = self._ik_solver_factory()
            try:
                self._switch_mode(self._mode.NRT_JOINT_POSITION)
                generation = object()
                self._joint_position_generation = generation
                self._joint_position_controller = CartesianJointPosition(
                    self._robot,
                    self._ik_solver,
                    **self._joint_position_options,
                    command_guard=lambda: self._joint_position_command_guard(generation),
                )
            except Exception:
                self._cartesian_motion_prepared = False
                self._current_mode = None
                try:
                    self._robot.Stop()
                finally:
                    self._ik_solver.close()
                    self._ik_solver = None
                raise
            self._cartesian_motion_prepared = True

    @contextmanager
    def _joint_position_command_guard(self, generation):
        with self._robot_io_lock:
            if (
                not self._cartesian_motion_prepared
                or self._current_mode != self._mode.NRT_JOINT_POSITION
                or self._joint_position_generation is not generation
            ):
                raise RuntimeError("Joint-position session changed during IK; target not sent")
            yield

    def _send_joint_position_tcp(self, target, **limits) -> None:
        # Caller serializes target/seed progression with _joint_command_lock,
        # but DOES NOT hold the state-read lock while waiting for the IK child.
        try:
            self._joint_position_controller.send(target, **limits)
        except Exception:
            # Never continue toward the previous target after a rejected IK or
            # a contact-limit violation, and never fall back to impedance.
            with self._robot_io_lock:
                self._cartesian_motion_prepared = False
                self._current_mode = None
                self._robot.Stop()
            raise

    def prepare_cartesian_motion(self) -> None:
        """Configure one exclusively owned high-rate position-only session."""
        with self._robot_io_lock:
            self._prepare_cartesian_motion_locked()

    def send_cartesian_motion_target(
        self,
        target: Any,
        *,
        max_linear_velocity: float,
        max_angular_velocity: float,
        max_linear_acceleration: float = 0.5,
        max_angular_acceleration: float = 1.0,
    ) -> None:
        """Send a target without repeating static RDK configuration at 120Hz."""
        target_pose = pose_array(target)
        limits = [
            max_linear_velocity,
            max_angular_velocity,
            max_linear_acceleration,
            max_angular_acceleration,
        ]
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError("Cartesian motion limits must be finite and positive")
        if self._control_mode == "joint-position":
            with self._joint_command_lock:
                with self._robot_io_lock:
                    if (
                        not self._cartesian_motion_prepared
                        or self._current_mode != self._mode.NRT_JOINT_POSITION
                    ):
                        raise RuntimeError("Prepare Cartesian motion before streaming targets")
                self._send_joint_position_tcp(
                    target_pose,
                    max_linear_velocity=max_linear_velocity,
                    max_angular_velocity=max_angular_velocity,
                    max_linear_acceleration=max_linear_acceleration,
                    max_angular_acceleration=max_angular_acceleration,
                )
            return
        with self._robot_io_lock:
            if (
                not self._cartesian_motion_prepared
                or self._current_mode != self._mode.NRT_CARTESIAN_MOTION_FORCE
            ):
                raise RuntimeError("Prepare Cartesian motion before streaming targets")
            self._robot.SendCartesianMotionForce(
                target_pose.tolist(),
                [0.0] * 6,
                velocity=[0.0] * 6,
                max_linear_vel=float(max_linear_velocity),
                max_angular_vel=float(max_angular_velocity),
                max_linear_acc=float(max_linear_acceleration),
                max_angular_acc=float(max_angular_acceleration),
            )

    def stop_motion(self, *, timeout: float = 3.0) -> None:
        """Cancel residual motion after the slow/fast command workers exit."""
        with self._robot_io_lock:
            self._cartesian_motion_prepared = False
            self._current_mode = None
            self._robot.Stop()
            deadline = time.monotonic() + timeout
            while not self._robot.stopped():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Flexiv did not stop after the run")
                time.sleep(0.01)

    def close(self) -> None:
        try:
            if self._control_mode == "joint-position" and self._current_mode == self._mode.NRT_JOINT_POSITION:
                self.stop_motion()
        finally:
            if self._ik_solver is not None:
                self._ik_solver.close()
                self._ik_solver = None

    def _ensure_operational(self) -> None:
        if self._robot.fault():
            self._robot.ClearFault()
            if self._robot.fault():
                raise RuntimeError("Flexiv fault cannot be cleared")
        self._robot.Enable()
        deadline = time.monotonic() + 10.0
        while not self._robot.operational():
            if time.monotonic() >= deadline:
                raise TimeoutError("Flexiv did not become operational")
            time.sleep(0.1)

    def _switch_mode(self, mode: Any) -> None:
        if mode != self._current_mode:
            self._cartesian_motion_prepared = False
            self._robot.SwitchMode(mode)
            self._current_mode = mode
