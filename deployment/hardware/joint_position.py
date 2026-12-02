"""TCP targets executed by the RDK joint-position controller, using server IK.

Model.reachable solves for the selected tool's TCP (world XYZ, wxyz), with
orientation constrained. It is a blocking RPC; its cost must be measured before
using this backend at 120 Hz. No implicit fallback to impedance is allowed.
"""

import multiprocessing
import time
from contextlib import nullcontext, suppress

import numpy as np

CONTROL_MODES = ("cartesian-impedance", "joint-position")


def validate_options(
    *, control_mode, joint_max_velocity, joint_max_acceleration, ik_max_joint_step, ik_max_time_ms
):
    if control_mode not in CONTROL_MODES:
        raise ValueError(f"Unknown arm control mode: {control_mode}")
    values = [joint_max_velocity, joint_max_acceleration, ik_max_joint_step, ik_max_time_ms]
    if not np.isfinite(values).all() or min(values) <= 0:
        raise ValueError("Joint-position limits and IK deadline must be finite and positive")


def joints(value):
    result = np.asarray(value, dtype=float)
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("Expected seven finite joint positions")
    return result


class CartesianJointPosition:
    """One prepared session; the caller holds the arm's RDK lock."""

    def __init__(
        self,
        robot,
        model,
        *,
        max_velocity,
        max_acceleration,
        max_joint_step,
        max_ik_time_ms,
        contact_wrench,
        command_guard=nullcontext,
    ):
        self.robot, self.model = robot, model
        self.command_guard = command_guard
        info = robot.info()
        self.lower, self.upper = joints(info.q_min), joints(info.q_max)
        self.velocity = np.minimum(joints(info.dq_max), max_velocity)
        if np.any(self.lower >= self.upper) or np.any(self.velocity <= 0):
            raise ValueError("Invalid robot joint limits")
        self.acceleration = np.full(7, max_acceleration, dtype=float)
        self.max_step = max_joint_step
        self.max_ik_time_ms = max_ik_time_ms
        self.contact_wrench = np.asarray(contact_wrench, dtype=float)
        self.seed = joints(robot.states().q).copy()

    def send(
        self,
        target,
        *,
        max_linear_velocity,
        max_angular_velocity,
        max_linear_acceleration,
        max_angular_acceleration,
    ):
        limits = [
            max_linear_velocity,
            max_angular_velocity,
            max_linear_acceleration,
            max_angular_acceleration,
        ]
        if not np.isfinite(limits).all() or min(limits) <= 0:
            raise ValueError("Cartesian endpoint limits must be finite and positive")
        started = time.monotonic_ns()
        reachable, solution = self.model.reachable(target.tolist(), self.seed.tolist(), False)
        ik_ms = (time.monotonic_ns() - started) / 1e6
        if ik_ms > self.max_ik_time_ms:
            raise TimeoutError(f"IK took {ik_ms:.2f} ms (limit {self.max_ik_time_ms:g} ms); target not sent")
        if not reachable:
            raise ValueError("TCP target is unreachable with its orientation constrained")
        with self.command_guard():
            self._send_solution(
                target,
                solution,
                max_linear_velocity=max_linear_velocity,
                max_angular_velocity=max_angular_velocity,
                max_linear_acceleration=max_linear_acceleration,
                max_angular_acceleration=max_angular_acceleration,
            )

    def _send_solution(
        self,
        target,
        solution,
        *,
        max_linear_velocity,
        max_angular_velocity,
        max_linear_acceleration,
        max_angular_acceleration,
    ):
        q = joints(solution)
        if np.any(q < self.lower) or np.any(q > self.upper):
            raise ValueError("IK returned a target outside robot joint limits")
        if np.max(np.abs(q - self.seed)) > self.max_step:
            raise ValueError("IK joint discontinuity exceeds the configured step limit")
        # Refresh after the blocking IK RPC. Cartesian contact-wrench regulation
        # is unavailable in joint-position mode, so this is a sampled stop guard.
        state = self.robot.states()
        wrench = np.asarray(state.ext_wrench_in_tcp, dtype=float)
        if wrench.shape != (6,) or not np.isfinite(wrench).all():
            raise ValueError("Invalid TCP wrench in joint-position mode")
        if np.any(np.abs(wrench) > self.contact_wrench):
            raise RuntimeError("TCP wrench exceeds the joint-position stop threshold")
        actual_q = joints(state.q)
        actual_pose = np.asarray(state.tcp_pose, dtype=float)
        if actual_pose.shape != (7,) or not np.isfinite(actual_pose).all():
            raise ValueError("Invalid measured TCP pose")
        norm = np.linalg.norm(actual_pose[3:])
        if norm < 1e-8:
            raise ValueError("Invalid measured TCP quaternion")
        distance = float(np.linalg.norm(target[:3] - actual_pose[:3]))
        angle = 2 * np.arccos(np.clip(abs(np.dot(target[3:], actual_pose[3:] / norm)), 0, 1))
        # Preserve the requested endpoint. Use Cartesian endpoint distance to
        # scale the joint limits, then let the SDK generate the
        # joint trajectory. This is NOT a straight Cartesian interpolator or a
        # certified bound on instantaneous TCP velocity/acceleration along it.
        duration = max(distance / max_linear_velocity, angle / max_angular_velocity, 1e-6)
        acceleration_scale = min(
            max_linear_acceleration / max(distance, 1e-9), max_angular_acceleration / max(angle, 1e-9)
        )
        displacement = np.abs(q - actual_q)
        moving = displacement > 1e-9
        velocity = np.where(moving, np.minimum(self.velocity, displacement / duration), self.velocity)
        acceleration = np.where(
            moving, np.minimum(self.acceleration, displacement * acceleration_scale), self.acceleration
        )
        self.robot.SendJointPosition(q.tolist(), [0.0] * 7, velocity.tolist(), acceleration.tolist())
        self.seed = q.copy()


def _serve_ik(requests, replies, robot_sn):
    # The child only queries IK through its separate RDK connection.
    try:
        import flexivrdk

        robot = flexivrdk.Robot(robot_sn, verbose=False)
        model = flexivrdk.Model(robot)
        replies.send(("ready", None))
        while True:
            request = requests.recv()
            if request is None:
                return
            replies.send(("result", model.reachable(*request)))
    except EOFError:
        pass
    except BaseException as error:
        with suppress(BrokenPipeError, OSError):
            replies.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        requests.close()
        replies.close()


class ProcessIK:
    def __init__(self, robot_sn, *, timeout_ms):
        context = multiprocessing.get_context("spawn")
        child_requests, self._requests = context.Pipe(duplex=False)
        self._replies, child_replies = context.Pipe(duplex=False)
        self.timeout_s = timeout_ms / 1000
        self._closed = False
        self._broken = False
        self._process = context.Process(
            target=_serve_ik,
            args=(child_requests, child_replies, robot_sn),
            name="flexiv-read-only-ik",
            daemon=True,
        )
        try:
            self._process.start()
            child_requests.close()
            child_replies.close()
            status, value = self._receive(10)
            if status != "ready":
                raise RuntimeError(f"IK worker initialization failed: {value}")
        except BaseException:
            child_requests.close()
            child_replies.close()
            self.close()
            raise

    def _receive(self, timeout):
        if not self._replies.poll(timeout):
            self._broken = True
            # This process only solves IK; terminating it cannot send motion.
            self._process.terminate()
            raise TimeoutError(f"IK worker response exceeded {timeout * 1000:g} ms")
        try:
            return self._replies.recv()
        except EOFError as error:
            self._broken = True
            raise RuntimeError("IK worker exited without a result") from error

    def reachable(self, pose, seed, free_orientation):
        if self._closed or self._broken:
            raise RuntimeError("IK worker is unavailable")
        self._requests.send((pose, seed, free_orientation))
        status, result = self._receive(self.timeout_s)
        if status != "result":
            self._broken = True
            raise RuntimeError(f"IK worker failed: {result}")
        return result

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._process.pid is not None:
                if self._process.is_alive() and not self._broken:
                    with suppress(BrokenPipeError, OSError):
                        self._requests.send(None)
                self._process.join(timeout=0.2)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join(timeout=1.0)
                if self._process.is_alive():
                    self._process.kill()
                    self._process.join(timeout=1.0)
        finally:
            self._requests.close()
            self._replies.close()
