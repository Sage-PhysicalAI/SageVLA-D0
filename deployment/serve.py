"""Start the SageVLA D0 policy on a local WebSocket."""

import argparse
import gc
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from uuid import uuid4

import numpy as np

from .protocol import (
    ARM_HZ,
    HAND_HZ,
    HORIZON,
    LOOPBACK,
    MAX_MESSAGE,
    PHASES,
    PROTOCOL,
    SLOT_NS,
    array,
    clock_id,
    history_times,
    read_config,
    target_times,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class Session:
    token: str
    owner: object
    origin: int | None = None
    last_group: int = -2
    last_slot: int = -1
    closing: bool = False
    busy: set = field(default_factory=set)
    cache: dict = field(default_factory=dict)
    prepared: dict = field(default_factory=dict)


class PolicyService:
    def __init__(self, policy):
        self.policy = policy
        self.prepare_inputs = getattr(policy, "observation_inputs", None)
        self.lock = threading.Lock()
        self.session = None
        self.metadata = {
            "protocol": PROTOCOL,
            "clock": clock_id(),
            "instance": uuid4().hex,
            "cameras": list(policy.cameras),
            "hand_dim": policy.hand_dim,
            "prepare_sys1": self.prepare_inputs is not None,
            **policy.identity,
        }

    def disconnect(self, connection):
        with self.lock:
            session = self.session
            if session is not None and session.owner is connection:
                session.closing = True
                if not session.busy:
                    self.session = None

    def handle(self, request, connection):
        operation = request["op"]
        with self.lock:
            if operation == "open":
                if self.session is not None:
                    raise ValueError("SageVLA D0 already has a controller")
                self.session = Session(uuid4().hex, connection)
                return {"session": self.session.token}
            session = self.session
            if session is None or session.closing or request.get("session") != session.token:
                raise ValueError("Invalid or expired control session")
            if operation == "start":
                if session.owner is not connection or session.origin is not None or -1 not in session.cache:
                    raise ValueError("Only the controller can start the clock after bootstrap")
                session.origin = time.monotonic_ns() + 2 * SLOT_NS
                return {"origin_ns": session.origin}
            if operation not in ("sys1", "sys0", "prepare_sys1") or operation in session.busy:
                raise ValueError("Unknown operation or inference lane already busy")
            session.busy.add(operation)
        try:
            lane = {"sys1": self._sys1, "sys0": self._sys0, "prepare_sys1": self._prepare_sys1}[operation]
            return lane(session, request)
        finally:
            with self.lock:
                session.busy.remove(operation)
                if session.closing and not session.busy:
                    self.session = None

    def _read_observation(self, request):
        observed = int(request["observation_ns"])
        if not 0 <= int(request["image_ns"]) <= observed <= time.monotonic_ns():
            raise ValueError("Invalid image and Sys1 timestamps")
        if observed - int(request["image_ns"]) > 200_000_000:
            raise ValueError("Stale Sys1 image")
        images = tuple(request["images"])
        if len(images) != 3 or any(
            img.ndim != 3 or img.shape[-1] != 3 or img.dtype != np.uint8 for img in images
        ):
            raise ValueError("Expected three ordered HWC uint8 RGB images")
        pose = array(request["pose"], (7,)).astype(np.float32)
        hand = array(request["hand"], (self.policy.hand_dim,))
        if not np.isclose(np.linalg.norm(pose[3:]), 1, atol=1e-3):
            raise ValueError("Expected unit wxyz observation quaternion")
        return observed, images, pose, hand

    def _prepare_sys1(self, session, request):
        if self.prepare_inputs is None:
            raise ValueError("Server does not support Sys1 preprocessing")
        observed, images, pose, hand = self._read_observation(request)
        inputs = self.prepare_inputs(images, pose, hand)
        with self.lock:
            if session.prepared and observed <= max(session.prepared):
                raise ValueError("Prepared observations must increase")
            session.prepared[observed] = (pose, inputs)
            if len(session.prepared) > 8:
                session.prepared.pop(min(session.prepared))
        return {"prepared_observation_ns": observed}

    def _sys1(self, session, request):
        group = int(request["group"])
        with self.lock:
            if group <= session.last_group or (session.origin is None and group != -1):
                raise ValueError("Sys1 must bootstrap at -1 and advance monotonically")
            session.last_group = group
        if "prepared_observation_ns" in request:
            observed = request["prepared_observation_ns"]
            with self.lock:
                pose, inputs = session.prepared[observed]
            if time.monotonic_ns() - observed > 200_000_000:
                raise ValueError("Prepared observation expired")
            cache, hand_actions = self.policy.infer_sys1(None, pose, None, observed, prepared=inputs)
        else:
            observed, images, pose, hand = self._read_observation(request)
            cache, hand_actions = self.policy.infer_sys1(images, pose, hand, observed)
        ready = time.monotonic_ns()
        with self.lock:
            session.cache[group] = (cache, ready)
            session.cache = {key: value for key, value in session.cache.items() if key >= group - 3}
        return {
            "group": group,
            "observation_ns": observed,
            "ready_ns": ready,
            "hand_actions": array(hand_actions, (HORIZON, self.policy.hand_dim)),
            "hand_times_ns": target_times(observed, HAND_HZ),
        }

    def _sys0(self, session, request):
        slot = int(request["slot"])
        observed = int(request["observation_ns"])
        group = slot // PHASES - 1
        with self.lock:
            if session.origin is None or slot <= session.last_slot or group not in session.cache:
                raise ValueError("Invalid slot or missing immediately preceding Sys1 cache")
            cache, ready = session.cache[group]
            if not max(ready, session.origin + slot * SLOT_NS) <= observed <= time.monotonic_ns():
                raise ValueError("Sys0 decision precedes its slot or cache availability")
            session.last_slot = slot
        if not np.array_equal(request["history_times_ns"], history_times(observed)):
            raise ValueError("Sys0 requires the causal 120 Hz history grid")
        poses = array(request["poses"], (HORIZON, 7)).astype(np.float32)
        wrench = array(request["wrench"], (HORIZON, 6)).astype(np.float32)
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-3):
            raise ValueError("Expected unit wxyz history quaternions")
        actions, force = self.policy.infer_sys0(cache, poses, wrench, observed)
        return {
            "slot": slot,
            "group": group,
            "observation_ns": observed,
            "ready_ns": time.monotonic_ns(),
            "arm_actions": array(actions, (HORIZON, 7)),
            "predicted_wrench": array(force, (HORIZON, 6)),
            "arm_times_ns": target_times(observed, ARM_HZ),
        }


def create_server(service, port):
    from openpi_client import msgpack_numpy
    from websockets.sync.server import serve as websocket_server

    def handler(connection):
        try:
            connection.send(msgpack_numpy.packb(service.metadata))
            for message in connection:
                request = msgpack_numpy.unpackb(message)
                try:
                    response = service.handle(request, connection)
                except (KeyError, ValueError, RuntimeError):
                    LOGGER.exception("SageVLA D0 request failed")
                    response = {"error": "SageVLA D0 request failed. See the local server log."}
                connection.send(msgpack_numpy.packb({**response, "request_id": request["request_id"]}))
        finally:
            service.disconnect(connection)

    return websocket_server(handler, LOOPBACK, port, compression=None, max_size=MAX_MESSAGE)


def serve(service, port):
    with create_server(service, port) as server:
        print(f"SageVLA D0 ready at ws://{LOOPBACK}:{server.socket.getsockname()[1]}", flush=True)
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int, default=8004)
    args = parser.parse_args()
    config = read_config(args.config)
    if sys.platform == "linux":
        cores = sorted(os.sched_getaffinity(0))
        if len(cores) > 16:
            os.sched_setaffinity(0, cores[:16])

    import torch

    from lerobot.policies.sagevla_d0.inference import SageVLAD0Inference

    torch.set_num_threads(1)
    sys.setswitchinterval(0.0005)
    policy = SageVLAD0Inference(config, config.get("device", "cuda:0"))
    try:
        policy.warmup()
        # Keep long-lived model and graph objects out of the request collector.
        gc.collect()
        gc.freeze()
        serve(PolicyService(policy), args.port)
    except KeyboardInterrupt:
        print("SageVLA D0 policy stopped", flush=True)
    finally:
        gc.unfreeze()
        policy.close()


if __name__ == "__main__":
    main()
