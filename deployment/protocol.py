"""Local RPC for the two fixed-rate SageVLA D0 inference lanes."""

import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

PROTOCOL = "sagevla-d0-sys1-sys0-v1"
SYS1_HZ, SYS0_HZ = 10, 40
HAND_HZ, ARM_HZ = 30, 120
PHASES = SYS0_HZ // SYS1_HZ
HORIZON = 50
SLOT_NS = 1_000_000_000 // SYS0_HZ
MAX_MESSAGE = 16 * 1024 * 1024
LOOPBACK = "127.0.0.1"


def read_config(path):
    return json.loads(Path(path).read_text())


def clock_id():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def target_times(stamp, rate):
    return int(stamp) + np.rint(np.arange(1, HORIZON + 1) / rate * 1e9).astype(np.int64)


def history_times(stamp):
    return int(stamp) + np.rint(np.arange(1 - HORIZON, 1) / ARM_HZ * 1e9).astype(np.int64)


def array(value, shape):
    value = np.asarray(value)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"Expected a finite array with shape {shape}")
    return value


class PolicyClient:
    def __init__(self, uri, timeout=10):
        from openpi_client import msgpack_numpy
        from websockets.sync.client import connect

        endpoint = urlsplit(uri)
        if endpoint.scheme != "ws" or endpoint.hostname != LOOPBACK:
            raise ValueError("SageVLA D0 clients require a loopback WebSocket")
        self.codec = msgpack_numpy
        self.timeout = timeout
        self.sequence = 0
        self.connection = connect(
            uri, compression=None, max_size=MAX_MESSAGE, open_timeout=timeout, proxy=None
        )
        try:
            self.metadata = self.codec.unpackb(self.connection.recv(timeout=timeout))
            if self.metadata.get("protocol") != PROTOCOL or self.metadata.get("clock") != clock_id():
                raise ValueError("SageVLA D0 protocol or local clock differs")
        except BaseException:
            self.close()
            raise

    def infer(self, request):
        self.sequence += 1
        self.connection.send(self.codec.packb({**request, "request_id": self.sequence}))
        response = self.codec.unpackb(self.connection.recv(timeout=self.timeout))
        if response["request_id"] != self.sequence:
            raise ValueError("SageVLA D0 response does not match its request")
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self):
        self.connection.close()
