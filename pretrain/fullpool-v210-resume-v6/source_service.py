"""Independent all-source pool: shared accept queue, ordered callers, no retry."""

import argparse
import io
import json
import os
import socket
import stat
import struct
import subprocess
import sys
import time
from pathlib import Path

NAMES = (
    "RoboMIND2",
    "Dexora",
    "T-DEX",
    "LabDex",
    "T-Rex",
    "HRhuman",
    "FMB",
    "panda_gripper",
    "panda_hand",
    "arm_profiles",
    "single_panda_eef",
    "gr1_arms",
    "r1pro_default",
    "HRrobot",
    "RoboMIND2_extension",
    "ManuFacet_gripper",
)
REPLICAS = {name: 4 if name in ("RoboMIND2", "r1pro_default") else 2 for name in NAMES}
OLD_REPLICAS = {name: 2 if name in ("RoboMIND2", "r1pro_default") else 1 for name in NAMES}
LIMIT, TIMEOUT = 32 * 2**20, 180


def private(root):
    root = Path(root)
    s = root.lstat()
    if not stat.S_ISDIR(s.st_mode) or s.st_uid != os.getuid() or s.st_mode & 0o077:
        raise ValueError("private socket directory required")
    return root


def address(root, name, replica=0):
    if type(replica) is not int or not 0 <= replica < 2:
        raise ValueError("replica")
    p = str(private(root) / ("s" + str(NAMES.index(name)) + ("r1" if replica else "")))
    if len(p.encode()) >= 104:
        raise ValueError("Unix socket bound")
    return p


def receive(conn, limit):
    def exact(n):
        out = bytearray()
        while len(out) < n:
            part = conn.recv(min(1024 * 1024, n - len(out)))
            if not part:
                raise EOFError("incomplete source response")
            out.extend(part)
        return bytes(out)

    size = struct.unpack("!I", exact(4))[0]
    if not 0 < size <= limit:
        raise ValueError("source message bound")
    return exact(size)


def send(conn, data, limit):
    if not 0 < len(data) <= limit:
        raise ValueError("source message bound")
    conn.sendall(struct.pack("!I", len(data)) + data)


def request(root, name, packet, *, baseline=False, replica=None):
    import torch

    selected = (packet["ordinal"] % OLD_REPLICAS[name] if baseline else 0) if replica is None else replica
    started = time.monotonic()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(TIMEOUT)
        dispatched_ns = time.monotonic_ns()
        c.connect(address(root, name, selected))
        envelope = {"packet": packet, "dispatched_ns": dispatched_ns}
        send(c, json.dumps(envelope, allow_nan=False).encode(), 65536)
        receive_started = time.monotonic()
        payload = receive(c, LIMIT)
        extra = json.loads(receive(c, 4096))
        receive_seconds = time.monotonic() - receive_started
        load_started = time.monotonic()
        result = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        load_seconds = time.monotonic() - load_started
    if not result["passed"]:
        raise RuntimeError("source " + name + ": " + result["error"])
    if "close" not in packet:
        if result["request"] != packet:
            raise ValueError("response request identity")
        result["service_timing"]["request_seconds"] = time.monotonic() - started
        result["service_timing"].update(extra)
        result["service_timing"].update(
            client_receive_seconds=receive_seconds,
            client_load_seconds=load_seconds,
            payload_bytes=len(payload),
        )
    return result


def accept_owned(listener, parent_pid):
    """An idle accept deadline is not a failed request; other errors propagate."""
    while True:
        if os.getppid() != parent_pid:
            raise RuntimeError("source owner exited")
        try:
            return listener.accept()[0]
        except socket.timeout:
            continue


def serve(root, name, replica, fd, baseline=False, fixture=False, audit_rng=False, fixture_idle_timeout=None):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    parent_pid = os.getppid()
    assert parent_pid > 1
    assert fixture_idle_timeout is None or (fixture and 0 < fixture_idle_timeout <= 1)
    import torch

    torch.set_num_threads(1)
    from v4_optimizations import initialize, unique_owned_paths

    probe = None
    if not fixture:
        from stall_probe import install
        probe = install(os.environ['PT_STALL_ROOT'], 'service', int(os.environ['RANK']), NAMES.index(name)*4+replica)
    hooks = None
    if not fixture:
        initialize()
        if not baseline:
            from cache_hooks import Hooks

            hooks = Hooks()
        from source_adapter import SourceAdapter

        adapter = SourceAdapter(name)
    else:
        from service_fixture import FixtureAdapter

        adapter = FixtureAdapter(name)
    if probe is not None:
        original_read = adapter.read
        def diagnosed_read(ordinal, **kwargs):
            with probe.operation('source_read', dict(source=name, ordinal=ordinal,
                                  sample_index=kwargs.get('draw_ordinal'))):
                return original_read(ordinal, **kwargs)
        adapter.read = diagnosed_read
    s = socket.socket(fileno=fd)
    s.settimeout(1800 if fixture_idle_timeout is None else fixture_idle_timeout)
    ready = private(root) / ("ready-" + str(NAMES.index(name)) + "-" + str(replica))
    with ready.open("x") as f:
        f.write(str(os.getpid()))
    calls = 0
    try:
        while True:
            with accept_owned(s, parent_pid) as c:
                accepted_ns = time.monotonic_ns()
                c.settimeout(TIMEOUT)
                try:
                    envelope = json.loads(receive(c, 65536))
                    if set(envelope) != {"packet", "dispatched_ns"}:
                        raise ValueError("source timing envelope")
                    sent_ns = envelope["dispatched_ns"]
                    if type(sent_ns) is not int or not 0 < sent_ns <= accepted_ns:
                        raise ValueError("same-host monotonic dispatch bound")
                    p = envelope["packet"]
                    parsed_at = time.monotonic()
                    if p == {"close": True}:
                        adapter.close()
                        adapter = None
                        if hooks:
                            hooks.close()
                        result = {
                            "passed": True,
                            "closed": True,
                            "pid": os.getpid(),
                            "cache": hooks.summary() if hooks else None,
                        }
                    else:
                        assert set(p) == {"ordinal", "profile", "sample_index"}
                        if audit_rng:
                            import random

                            import numpy as np

                            before = (
                                random.getstate(),
                                np.random.get_state(),
                                torch.get_rng_state().clone(),
                            )
                        started = time.monotonic()
                        out, detail = adapter.read(
                            p["ordinal"],
                            profile=p["profile"],
                            draw_ordinal=p["sample_index"],
                        )
                        duration = time.monotonic() - started
                        calls += 1
                        if audit_rng:
                            after = (
                                random.getstate(),
                                np.random.get_state(),
                                torch.get_rng_state(),
                            )
                            same = (
                                before[0] == after[0]
                                and before[1][0] == after[1][0]
                                and np.array_equal(before[1][1], after[1][1])
                                and before[1][2:] == after[1][2:]
                                and torch.equal(before[2], after[2])
                            )
                        unique_owned_paths()
                        assert not torch.cuda.is_initialized()
                        keys = {
                            "observation.state",
                            "action",
                            "state_mask",
                            "action_mask",
                            "vqa_type",
                            "egoverse_contract_id",
                            "wrist_frame_mode_id",
                            "hand_qc_degraded",
                            "fast_quality_policy_id",
                            "action_is_pad",
                            "observation.input_ids",
                            "observation.attention_mask",
                            "observation.fast_token_mask",
                            "observation.pixel_values",
                            "observation.image_grid_thw",
                            "VQA.labels",
                            "observation.video_frames",
                            "trajectory_sequence_audit",
                            "state_text_audit",
                        }
                        result = {
                            "passed": True,
                            "processed": {k: out[k] for k in keys},
                            "detail": detail,
                            "request": p,
                            "pid": os.getpid(),
                            "service_timing": {
                                "read_process_seconds": duration,
                                "replica": replica,
                                "calls": calls,
                            },
                            "cache": hooks.summary() if hooks else None,
                        }
                        if audit_rng:
                            result["rng_unchanged"] = same
                    serialization_started = time.monotonic()
                    buf = io.BytesIO()
                    torch.save(result, buf)
                    data = buf.getvalue()
                    serialized_at = time.monotonic()
                    send(c, data, LIMIT)
                    sent_at = time.monotonic()
                    # A small trailer avoids a second serialization of the tensor payload.
                    # These timers never enter model inputs or request identity.
                    extra = {
                        "dispatch_to_accept_seconds": (accepted_ns - sent_ns) / 1e9,
                        "accept_to_parse_seconds": parsed_at - accepted_ns / 1e9,
                        "server_serialize_seconds": serialized_at - serialization_started,
                        "server_send_seconds": sent_at - serialized_at,
                    }
                    send(c, json.dumps(extra, allow_nan=False).encode(), 4096)
                    if adapter is None:
                        break
                except BaseException as e:
                    buf = io.BytesIO()
                    torch.save(
                        {"passed": False, "error": type(e).__name__ + ": " + str(e)[:1000]},
                        buf,
                    )
                    try:
                        send(c, buf.getvalue(), LIMIT)
                        send(c, b"{}", 4096)
                    finally:
                        raise
    finally:
        s.close()
        if adapter is not None:
            adapter.close()
        if hooks:
            hooks.close()


class SourcePool:
    def __init__(self, root, *, names=NAMES, baseline=False, fixture=False, audit_rng=False, replicas=None, fixture_idle_timeout=None):
        self.root, self.names = Path(root), tuple(names)
        self.baseline, self.fixture, self.audit_rng = baseline, fixture, audit_rng
        self.children, self.listeners, self.slots = [], {}, []
        assert fixture_idle_timeout is None or (fixture and 0 < fixture_idle_timeout <= 1)
        self.fixture_idle_timeout = fixture_idle_timeout
        self.replicas = dict(REPLICAS if replicas is None else replicas)
        if set(self.replicas) != set(NAMES) or any(
            type(v) is not int or not 1 <= v <= 4 for v in self.replicas.values()
        ):
            raise ValueError("bounded replica map")
        if len(set(self.names)) != len(self.names) or not set(self.names) <= set(NAMES):
            raise ValueError("unique known source groups")

    def start(self):
        self.root.mkdir(mode=0o700)
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        try:
            for name in self.names:
                for replica in range(OLD_REPLICAS[name] if self.baseline else self.replicas[name]):
                    key = (name, replica if self.baseline else 0)
                    if key not in self.listeners:
                        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        s.bind(address(self.root, *key))
                        os.chmod(address(self.root, *key), 0o600)
                        s.listen(64)
                        self.listeners[key] = s
                    s = self.listeners[key]
                    args = [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        str(self.root),
                        name,
                        "--replica",
                        str(replica),
                        "--fd",
                        str(s.fileno()),
                    ]
                    for flag in ("baseline", "fixture", "audit_rng"):
                        if getattr(self, flag):
                            args.append("--" + flag.replace("_", "-"))
                    if self.fixture_idle_timeout is not None:
                        args.extend(["--fixture-idle-timeout", str(self.fixture_idle_timeout)])
                    child = subprocess.Popen(args, env=env, pass_fds=(s.fileno(),))
                    self.children.append(child)
                    self.slots.append((name, replica, child))
            deadline = time.monotonic() + TIMEOUT
            while True:
                if any(p.poll() is not None for p in self.children):
                    raise RuntimeError("source service startup failed")
                if all((self.root / f"ready-{NAMES.index(n)}-{r}").exists() for n, r, _ in self.slots):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("source startup deadline")
                time.sleep(0.1)
        except BaseException:
            self.abort()
            raise

    def abort(self):
        # Only newly launched, owned qualification/candidate processes.
        for p in self.children:
            if p.poll() is None:
                p.terminate()
        for p in self.children:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=10)
        for s in self.listeners.values():
            s.close()
        # Preserve failed socket/ready evidence; never delete recursively.

    def close(self):
        try:
            alive = {p.pid: p for p in self.children}
            for name, replica, _ in self.slots:
                dead = [(n, i, p.pid, p.poll()) for n, i, p in self.slots if p.pid in alive and p.poll() is not None]
                assert not dead, ("source exited before close", dead)
                r = request(
                    self.root,
                    name,
                    {"close": True},
                    replica=replica if self.baseline else 0,
                )
                assert r["closed"] and r["pid"] in alive
                assert any(n == name and p.pid == r["pid"] for n, _, p in self.slots)
                if r["cache"]:
                    assert (
                        r["cache"]["decoder_entries"]
                        == r["cache"]["json_entries"]
                        == r["cache"]["json_bytes"]
                        == 0
                    )
                assert alive.pop(r["pid"]).wait(timeout=15) == 0
            assert not alive
            for (name, replica), s in self.listeners.items():
                s.close()
                Path(address(self.root, name, replica)).unlink()
            for name, replica, p in self.slots:
                ready = self.root / f"ready-{NAMES.index(name)}-{replica}"
                assert int(ready.read_text()) == p.pid
                ready.unlink()
            assert not list(self.root.iterdir())
            self.root.rmdir()
        except BaseException:
            self.abort()
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("name", choices=NAMES)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--audit-rng", action="store_true")
    parser.add_argument("--fixture-idle-timeout", type=float)
    a = parser.parse_args()
    serve(a.root, a.name, a.replica, a.fd, a.baseline, a.fixture, a.audit_rng, a.fixture_idle_timeout)
