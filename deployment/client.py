"""Run the SageVLA D0 controller on mock devices or a configured Flexiv station."""

import argparse
import json
import time
from contextlib import ExitStack

from .execution import MAX_PLAN_AGE_NS
from .hardware.station import HAND_DIM, motion_devices
from .observations import HistoryUnavailableError
from .protocol import LOOPBACK, PolicyClient, read_config
from .runtime import ArmPlan, CacheCoordinator, FixedSlots, HandPlan, InferenceWorker, PlanMailbox


def slow_request(history, frame, hand, roles, session, group, stamp):
    pose = history.at(stamp)
    if stamp - frame.available_ns > 200_000_000 or stamp - pose.available_ns > 25_000_000:
        raise HistoryUnavailableError("No fresh causal image/pose pair")
    return {
        "op": "sys1",
        "session": session,
        "group": group,
        "observation_ns": stamp,
        "image_ns": frame.available_ns,
        "images": tuple(frame.images[role] for role in roles),
        "pose": pose.pose,
        "hand": hand.at(stamp),
    }


def bootstrap_request(history, cameras, hand, motion, roles, session):
    deadline = time.monotonic() + 10
    while True:
        motion.check()
        hand.check()
        stamp = time.monotonic_ns()
        try:
            history.window(stamp)
            return slow_request(history, cameras.at(stamp), hand, roles, session, -1, stamp)
        except HistoryUnavailableError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Could not collect a causal observation and Sys0 history for bootstrap"
                ) from exc
            time.sleep(0.005)


def run_controller(config, uri, *, mock, duration):
    hand_dim = HAND_DIM[config["hand"]]
    mailbox, coordinator = PlanMailbox(), CacheCoordinator()
    counts = {"sys1": 0, "sys0": 0, "plans": 0, "skipped_sys0": 0, "skipped_sys1": 0}
    with ExitStack() as stack:
        control = PolicyClient(uri, timeout=30)
        stack.callback(control.close)
        if control.metadata["hand_dim"] != hand_dim or control.metadata["cameras"] != config["cameras"]:
            raise ValueError("Station and service observation contracts differ")
        session = control.infer({"op": "open"})["session"]

        def connect_worker():
            client = PolicyClient(uri)
            if client.metadata["instance"] == control.metadata["instance"]:
                return client
            client.close()
            raise RuntimeError("The policy service restarted")

        slow, fast = (InferenceWorker(connect_worker, name=name) for name in ("sys1", "sys0"))
        preparer = (
            InferenceWorker(connect_worker, name="sys1-prepare")
            if control.metadata.get("prepare_sys1")
            else None
        )
        workers = (slow, fast, preparer) if preparer else (slow, fast)
        for worker in workers:
            stack.callback(worker.close)
            worker.start()
        history, cameras, hand, motion = stack.enter_context(motion_devices(config, mailbox, mock=mock))
        roles = config["cameras"]
        request = bootstrap_request(history, cameras, hand, motion, roles, session)
        response = control.infer(request)
        plan = HandPlan.from_response(response, hand_dim)
        coordinator.complete_slow(plan)
        mailbox.offer_hand(plan, time.monotonic_ns())
        origin = control.infer({"op": "start", "session": session})["origin_ns"]
        mailbox.start_hand(origin)
        motion.enable(origin)
        clock = FixedSlots(origin, max_lateness_ns=5_000_000)
        until = origin + round(duration * 1e9)
        last_group = -1
        last_frame_ns = 0
        prepared_ns = None

        while not duration or time.monotonic_ns() < until:
            motion.check()
            hand.check()
            now = time.monotonic_ns()
            if not counts["plans"] and now > origin + MAX_PLAN_AGE_NS:
                raise TimeoutError("No initial Sys0 plan within one prediction horizon")
            if preparer:
                if result := preparer.poll():
                    if result.error:
                        raise result.error
                    prepared_ns = result.response["prepared_observation_ns"]
                frame = cameras.at(now)
                if not preparer.busy and frame.available_ns > last_frame_ns:
                    last_frame_ns = frame.available_ns
                    try:
                        query = slow_request(history, frame, hand, roles, session, -1, last_frame_ns)
                    except HistoryUnavailableError:
                        pass
                    else:
                        preparer.submit({**query, "op": "prepare_sys1"})
            if result := slow.poll():
                if result.error:
                    raise result.error
                plan = HandPlan.from_response(result.response, hand_dim)
                coordinator.complete_slow(plan)
                mailbox.offer_hand(plan, time.monotonic_ns())
                counts["sys1"] += 1
            if result := fast.poll():
                slot, bundle = coordinator.inflight
                coordinator.complete_fast(slot)
                if result.error:
                    raise result.error
                plan = ArmPlan.from_response(result.response, slot, bundle)
                counts["sys0"] += 1
                counts["plans"] += mailbox.offer(plan, now)
            slot = clock.take(time.monotonic_ns())
            if slot is None:
                time.sleep(min(0.001, max(0, clock.next_deadline_ns - time.monotonic_ns()) / 1e9))
                continue
            coordinator.before_slot(slot)
            _offer_sys0(history, coordinator, fast, session, slot, counts)
            coordinator.after_slot(slot)
            if slot.group > last_group:
                counts["skipped_sys1"] += slot.group - last_group - 1
                last_group = slot.group
                if slow.busy:
                    counts["skipped_sys1"] += 1
                else:
                    stamp = time.monotonic_ns()
                    if prepared_ns is not None and stamp - prepared_ns <= 200_000_000:
                        query = {
                            "op": "sys1",
                            "group": slot.group,
                            "session": session,
                            "prepared_observation_ns": prepared_ns,
                        }
                    else:
                        try:
                            query = slow_request(
                                history, cameras.at(stamp), hand, roles, session, slot.group, stamp
                            )
                        except HistoryUnavailableError:
                            counts["skipped_sys1"] += 1
                            continue
                    slow.submit(query)

        if not counts["plans"]:
            raise RuntimeError("No SageVLA D0 plan was accepted")
        elapsed = (time.monotonic_ns() - origin) / 1e9
        counts.update(
            missed_slots=clock.skipped,
            elapsed_s=elapsed,
            sys1_hz=counts["sys1"] / elapsed,
            sys0_hz=counts["sys0"] / elapsed,
        )
        print(json.dumps(counts), flush=True)
    return counts


def _offer_sys0(history, coordinator, worker, session, slot, counts):
    stamp = time.monotonic_ns()
    if worker.busy or coordinator.active is None or coordinator.active.group != slot.group - 1:
        counts["skipped_sys0"] += 1
        return
    try:
        poses, wrench, times = history.window(stamp)
    except HistoryUnavailableError:
        counts["skipped_sys0"] += 1
        return
    if not coordinator.begin_fast(slot):
        raise RuntimeError("Sys0 lane and cache coordinator disagree")
    worker.submit(
        {
            "op": "sys0",
            "session": session,
            "slot": slot.index,
            "observation_ns": stamp,
            "history_times_ns": times,
            "poses": poses,
            "wrench": wrench,
        }
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--port", type=int, default=8004)
    parser.add_argument("--duration", type=float, default=20, help="Seconds to run (0 for continuous)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true")
    mode.add_argument("--execute", action="store_true", help="Enable the configured robot")
    args = parser.parse_args()
    if not 0 <= args.duration < float("inf"):
        parser.error("Duration must be finite and nonnegative")
    try:
        run_controller(
            read_config(args.config), f"ws://{LOOPBACK}:{args.port}", mock=args.mock, duration=args.duration
        )
    except KeyboardInterrupt:
        print("SageVLA D0 controller stopped", flush=True)


if __name__ == "__main__":
    main()
