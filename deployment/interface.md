# SageVLA D0 deployment interface

Use the [deployment guide](README.md) to start the server and run the
checkpoint with the built-in mock client. This contract describes the
configuration and the same-host protocol for a custom client.

## Configuration

Both programs read the same JSON. Choose the
[Revo2](configs/sagevla_d0.example.json) or [Wuji](configs/sagevla_d0.wuji.example.json)
template and fill paths and calibration in a private copy.

| Field | Contract |
| --- | --- |
| `assets.qwen` | Local Qwen model and processor directory used during post-training. |
| `assets.sys1`, `assets.sys0` | For staged training, use the task-trained Sys1 checkpoint held fixed during Sys0 training and the Sys0 checkpoint produced by that run. |
| `assets.joint` | For either joint training mode (`full` or `ki`), use the complete joint checkpoint. Remove both `assets.sys1` and `assets.sys0` from the template. |
| `assets.sys1_statistics`, `assets.sys0_statistics` | Original quantile JSON files from [data preparation](../posttrain/data-format.md). Use the files bound to the checkpoint. |
| `prompt`, `cameras` | A nonempty instruction and three distinct camera roles in the checkpoint's observation order. |
| `hand`, `arm_slots`, `hand_slots` | Select `revo2` or `wuji` and preserve the checkpoint's zero-based slot order. The seven arm entries represent XYZ and wxyz. |
| `revo2_limits_rad` | Revo2 only. Six positive joint ranges in radians in hand slot order, used to map normalized SDK values to radians. |
| `device`, `cuda_graph` | Server device defaults to `cuda:0`. CUDA Graph sampling defaults to enabled on CUDA and requires CUDA when explicitly enabled. |

For `--execute`, set `hardware.robot_serial`, calibrated `hardware.tool_name`
and `hardware.tcp_offset_meters` (three flange-local XYZ values in meters).
Map each camera role to a distinct RealSense serial under
`hardware.camera_serials`. Set `hardware.width` and `hardware.height` if
the station uses a resolution other than 640×360. Arm control defaults to
`joint-position`. Use `cartesian-impedance` as the alternate
`hardware.arm_control_mode`. For Revo2, set `hardware.hand.port` and
`hardware.hand.slave_id`. For Wuji, supply `hardware.hand.lower_rad` and
`hardware.hand.upper_rad`, each with 20 values in native finger-major order.
`--mock` uses synthetic devices and accepts the same checkpoint and camera
contract.

## Transport and session

Connect to `ws://127.0.0.1:8004` by default. Server and client share the
Linux monotonic clock. All protocol timestamps are integer nanoseconds
from `time.monotonic_ns()`. The first server frame is metadata with
`protocol` (`sagevla-d0-sys1-sys0-v1`), `clock` (Linux boot ID),
`instance` (service ID), ordered `cameras`, `hand_dim`, a `prepare_sys1`
capability flag and checkpoint identity. Compare the service ID across controller and inference connections.

Frames use binary MsgPack via `openpi_client.msgpack_numpy`. Send each
request as a mapping with `op` and a connection-local `request_id`. The
server echoes `request_id` and sends an `error` string when it rejects an
application request. The bundled
[`PolicyClient.infer(request)`](protocol.py) supplies request IDs and raises
on these errors. The local server log contains the detailed rejection.
One request is outstanding per connection. The bundled client opens a
controller connection and one worker connection for each inference lane.
When the server advertises `prepare_sys1`, the client uses a separate
connection to prepare CPU observations before Sys1 slots.

| Operation | Request fields besides `op` and `request_id` | Success fields besides `request_id` |
| --- | --- | --- |
| `open` | None. The caller owns the session until it disconnects. | `session` |
| `prepare_sys1` | `session`, `observation_ns`, `image_ns`, `images`, `pose`, `hand` | `prepared_observation_ns` |
| `sys1` | `session`, `group` and either `prepared_observation_ns` or the five raw observation fields above | `group`, `observation_ns`, `ready_ns`, `hand_actions`, `hand_times_ns` |
| `start` | `session` from the owner connection after a successful Sys1 bootstrap at group `-1` | `origin_ns` |
| `sys0` | `session`, `slot`, `observation_ns`, `history_times_ns`, `poses`, `wrench` | `slot`, `group`, `observation_ns`, `ready_ns`, `arm_actions`, `predicted_wrench`, `arm_times_ns` |

Prepare observations in timestamp order. A prepared observation can be used
for up to 200 ms and the server retains the eight most recent. Use the
original observation timestamp for trajectories and cache age.

Only one controller owns a session at a time. After bootstrap, send
monotonically increasing Sys1 groups starting at `0`. Each group contains
four Sys0 slots on the 25 ms grid from `origin_ns`. For slot `n`, the
server uses Sys1 cache group `n // 4 - 1`. The decision timestamp must be
at or after both the nominal slot time and that cache's `ready_ns`.
Skip a slot when its cache or lane is unavailable. Skip missed slots
rather than backdating observations. Closing the owner connection ends
the session after outstanding inference returns.

## Arrays and clocks

| Field | Shape, units and order |
| --- | --- |
| `images` | Three HWC `uint8` RGB arrays in the metadata camera order. `image_ns` must be causal and within 200 ms of the Sys1 observation. |
| `pose`, `poses` | `[7]` and `[50, 7]`. XYZ in meters followed by a unit wxyz quaternion in the robot base frame. |
| `hand`, `hand_actions` | `[D]` and `[50, D]`. Revo2 uses six normalized SDK values in `[0, 1000]`. Wuji uses 20 joint angles in radians. |
| `wrench`, `predicted_wrench` | `[50, 6]`. Signed TCP-frame force and torque. Predicted wrench is diagnostic. |
| `arm_actions` | `[50, 7]`. Absolute TCP pose targets in the robot base frame with the same convention as `pose`. |
| `history_times_ns` | `[50]`. Causal 120 Hz grid ending at the Sys0 `observation_ns`. Generate with [`history_times`](protocol.py). |
| `hand_times_ns`, `arm_times_ns` | `[50]`. Future 30 Hz and 120 Hz grids from the corresponding observation. First target is one period after observation. Generate with [`target_times`](protocol.py). |

The arm consumes the latest valid Sys0 plan. The hand consumes the latest
completed Sys1 plan at 30 Hz and is sampled at 60 Hz. It stops execution on a stale arm state or
expired plan. Keep the returned timestamps when interpreting the plan. The
10/40 Hz inference schedule and 30/120 Hz trajectory rates describe the
requested cadence. Check the client's measured rates and accepted plans on
the deployment host before interpreting timing results.
