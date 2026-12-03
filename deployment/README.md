# SageVLA D0 Sys1+Sys0 deployment

Run the shared SageVLA D0 post-training model on one Linux host. The server
runs the arm-and-hand policy (System 1, or Sys1) and the high-rate arm controller (System 0, or Sys0). The client owns robot I/O,
state sampling and the execution clock. See the [interface contract](interface.md)
for configuration fields and WebSocket requests, responses and timing.

## Assets and environment

Copy [the example configuration](configs/sagevla_d0.example.json) to a private
location. Supply your checkpoint paths, Qwen processor, normalization statistics
and trained task prompt. Install the [model server environment](../tutorials/installation.md#model-server)
and [client dependencies](../tutorials/installation.md#sagevla-d0-client-environment).

The checkpoint layouts are described in the [post-training guide](../posttrain/README.md).
For separated training, set `assets.sys1` and `assets.sys0` and provide the original
`sys1_statistics` and `sys0_statistics`. For joint training, use `assets.joint`
with the same two statistics files, and remove the staged `assets.sys1` and
`assets.sys0` entries from the template.
For separately trained models, the server checks that the Sys1 checkpoint matches the one used during Sys0 training. For joint training it restores both systems from one checkpoint. It uses exponential moving average (EMA) weights when available.

Run the commands below from the root of this repository.

## Start and validate

```bash
python -m deployment.serve --config /path/to/private-config.json
python -m deployment.client --config /path/to/private-config.json --mock --duration 20
```

Use separate terminals on the same host and activate the corresponding environment in each
terminal. The service listens on loopback and warms the model before reporting
readiness. The client waits for a complete causal history and the initial Sys1
cache before starting the control clock. Both commands accept `--port`. The
client reports completed requests, accepted plans and skipped slots. On CUDA,
the default path captures vision, Sys1 sampling, and Sys0 conditioning and
sampling. Set `cuda_graph` to `false` to
run inference in standard PyTorch eager mode without CUDA Graph capture.

For actual execution, supply the device serials, calibrated tool center point (TCP) and the correct
camera role order, then explicitly choose `--execute`. Flexiv uses joint-position
control by default. Set `hardware.arm_control_mode` to `cartesian-impedance` to use
impedance. For Revo2, configure the six checkpoint hand slots, joint ranges,
serial port and slave ID. Use the [Wuji template](configs/sagevla_d0.wuji.example.json)
for a Wuji-trained checkpoint and its statistics. The template uses the
20 joint slots emitted by the [Wuji training profile](../posttrain/data-format.md#wuji-prepared-episodes).
Fill the calibrated TCP offset and the 20 per-joint `lower_rad` and
`upper_rad` values in `hardware.hand` for physical execution.

## Timing and contract

On CUDA, Sys1 prepares its three images in parallel. Sys0 shares the metadata
projection, attention mask and three-axis RoPE table across its two denoising
steps. The server warms the GPU path before serving. On Linux, it uses up to
the first 16 CPUs in its process affinity mask.

Sys1 and Sys0 are scheduled at 10 and 40 Hz with 10 and 2 denoising steps.
The native trajectories contain 50 points at 30 and 120 Hz, respectively.
Sys0 consumes a 50-point causal 120 Hz TCP pose/wrench history and the previous
group's ready Sys1 cache. The arm executes the latest valid Sys0 plan. The hand executes the latest
completed Sys1 trajectory on its own 30 Hz clock. Predictions of TCP wrench are
returned for diagnostics. The arm controller consumes pose targets only.
The scheduler skips busy or unavailable slots and preserves the original
timestamps. The configured rates are targets. The completion counts report
what the host and model achieved.
