# SageVLA D0 Sys1+Sys0 deployment

Run the shared SageVLA D0 post-training model on one Linux host. The server
runs the arm-and-hand policy (System 1, or Sys1) and the high-rate arm controller (System 0, or Sys0). The client owns robot I/O,
state sampling and the execution clock. See the [interface contract](interface.md)
for configuration fields and WebSocket requests, responses and timing.

## Assets and environment

Copy the deployment template that matches your checkpoint to a private
`station.json`. Set `assets.qwen` to the Qwen directory used for post-training,
fill in the task prompt, and keep the camera and joint-slot order used during
training. [Configuration templates](configs/)

| Training workflow | Deployment checkpoint fields |
| --- | --- |
| Staged | Set `assets.sys1` to the exact frozen checkpoint used by the Sys0 run, and `assets.sys0` to that run's `checkpoint.pt`. |
| Joint | Set `assets.joint` to the joint run's `checkpoint.pt` and remove `assets.sys1` and `assets.sys0`. |

For `assets.sys1_statistics`, use `data.sys1_statistics` from the training
config. For `assets.sys0_statistics`, use `data.pretrained_sys0_statistics` if
the run used it, or `data.sys0_statistics` otherwise. The server verifies that
the statistics and processor files match the checkpoint. It uses exponential
moving average (EMA) weights for Sys0 or the joint model when available.

Set up the two environments on the same host. [Model server](../tutorials/installation.md#model-server) · [Client](../tutorials/installation.md#sagevla-d0-client-environment)

Run the commands below from the root of this repository.

## Start and validate

```bash
# Server terminal
python -m deployment.serve --config /path/to/station.json

# Client terminal
python -m deployment.client --config /path/to/station.json --mock --duration 20
```

Activate the corresponding environment in each terminal. Wait for the server to
print `SageVLA D0 ready` before starting the client. Both commands use port `8004`
on loopback by default. If you pass `--port`, use the same value in both terminals.

Mock mode uses synthetic devices, so the hardware serials and calibration can
be filled in later. Check that the final client summary reports `plans` greater
than zero and use `sys1_hz`, `sys0_hz`, and the skipped-slot counts to see the
cadence achieved on your host. On CUDA, the default path captures vision, Sys1
sampling, and Sys0 conditioning and sampling. Set `cuda_graph` to `false` to run
in standard PyTorch eager mode.

## Run on hardware

Install the client dependencies for your station and fill in its calibration
and device configuration. With the server running, launch the client in execute mode.

```bash
python -m deployment.client --config /path/to/station.json --execute --duration 20
```

See the hardware dependencies and field definitions. [Client environment](../tutorials/installation.md#sagevla-d0-client-environment) · [Interface contract](interface.md#configuration)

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
