# SageVLA D0 training data

Use this contract to validate or prepare private assets before running the [training guide](README.md).

## Prepare a LeRobot dataset

Copy the post-training example config and set private `data.root`, ordered
`data.cameras`, and any hand-target or prompt overrides. Use `data.format`
`lerobot_v3` in the post-training environment.

```bash
PYTHONPATH=src python -m lerobot.datasets.sagevla_d0.prepare \
  --config /path/to/input.json --output /path/to/new-private-prepared-directory
```

Choose an output directory that does not exist. The command writes
`native_index.json`, `sys1_index.json`, `joint_index.json`,
`sys1_statistics.json` and `sys0_statistics.json`. The generated
`training.json` points to those files. The preparation command decodes the first eligible frame of each
episode across all three cameras. A sample starts at an episode and frame, called an *anchor*.
The System 1 index keeps anchors with an observation available at the decision time.
The paired index keeps the subset with valid targets for all four System 0 decisions.
Each set of normalization quantiles is fitted on the samples retained for that model.
`--max-gap` sets the maximum gap between consecutive high-rate arm samples in seconds (default 0.025).

Keep the output private. Preparation uses temporary disk space on the output
filesystem to fit quantiles with one channel in memory at a time. Run
`--check-data` with the generated `training.json` before starting training.

## Native dataset

The data reader takes a LeRobot v3 dataset at 30 Hz and a high-rate directory
per episode. List the three camera keys in `data.cameras` in the order that System 1 will receive them. Use the same order at deployment. Under `data.root`, keep the regular LeRobot metadata, frame tables
and videos, plus the following files under `high_rate/episode_XXXXXX/`,
where `XXXXXX` is the zero-padded `episode_index`.

| File | Required columns |
| --- | --- |
| `arm.parquet` | `timestamp`, `tcp_pose` and `f_ext_tcp_frame` |
| `hand.parquet` | `timestamp` and `actual_position` |
| `frame_windows.parquet` | `resource_type`, `frame_index` and `start_timestamp`; one `arm` row per frame |

Use timestamps in seconds on a shared clock. Arm timestamps, hand timestamps
and frame-window start times must increase within each episode. Pose contains XYZ position in
meters followed by a quaternion in w, x, y, z order. Wrench contains force and torque expressed in the tool center point (TCP) frame. Hand
feedback follows `data.hand`. Revo2 uses six native SDK values from 0 to 1,000.
For fixed Revo2 command targets, set `data.fixed_hand_target_sdk` to the recorded
command. Wuji uses 20 measured joint angles in radians for both state and targets. A nonempty
`data.task_prompt` overrides the episode prompt.

The LeRobot frame table supplies `episode_index`, `frame_index`, `observation.eef_pose` and
`observation.state`.
The paired index binds a 30 Hz observation to four decisions. Sys0 reads 50 causal history points
and predicts 50 future points per decision on a 120 Hz grid. Clamp future queries only at the actual
episode tail. Sys0 targets use base-relative pose and signed TCP wrench.

## Wuji prepared episodes

Set `data.hand` to `wuji` and `data.format` to `prepared_npz`. The
[training template](configs/sagevla_d0.wuji.example.json) binds the dataset,
indices and statistics. `data.root` holds `dataset.json` and
`numeric/episode_XXXXXX.npz`.

- The manifest supplies `source_fps: 30`, `hand_unit: rad`, `hand_slots` and
  `episodes`. Each episode supplies `episode_index`, `length`, `tasks` and
  three ordered video records with dataset-relative `path` and start time
  `start`. A video record can specify `camera`. Paths under
  `videos/observation.images.<role>/` also identify the camera role. An
  episode can include `numeric_sha256`.
- Each numeric archive contains `frame_times`, `arm_times`, `hand_times`,
  `arm_pose` in xyz/wxyz, signed TCP `wrench` and `hand_actual` in radians.
  `target_pose` and `target_hand` are indexed by `frame_times` and hold the
  already aligned next measured pose and hand state. A training chunk starts
  at the selected frame's target and repeats the final target at the episode tail.
- Use zero-based arm slots 16–22 and hand slots 35–38, 40–43, 45–48, 50–53 and
  55–58. Each finger contributes four joints in native order. The state and
  action masks activate 27 of the 98 slots.

## Prepared index fields

| Asset | Required fields |
| --- | --- |
| Sys1 index | `identity`, `anchors` as `[episode_index, frame_index]` pairs |
| Sys1 statistics | Same `identity`, `normalization: masked_q01_q99_no_clip_v1`, and `statistics` entries for `observation.state` and `action`; each entry has 98 values for each of `q01`, `q99` and `count` |
| Native index | `sample_hz: 120`, `max_gap` in seconds, `episodes` with `episode`, dataset-relative arm parquet `path`, and valid `segments` using inclusive `lo` and exclusive `hi` row indices; optionally include an arm-file `sha256` and per-episode `selection.episodes.<id>.start_time` |
| Paired index | `format: sys1-sys0-base-quantile-grouped-index-v5`, `future_policy: repeat_last_observation`, `groups` as a subset of Sys1 anchor pairs, `sys1_identity`, `sys1_index_sha256`, `sys1_statistics_sha256`, and `source.index_sha256` for the native index |
| Sys0 statistics | 13 values each for `q01` and `q99`, fitted on paired future targets; `provenance.mapping: future_shared_q01_q99_no_clip_v1`, `provenance.dataset.force_dim: 6`, and `provenance.dataset.index_sha256` for the paired index |

For `prepared_npz`, `identity.dataset_sha256` binds the manifest to the Sys1
index and statistics. The paired index binds that same `identity` and
`statistics_sha256` for the Sys1 statistics, and its `groups` are a subset of
the Sys1 anchors. The Sys0 statistics bind the paired index digest as above
and record the dataset identity under `provenance.dataset.source`. Prepared
episode windows may hold samples at either episode boundary, with internal
gaps rejected.

Both formats use the following paired `config` object.

```json
{
  "sys1_update_hz": 10,
  "sys0_update_hz": 40,
  "availability_delay": 0.1,
  "sys1_num_steps": 10,
  "phases": 4,
  "schema": "sys1-sys0-joint-four-phase-v1"
}
```
