# Pretraining

To load the pretrained SageVLA-D0-Base policy on one GPU, follow [Load Base](../README.md#load-base). The [download commands](../README.md#download-the-weights) set these variables for the current shell. The table shows the defaults used when a variable is unset.

| Variable | What the loader reads | Default if unset |
| --- | --- | --- |
| `D0_CKPT_ROOT` | Root containing the downloaded SageVLA-D0 checkpoints | `./release_D0` |
| `INTERNVLA_QWEN_PATH` | Qwen3.5-2B model, processor and tokenizer | `~/models/InternVLA-D0/Qwen3.5-2B` |
| `D0_WAN_PATH` | Wan2.2-TI2V-5B video model files | `~/models/InternVLA-D0/Wan2.2-TI2V-5B` |
| `D0_A15_BASE` | InternVLA-A1.5-base weights used to construct the policy before loading the D0 weights | `~/models/InternVLA-A1.5-base` |

## Training System 1

The [training loop](training/train.py) uses the [trajectory sampler](trajectory_sampling/full_pool_sampler.py) and the distributed input pipeline. Reproducing the original training run requires prepared datasets, source manifests and cluster runtime modules that are not distributed with this release. To train on your own data, start from SageVLA-D0-Base and follow the [post-training guide](../posttrain/README.md). Set `INTERNVLA_QWEN_PATH`, `D0_WAN_PATH` and `D0_A15_BASE` explicitly in the training environment and use absolute paths shared by all workers.

| Environment variable | Expected contents |
| --- | --- |
| `D0_TRAIN_DATA_ROOT` | Prepared training data, including the vision–language sample index (`vision_language/index/`), packed sample bytes (`vision_language/packs/`), calibration and normalization statistics |
| `D0_TRAIN_QC_ROOT` | Trajectory readers, worker setup and runtime helpers for the original recipe |
| `D0_TRAIN_ADAPTER_ROOT` | Dataset-specific adapter and admission modules referenced by the source manifest |
| `D0_TRAIN_MANIFEST_DIR` | The matching `sources.json` (dataset adapters and splits) and `population.json` (eligible training windows) |
| `D0_TRAIN_RELEASE_ROOT` | The runtime directory for this training job, used by the trajectory workers |
| `D0_TRAIN_SCRATCH_ROOT` | Parent directory for per-node scratch space |
| `D0_TRAIN_OBJECT_MOUNTS` | Colon-separated absolute object-store mount roots that GPFS workers must avoid |
| `D0_HRDEX_ROOT` | Original HRDexDB calibration source tree |
| `D0_M1_RECORD_ROOT` | Original record mount used only by the legacy mounted reader. The GPFS reader opens the packs directly. |

For existing installations, set `D0_PRETRAIN_LAYOUT` to a local JSON file to use the directories already on disk. Its optional `paths` object maps the relative names above to existing paths. For example, `{"paths": {"vision_language/packs": "/data/vqa/packed_records"}}` selects the existing pack directory. When using archived training recipes, the optional `identifiers` object maps descriptive identifiers to the exact values recorded by the producing run. All workers must use the same layout.

### Resuming an interrupted pretraining run

To resume a run, keep the repository’s pretraining directory layout and place that run’s recipe and recovery files alongside [train.py](training/train.py). The training checkpoint restores the saved optimizer state. The recovery files record which inputs the data loader had already issued after that checkpoint, so training can continue without replaying them.

The recovery code expects four files from the interrupted run: `RESUME_BINDING.json`, `FRONTIER_CAPTURE.json`, `ISSUED_FRONTIER.json` and `START_STATE.json`. These files are only needed to resume pretraining. To use the released Base weights, follow [Load Base](../README.md#load-base).

## Training System 0

The [position-force pretraining recipe](sys0/README.md) uses the same 13-channel Sys0 model as the post-training and deployment stages. It includes the three-source sampler, online frozen System 1 guidance, and a single-GPU check of the exported post-training initialization.
