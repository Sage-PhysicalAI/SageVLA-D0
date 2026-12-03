# Pretraining

To load the pretrained SageVLA-D0-Base policy on one GPU, follow [Load Base](../README.md#load-base). The [download commands](../README.md#download-the-weights) set the following paths.

| Variable | What the loader reads | Default |
| --- | --- | --- |
| `D0_CKPT_ROOT` | Root containing the downloaded SageVLA-D0 checkpoints | `./release_D0` |
| `INTERNVLA_QWEN_PATH` | Qwen3.5-2B model, processor and tokenizer | `~/models/InternVLA-D0/Qwen3.5-2B` |
| `D0_WAN_PATH` | Wan2.2-TI2V-5B video model files | `~/models/InternVLA-D0/Wan2.2-TI2V-5B` |
| `D0_A15_BASE` | InternVLA-A1.5-base weights used to construct the policy before loading the D0 weights | `~/models/InternVLA-A1.5-base` |

## Training System 1

The [training loop](training/train.py) uses the [trajectory sampler](trajectory_sampling/full_pool_sampler.py) and the distributed input pipeline. Full training requires prepared datasets and runtime modules supplied separately. Set `INTERNVLA_QWEN_PATH`, `D0_WAN_PATH` and `D0_A15_BASE` explicitly in the training environment and use absolute paths shared by all workers.

| Environment variable | Expected contents |
| --- | --- |
| `D0_TRAIN_DATA_ROOT` | Prepared training data, including the fixed row index for vision–language examples (M1) in `manifest-index-v2/`, immutable GPFS packs in `full-pack-v2/`, calibration and population statistics |
| `D0_TRAIN_QC_ROOT` | Versioned trajectory readers, worker setup and runtime helpers for the original recipe |
| `D0_TRAIN_ADAPTER_ROOT` | Dataset-specific adapter and admission modules referenced by the source manifest |
| `D0_TRAIN_MANIFEST_DIR` | The matching `candidate-entry-manifest.json` and `population-a2/RESULT.json` |
| `D0_TRAIN_RELEASE_ROOT` | The runtime directory for this training job, used by the trajectory workers |
| `D0_TRAIN_SCRATCH_ROOT` | Parent directory for per-node scratch space |
| `D0_TRAIN_OBJECT_MOUNTS` | Colon-separated absolute object-store mount roots that GPFS workers must avoid |
| `D0_HRDEX_ROOT` | Original HRDexDB calibration source tree |
| `D0_M1_RECORD_ROOT` | Original record mount used only by the legacy mounted reader. The GPFS reader opens the packs directly. |

### Resuming an interrupted pretraining run

To resume a run, keep the repository’s pretraining directory layout and place that run’s recipe and recovery files alongside [train.py](training/train.py). The training checkpoint restores the saved optimizer state. The recovery files record which inputs the data loader had already issued after that checkpoint, so training can continue without replaying them.

The recovery code expects four files from the interrupted run: `RESUME_BINDING.json`, `FRONTIER_CAPTURE.json`, `ISSUED_FRONTIER.json` and `START_STATE.json`. These files are only needed to resume pretraining. To use the released Base weights, follow [Load Base](../README.md#load-base).
