# Pretraining paths

To load a released student, follow the [single-GPU example](../README.md#pretraining). The model loader uses `D0_CKPT_ROOT`, `INTERNVLA_QWEN_PATH`, `D0_WAN_PATH` and `D0_A15_BASE`. Their defaults are `./release_D0`, `~/models/InternVLA-D0/Qwen3.5-2B`, `~/models/InternVLA-D0/Wan2.2-TI2V-5B` and `~/models/InternVLA-A1.5-base`, respectively.

### Running the original training recipe

Full training requires prepared datasets and runtime modules supplied separately. Set the two backbone paths and `D0_A15_BASE` explicitly in the training environment and use absolute paths shared by all workers.

| Environment variable | Expected contents |
| --- | --- |
| `D0_TRAIN_DATA_ROOT` | Prepared training data, including the frozen M1 row index in `manifest-index-v2/`, immutable GPFS packs in `full-pack-v2/`, calibration and population statistics |
| `D0_TRAIN_QC_ROOT` | Versioned trajectory readers, worker setup and runtime helpers for the original recipe |
| `D0_TRAIN_ADAPTER_ROOT` | Dataset-specific adapter and admission modules referenced by the source manifest |
| `D0_TRAIN_MANIFEST_DIR` | The matching `candidate-entry-manifest.json` and `population-a2/RESULT.json` |
| `D0_TRAIN_RELEASE_ROOT` | The runtime directory for this training job, used by the trajectory workers |
| `D0_TRAIN_SCRATCH_ROOT` | Parent directory for per-node scratch space |
| `D0_TRAIN_OBJECT_MOUNTS` | Colon-separated absolute object-store mount roots that GPFS workers must avoid |
| `D0_HRDEX_ROOT` | Original HRDexDB calibration source tree |
| `D0_M1_RECORD_ROOT` | Original record mount used only by the legacy mounted reader. The v6 GPFS reader opens the packs directly. |

For a training resume, stage the v6 training scripts in a run directory with that run's prepared recipe and recovery files. The recovery code reads `RESUME_BINDING.json`, `FRONTIER_CAPTURE.json`, `ISSUED_FRONTIER.json` and `START_STATE.json` beside the scripts. The checkpoint supplies the saved optimizer state. The captured frontier identifies inputs already issued since that save.
