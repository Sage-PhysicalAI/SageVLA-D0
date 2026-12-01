# Revo2 knowledge-only re-adaptation workspace

The active toolkit retains experience, guarded operator candidates, generic
runtime and native service access. It does not ship the previously completed
Revo2 acceleration adapter or a ready-to-use accepted deployment combination.
Selected historical timing records are bundled for provenance only; see
[evidence handling](evidence.md) for availability and verification. No new model optimization or latency acceptance has been performed by
this reorganization.

## Start a new experiment

Use the model's existing interpreter and actual imported source. Read the
target's handoff document and verify the paths; the placeholders below are not
automatically inferred from the repository name.

```bash
python scripts/init_experiment.py --mode readaptation --model revo2_base \
  --output experiments/revo2_base_new --model-root /absolute/model/checkout \
  --source-root /absolute/checkpoint-matched/src
python scripts/search_experiences.py --component ae --backend triton
python scripts/check_report.py experiments/revo2_base_new --stage a
```

The last command must fail until actual stage-a evidence exists. Use a separate
directory for Force. The initializer creates pending a-e reports, active knowledge
hashes and a pending comparison plan. Re-freeze source and knowledge identities
if implementation changes during the run. It never imports the old deployment.

The native-only loopback service preserves the target's actual PolicyServer:

```bash
python tools/a15_native.py --target /absolute/model/checkout \
  --model revo2_base --source /absolute/checkpoint-matched/src \
  --checkpoint /absolute/checkpoint-directory --vlm-path /absolute/vlm-assets --port 8800
```

All model-loading runners require these explicit resources. Batch, report and
delivery paths are also explicit; see [Revo2 entrypoints](../references/models/revo2.md).

The fresh 20261025 readaptation adds a separate explicit deployment in
`adapters/internvla_a15/deployment.py` and `tools/revo2_serve.py`. It is newly
implemented from the native source and active recipes. Its current offline
evidence, selected checkpoint-specific configurations, rejected attempts and
rollback commands are under
the original toolkit's `experiments/revo2_readapt_20261025/`, starting with
`README.md` and `RUNBOOK.md`. These files are external to this migrated skill;
see [migration scope](migration.md). The presence of
this implementation does not certify incomplete gates: use the actual per-model
`results.json`, stage reports and acceptance artifacts. No archived complete
deployment or reference-project experiment is imported.

Omit fixed noise in ordinary serving. `--validation-noise /absolute/noise.npy`
is only for offline comparison. No hardware client/controller is loaded. The
target's independent standard server entry remains available without toolkit.
There is no active `fused`/`partitioned` installer or old-config switch.

Read [retained lessons](../references/revo2-lessons.md)
and [comparison protocol](../references/readaptation.md).
Native timings, Graph timings, new-operator ablations and full service samples
must all be measured anew. Existing implementations are candidates, not accepted
choices for the new integration.

## Historical preservation and recovery

Archive ID: `internvla_a15_before_readaptation_20261025`.
Owners of the archive supply its parent directory with `--history-root`; the
archive ID is resolved beneath that directory. Public
[`migration-source.json`](../migration-source.json) omits machine-local locations.
The archive is not relative to this relocated skill. The archive is not imported, searched
or required by the active toolkit.

`toolkit_before/` preserves the source/skill/tools/tests/docs before edits,
including dirty and untracked files; `git_status.txt` and `git_diff.patch`
record Git state. `experiments/` holds the three former model experiment trees.
`retired/` contains the withdrawn adapter, deployment and reporting tools/tests.
`manifest.json` records SHA256 and size for 4895 archived files, with manifest
SHA256 `44309614fe147d0a0ede4f98614a10e4e82f88262a26e4e69b2501133e65a2aa`.
`reorganization.json` records moved paths. Additional preserved model-case moves
are listed in `knowledge_moves.json` when present.

An evaluator may verify those hashes and inspect historical evidence after new
results are frozen. For recovery, copy the archived toolkit into a separate
checkout/environment, restore the experiment directories there and review its
absolute paths/fingerprints before use. Do not overlay it onto new user work or
claim its old deployment configuration validates this reorganized version.
No target checkout, checkpoint or checkpoint source snapshot was changed.
