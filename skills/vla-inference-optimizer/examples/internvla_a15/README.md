# InternVLA-A1.5 onboarding

Use the model interpreter and this bundled skill, then supply Codex these roots
independently of their filesystem layout:

- toolkit root: this repository
- target root: the selected internvla-a checkout
- source root: the source actually imported for the selected checkpoint
- variant: e.g. revo2_base or revo2_force
- checkpoint, frozen input fixtures, active service route and numerical criteria

Read the target's docs/internvla_a15_revo2_agent_handoff.md and deployment launch
scripts first. Revo2 may load checkpoint-matched source outside the target's
root InternVLA-A-series directory. Observe module.__file__ and backend selection;
do not infer the active model from old README defaults. Keep source snapshots
external and freeze their dirty/untracked content as well as revision.

Create a pending run using existing, confirmed paths:

```bash
python scripts/init_experiment.py --mode readaptation --model revo2_base --output experiments/internvla_a15/run-001 --model-root /absolute/target --source-root /absolute/actual/source
python scripts/summarize_experiment.py experiments/internvla_a15/run-001
python scripts/check_report.py experiments/internvla_a15/run-001 --stage a
```

The last check must fail until actual a evidence is populated. No default
checkpoint, hardware client or running service is started by this example.
Implement ModelAdapter to expose native/adapted/service paths and operator
inventory. Profile Base/Force branches and AE/VLM independently. Follow stages
a-e and update operator and experience libraries only with actual validated work.
Use a separate Force run. Historical complete adapters/configurations are archived;
the active library provides operator candidates and structural recipes only.
Follow the [fresh comparison protocol](../../references/readaptation.md).
For explicit model-resource arguments, batch manifests and report inputs, read
[Revo2 entrypoints](../../references/models/revo2.md).
