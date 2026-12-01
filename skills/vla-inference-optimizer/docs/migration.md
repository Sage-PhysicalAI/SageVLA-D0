# Directory migration

This copy was imported from revision
`602b20e326e8e4b1831227d18ffb3a8596d840cf` of the original toolkit on 2026-11-30.
The source working tree was clean. [Source metadata](../migration-source.json)
records the source project and revision. Machine-local source and artifact roots
are deliberately null in the public distribution.

The former `skills/vla-inference-optimizer/` contents are now at this toolkit's
root. Other tracked files retain their relative locations, including the Python
package, tests, licenses and documentation. The initial import preserved package
implementations; subsequent work updates resource interfaces and evidence tooling.
Model computation semantics remain unchanged. Scripts and document links use the flattened layout;
the readaptation knowledge snapshot includes the relocated skill and references.
The skill installer now requires an external discovery destination to avoid
linking the complete toolkit recursively into itself.

No Git metadata, caches, build products or model assets were copied. The later
evidence pass bundles selected small historical reports under `evidence/`;
complete experiment trees remain external. The original project was not modified.
Future edits to this skill do not update the original project.

## Historical evidence

Existing `experiments/...` paths in experience variants and cases retain their
original meaning. To inspect them, resolve the part after `experiments/` under
the original toolkit's experiment directory supplied by its owner. Preserve the recorded hashes
when checking evidence. No symlink to the original experiments is created.
Historical archive paths similarly resolve under an explicitly supplied history
root. Use `check_evidence.py --verify-external --source-root ... --history-root ...`.
The public bundle does not host those external originals or record private roots.

The experience catalog and implementation lookup work without those external
artifacts. Catalog validation checks metadata and implementation references;
it does not establish that external evidence is accessible or revalidate its
hashes. Missing artifacts must be reported as unavailable, not as new acceptance.
The [evidence index and checker](evidence.md) now provide that integrity audit,
bundled small reports and derived summaries. Model acceptance remains separate.

## Model-specific runners

The directory migration initially preserved the legacy external deployment
binding. The subsequent entrypoint cleanup replaced model-loading defaults with
required `--target`, `--source`, `--checkpoint` and `--vlm-path` arguments.
Batch and delivery tools now use explicit run manifests and output directories;
report assembly takes explicit architecture and criteria files. The legacy root
is omitted from public source metadata and is not read as configuration.

See [Revo2 entrypoints](../references/models/revo2.md) for the current interface.
Generic scripts require no original toolkit checkout. Revo2 execution still
requires its external service API and compatible assets. Model integration is
outside the migration and public packaging scope. No model inference or GPU
performance acceptance was performed as part of these packaging changes.
