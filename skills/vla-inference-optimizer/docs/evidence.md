# Retained evidence and report generation

The [evidence index](../evidence/index.json) records the original conclusion,
applicability conditions, artifact location, expected SHA256, observed integrity,
and any JSON-pointer fragment for every catalog variant. File integrity is not
numerical or performance acceptance on the current target. Existing variant
statuses and historical conditions are preserved; the index separately records
`current_target_validation: not_run`. Experience search likewise requires
separate acceptance and does not claim to check file integrity.

## Storage and verification

Small hash-matching JSON/YAML artifacts are copied byte-for-byte into
`evidence/artifacts/`, named by content hash. The default per-file limit is
512 KiB. Larger artifacts and originals containing machine-local paths remain
external with their expected hashes and root-relative locations. The public
index labels these `external_only` and records the exclusion reason. External
root values are null; no public download location is implied. The current index
has 71 artifact records: 59 bundled and 12 external-only (including five withheld
for machine-local paths). Content-addressed files can serve multiple records. No weights, tensor dumps, traces, source snapshots or
complete experiment trees are copied.

- [Performance summaries](../evidence/performance-summaries.json) retain recorded
  decisions and statistics while replacing raw timing arrays with derived sample
  counts, median and extrema. These summaries do not replace the original arrays.
- [Run contexts](../evidence/run-contexts.json) retain observed shapes, actual
  environment/configuration and checkpoint hashes for the later Revo2 runs.
  Public contexts are explicitly labeled sanitized derived summaries: source
  roots are omitted and checkpoint paths use `${CHECKPOINT_ROOT}` plus basename.
  Checkpoint hashes are retained. Raw originals are never rewritten or passed off
  as sanitized copies under their original hashes.
  Every source file is fingerprinted; historical stage-report hashes are used
  where available. Additional context first pinned during packaging is labeled
  `migration_snapshot`, rather than misrepresented as an original recorded hash.
- [Audit result](../evidence/audit.json) is a dated integrity snapshot. Rerun the
  checker to establish current accessibility and integrity.

From the skill root:

```bash
python scripts/check_evidence.py
python scripts/check_evidence.py --verify-external \
  --source-root /new/location/vla-inference-toolkit \
  --history-root /new/location/vla-inference-history
```

The default checks bundled artifacts, derived-summary hashes, catalog freshness
and available JSON pointers. Unbundled files are explicitly
`external_not_checked`; a passing local audit does not mean all evidence is
available. `--verify-external` also reads the original artifacts and archive
manifests, checks their hashes and verifies external JSON pointers. Supply both
root overrides when checking the shipped historical collection. Unconfigured
roots return a structured `root_not_configured` failure, without guessing a path. Missing files,
hash mismatches, stale catalog metadata and invalid pointers are reported and
return a nonzero exit code. A missing original does not invalidate a verified
bundled copy, but a full external audit still reports that missing original.

Archive metadata hashes come from `historical_validation`; nested historical
evidence hashes come from the archived manifest. JSON fragments identify the
specific numerical/performance claim inside a larger report. Both the complete
file hash and the fragment location are checked.

For maintainers with access to the originals, rebuild in a private working copy
after changing catalog entries. This command records local paths and can bundle
private provenance; its output is not ready for public distribution. The release
exporter rejects that private index. Repeat the public preparation described in
[releasing](releasing.md) before exporting:


```bash
python scripts/index_evidence.py \
  --source-root /path/to/original-toolkit \
  --history-root /path/to/vla-inference-history
python scripts/check_evidence.py --verify-external --output evidence/audit.json
```

The source directories are read only. The command writes the skill's evidence
directory and refuses to overwrite a changed content-addressed payload. New
variants with `validation_context.scope: recorded_run` resolve relative references
against this skill; explicit absolute evidence paths retain their external
locations. Rebuild after publishing new variants so the checker can detect stale
or missing index entries.

Historical payloads are outside `references/` and are excluded from the active
knowledge snapshot. Re-adaptation must follow its existing history boundary:
do not use these packaged old selections, outputs or timings as fresh acceptance.
Read them when auditing history or when the user requests that comparison.

## Reports from actual records

`revo2_report.py` writes `run_context.json` from the supplied run's provenance,
input descriptions, numerical comparisons, shape measurements and isolated
operator probes. Hardware and package versions come from provenance, never from
the machine running the report. Configured horizon, steps and dtype are labeled
as configuration; output shapes and trajectory lengths are separate observations.
Candidate operand shapes come from measured probes, not fixed model dimensions.

Repeat counts and sample counts come from actual arrays. Declared warmups in
criteria remain separate from recorded warmups; if the raw record omits them,
`warmups_recorded` is null and the report states that they are unmeasured. Missing
latency samples have `status: not_measured` and display `unmeasured`, never zero.
Declared performance thresholds and repetition/sample requirements drive
`performance_acceptance.json`, recomputed from raw samples.

The assembler preserves explicit workflow gates, Graph coverage, bottleneck
classifications and stopping reasons from the run's `results.json`. It does not
invent inspection, operator-review or service-validation passes from successful
arithmetic. Fill those records with their evidence during the actual workflow.
Missing facts, incomplete gates, invalid samples
or failed thresholds leave the report pending and prevent `--publish`. This can
make an incomplete legacy run pending when reassembled; the original historical
report and catalog conclusion are retained separately and are not rewritten.

For changed previously hashed evidence,
assembly stops before writing any files, preserving the earlier fingerprints.
Rerunning the command cannot re-pin changed evidence and clear that failure.
Restore the recorded originals or start a distinct run for deliberate changes.
Candidate trial records, selection and Graph lifecycle files are also included
in the assembled evidence fingerprints.

`numerical_acceptance.json` checks the declared `numerics` policy against native
outputs, combined outputs, complete configured trajectories, cache comparisons
and physical service outputs. Stage-b output, trajectory, ownership, rollback and
service comparisons are checked separately; final combined acceptance cannot
certify the independent Graph-only route. Required tolerance fields are
`normalized_all32_atol`, `normalized_all32_rtol`, `all10_trajectory_atol`,
`all10_trajectory_rtol`, `physical_actions_atol`, and `force_atol`, with
`finite_required: true`. The legacy `all10` field name does not determine the
observed step count. A top-level pass does not override failed or absent child
checks. A tighter tolerance requires a sufficiently strict recorded comparison
or a recorded maximum absolute error within the new absolute tolerance; it is
not inferred from a pass under looser criteria. Raw comparisons are not rerun.
Every selected optimization needs a retained candidate record in its own stage.

Publication requires a distinct run ID, numerical and performance files, and
recorded operator operand shapes for stage-d candidates. Existing variants and
cases are never overwritten. Published variants identify their exact run and
context artifact; they do not confer acceptance on another model or environment.
Delivery reports reuse the same observed context and sampling descriptions.
The Revo2 publisher includes a whole-loop Graph variant, so it additionally
requires stage-b AE coverage explicitly recorded as whole, with positive observed
graph and replay counts. A partial capture cannot be published as a whole loop.
