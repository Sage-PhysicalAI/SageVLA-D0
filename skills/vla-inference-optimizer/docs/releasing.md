# Standalone source releases

Release the complete `vla-inference-optimizer/` directory. It can be placed under
`skills/` in a repository or extracted as a standalone toolkit. A Python wheel
contains executable package code, not the skill instructions and experience
catalog, so it is not a substitute for the source release.

From the skill root, using an environment with the test dependencies installed:

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q
python scripts/search_experiences.py --validate
python scripts/check_evidence.py
python scripts/export_release.py --output /tmp/vla-inference-optimizer.tar.gz
```

The output must be outside the skill directory and must not already exist.
The exporter requires the toolkit license, all three third-party license texts,
attribution notices and skill UI metadata, and validates catalog implementation
references against the bundled source. It checks local evidence integrity, rejects configured external roots,
machine home-directory paths and private-key markers, and uses an explicit set
of source directories. It excludes local experiments, caches, build products,
model assets and the enclosing repository. Unexpected file types or symlinks in
the selected source directories fail the export. This is a packaging check, not
a general-purpose secret scanner or a legal review.

The archive has a single `vla-inference-optimizer/` root and includes
`release-manifest.json` with SHA256 and size for every other file. Archive entries
omit local owner names and timestamps. Identical input files produce the same
archive bytes. The script prints the archive SHA256 for distribution checks.
It creates a local file only; it does not upload, create a repository or publish
a release.

## Historical evidence in the public profile

The checked-in public index uses null external roots and keeps the original
artifact hashes and root-relative locators. Original files containing local
paths are external-only, with an explicit exclusion reason. Bundled originals
are unchanged. Public run contexts are separately identified derived summaries:
local roots are omitted, checkpoint paths use a symbolic root, and file hashes
are preserved. Summary hashes are recalculated independently of original hashes.

External-only records mean the original is not included and has no download
location supplied by this release. A successful local audit reports those as
`external_not_checked`. Original owners can supply source/history roots to
verify all original artifacts. Neither audit is new model acceptance.

If a maintainer rebuilds the index from private originals, do so in a private
working copy. Before bringing that evidence into a public tree:

1. Omit local root values in the index and migration metadata.
2. Retain hashes and locators for withheld originals, set their `bundled_path`
   to null and record why they are external-only; remove their payload copies
   from the public tree, preserving the private originals.
3. Sanitize only derived summaries and label the transformations. Update their
   own index hashes, never the original-artifact hashes or catalog conclusions.
4. Update bundle counts and sizes, rerun the local audit with
   `--output evidence/audit.json`, and run the exporter again.

## Validation boundary

Extract the generated archive into a new directory and repeat the catalog and
local evidence checks there. Follow [installation](installation.md) for an
isolated Python install. Run model CLI `--help` without model assets to verify
entrypoint portability. The original toolkit and private historical roots are
not needed for these operations.

Migration and public packaging do not require a D0 adapter, loading checkpoints,
GPU performance testing or a running robot service. GPU tests may be skipped in
the CPU check; report that honestly. Historical results remain tied to their
recorded environments. New model performance claims require separate validation.

Keep the existing [license scope](licensing.md) and third-party notices with the
release. Publish only the reviewed skill package to the chosen public destination.
