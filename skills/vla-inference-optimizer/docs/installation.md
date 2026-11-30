# Installation and skill discovery

Use the target model's interpreter. Inspect `scripts/doctor.py` output before
changing dependencies. `pyproject.toml` has independent reference, triton,
tilelang and test extras; torch/backend/compiler compatibility is environment
specific. An editable install with `--no-deps` uses existing dependencies and
does not silently upgrade a working model environment.

The directory containing `SKILL.md` is the toolkit root, with `references/`,
`src/`, `scripts/`, `tools/` and `docs/` alongside it. Run tools by absolute path
from any working directory, or change into this directory for relative commands.
For a standalone source release, extract the archive and use Python 3.10 or newer:

```bash
tar -xzf vla-inference-optimizer.tar.gz
cd vla-inference-optimizer
python -m pip install -e .
python scripts/doctor.py
python scripts/search_experiences.py --validate
python scripts/check_evidence.py
```

The base install requires PyYAML, not a GPU or model assets. If dependencies are
already present, add `--no-deps` to the install command. Reference tests need the
`[test]` extra; GPU backend tests require their respective compatible backend.
For a source checkout, change into its directory containing `SKILL.md` and use
the same commands. No original toolkit checkout or historical archive is required.

From the enclosing model repository, the editable install is:

```bash
python -m pip install -e skills/vla-inference-optimizer --no-deps
python skills/vla-inference-optimizer/scripts/doctor.py
```

The Python wheel does not include the skill instructions or experience data;
retain this complete directory for the workflow. Direct script execution adds
its own bundled `src/` to the import path and does not require an editable install.

From the toolkit root, `python scripts/install_skill.py --destination
/path/to/workspace/.agents/skills` links the complete skill into a selected
workspace discovery directory. The destination is required and must be outside
the skill, avoiding recursive links inside the bundled directory. It never replaces
an existing different directory/link. The user must open that discovery scope
in a Codex session that supports project skills; existing sessions may need to
refresh/reopen. Alternatively explicitly request reading the canonical SKILL.md.
No global settings or user skills are changed by default.

Instructions, references, executable package and technical docs are bundled
together. Resolve any discovery symlink to the canonical skill directory before
following links or running tools. After moving the directory, recreate discovery
links and any editable package install that points to the old location.

For a target project, declare toolkit root, target root and actual imported source root separately,
and edit only explicitly scoped target integration code. Checkpoint-matched
snapshots and module search order must be captured in provenance.
The containing model repository is not automatically selected as a model target.
See [migration scope](migration.md) for external historical evidence and legacy
Revo2 runner bindings.
