# Project instructions

This repository implements an experience-driven optimization workflow. Use
`SKILL.md` for model optimization tasks. Read its
references progressively. Project source and skill must use matching revisions.

- Keep target model repositories, checkpoints and services external. Confirm
  the actual imported source; capture dirty changes and untracked source in the
  baseline. Never infer the active backend from a model's name or directory.
- Follow stages a through e. Stage b changes graph execution plumbing only.
  Stage b passing means adaptation complete, not operator optimization complete.
- Every stage reports AE denoising, VLM, pure model and full service latency.
  Unmeasured values stay unmeasured; unsupported measurements block completion.
- AE and VLM need separate shape inventories, cache contracts and validations.
  Search experience for every operator before exploring new candidates.
- Keep reference implementations independent. Backend imports must be lazy;
  unsupported implementations fail explicitly unless fallback was requested.
- Add accepted kernels to `src/`, experience and variants to skill references,
  and evidence to experiments. A source-reviewed recipe is not a validated kernel.
- New knowledge needs provenance and retained/rejected reasons. Preserve related
  variants rather than overwriting previous applicability conditions.
- Run `python -m pytest -q`, skill validation, catalog validation and meaningful
  CLI smoke checks. GPU performance claims require separate actual GPU runs.
- No automatic hardware motion or live deployment is part of toolkit tests.
