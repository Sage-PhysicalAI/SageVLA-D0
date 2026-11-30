# License scope

The standalone distribution consists only of the directory containing this
toolkit's `SKILL.md` and `pyproject.toml`. Its original work retains the existing
[MIT license](../LICENSE). Adapted third-party files retain the notices and
license terms identified in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md):

| Material | License / notice |
| --- | --- |
| Toolkit original code and documentation | MIT, toolkit `LICENSE` |
| Dexmal-derived implementations | MIT, `LICENSES/MIT-Dexmal.txt` |
| Limx Dynamics Apache-derived implementations | Apache-2.0, `LICENSES/Apache-2.0.txt` and source notices |
| FLA-derived short-sequence implementation | MIT, `LICENSES/MIT-FLA.txt` |

These licenses and attributions are preserved, not replaced by a new license.
The source release includes all notices and full third-party license texts;
Python wheels include them as license files as well.

The enclosing InternVLA repository has a separate CC BY-NC-SA 4.0 license. This
directory's MIT license does not grant rights to that repository's other files.
The standalone exporter includes only this toolkit; it does not include or
relicense the enclosing repository. When embedding the skill in another
repository, retain these directory-level license files and identify this scope
in that repository's license documentation.

External model repositories, checkpoints, tokenizers, datasets and deployment
service implementations are not distributed here. Users obtain those resources
separately under their respective terms. A hash or historical reference to an
external artifact does not include that artifact or grant rights to it.
