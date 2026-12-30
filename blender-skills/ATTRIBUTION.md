# Attribution

The skill content in this directory is vendored from
**[EL4CTEO/blender-skills](https://github.com/EL4CTEO/blender-skills)**
("Blender Agent Skills"), copyright the original authors, used under the
MIT license reproduced in [`LICENSE.upstream`](LICENSE.upstream).

- `skills/` is a verbatim copy of the upstream `skills/` directory (28 skills,
  2026-12 checkout). The Python tool scripts (`scripts/*.py`) are upstream
  work and run inside Blender's embedded Python via `bpy`; they are **not**
  rewritten.
- The upstream `run_in_blender.py` host runner is **replaced** in Sophia by the
  Rust binary `sophia-blender` (crate `rust/sophia-blender`), which implements
  the same contract: tool catalog, `--tool/--list/--which/--expr`, `--blend`,
  `--empty`, `--user-prefs`, `--require-pass`, `@@JSON@@` forwarding and exit
  codes 0/1/2/3. Use `sophia-blender run …` (or `sophia blender …`) wherever
  upstream docs say `python run_in_blender.py …`.
- `sophia-blender install` packages the bundle for the user-level skill
  directories scanned by both frontends (`~/.config/njn/skills`,
  `~/.config/sophia-code/skills`) and provisions a Blender binary.

Upstream keeps moving; to refresh the vendored copy, re-copy `skills/` from a
newer checkout and re-run `rust/bin/… validate` style checks upstream provides.
Do not edit vendored files in place except where a Sophia-specific note says
otherwise.