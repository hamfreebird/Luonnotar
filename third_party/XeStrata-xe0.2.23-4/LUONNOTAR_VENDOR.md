# Vendored XeStrata source (Luonnotar record)

This directory is a source mirror of **XeStrata xe0.2.23-4** for Luonnotar's
2026-12-25 backend direction. It was copied from the pinned local source tree
`D:\Dev\Luonnotar\XeStrata-xe0.2.23-4` (release commit
`58b4325fa06b23f573855de15d0d6bc8de3d7822`, as reported by the matching
`XeStrata-0.2.23-4-windows-x64/app/engine/BUILD.json`).

- Upstream license: LGPL-3.0-or-later with MIT components; see `COPYING`,
  `COPYING.LESSER`, `NOTICE`, `LICENSES/` and `notices/` in this directory.
- The upstream `.claude/` agent-assistant directory was omitted. Everything else
  in the local source tree, including docs, tools and `serve/`, is present.
- Runtime engine binaries (`xestrata-engine.exe` and its DLLs) are not committed
  by Luonnotar's ignore rules; they remain a separately staged runtime artifact.
- Luonnotar's current integration status and supported-model whitelist are in
  `docs/CURRENT_DIRECTION.md` at the repository root. Upstream documents inside
  this third-party directory describe XeStrata's own broader model support; they
  are not Luonnotar's model whitelist.
