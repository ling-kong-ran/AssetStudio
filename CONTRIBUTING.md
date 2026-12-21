# Contributing to AssetStudio

Thank you for your interest in contributing to **AssetStudio**!

## Core Engineering Principles

Please read [`AGENTS.md`](./AGENTS.md) before submitting a pull request. In brief:

1. **General capabilities only** — never hardcode prompt-keyword regexes, asset-name heuristics, or case-specific patches into production code, skills, or exporters.
2. **Explicit structured contracts** — dispatch on explicit types, schemas, or user choices; return clear actionable errors when required inputs are missing; never silently degrade or double-bill.
3. **Counterexample tests** — every PR touching creative/workflow routing or solvers must include counterexample tests (e.g., renaming/negating prompts cannot change structured outputs).

## Local Checks Before Opening a PR

```bash
node scripts/build-vfx-review.mjs
npm run i18n:check
python scripts/i18n_check.py
npm run build
node tests/backend/test_updates.mjs
node tests/backend/test_platform_build.mjs
python -m pytest tests/backend/test_motion_track_a.py tests/backend/test_vfx_track_b.py tests/backend/test_model3d_track_c.py tests/backend/test_phase3_cross_workshop.py
```
