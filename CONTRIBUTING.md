# Contributing to AssetStudio

Thank you for your interest in contributing to **AssetStudio**!

## Core Engineering Principles

Please read [`AGENTS.md`](./AGENTS.md) before submitting a pull request. In brief:

1. **General capabilities only** — never hardcode prompt-keyword regexes, asset-name heuristics, or case-specific patches into production code, skills, or exporters.
2. **Explicit structured contracts** — dispatch on explicit types, schemas, or user choices; return clear actionable errors when required inputs are missing; never silently degrade.
3. **Counterexample tests** — every PR touching creative/workflow routing or solvers must include counterexample tests (e.g., renaming/negating prompts cannot change structured outputs).

## Local Checks Before Opening a PR

```bash
node scripts/build-pages.mjs
npm run i18n:check
python scripts/i18n_check.py
npm run build
node tests/backend/desktop/test_updates.mjs
node tests/backend/desktop/test_platform_build.mjs
python -m pytest tests/backend/motion/test_motion_from_outside.py tests/backend/vfx/test_vfx_core.py tests/backend/materials/test_model3d_material_delivery.py
```
