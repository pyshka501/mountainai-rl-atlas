# Development

## Suggested Workflow

1. Start with adapter contracts in `packages/core`.
2. Add environment adapter in `packages/envs/tabular`.
3. Add algorithm adapter in `packages/algos/tabular`.
4. Emit standardized training events.
5. Verify with unit/API/integration tests.

## Quality Gates

- `ruff` for linting.
- `pytest` for tests.
- `mkdocs build` for docs integrity.

## Notes

- Keep all user-facing docs and comments in English.
- Prefer deterministic seeds in tests.
- Avoid coupling UI to algorithm-specific internals.
