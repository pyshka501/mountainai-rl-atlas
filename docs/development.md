# Development

## Local Workflow

1. Sync Python dependencies:

```bash
uv sync
```

2. Install web dependencies:

```bash
cd apps/web && npm install
```

3. Start API + worker + web (manual or `bash scripts/dev.sh`).

## Testing

Run all tests:

```bash
uv run pytest
```

Focused suites:

```bash
uv run pytest tests/unit
uv run pytest tests/api
uv run pytest tests/integration
```

## Linting and Docs Validation

```bash
uv run ruff check .
uv run mkdocs build
```

## Suggested Contribution Flow

1. Update or extend shared contracts in `packages/core` when needed.
2. Implement environment/algorithm behavior in `packages/envs/tabular` or `packages/algos/tabular`.
3. Keep event payloads compatible with `TrainingEvent` schema.
4. Validate end-to-end behavior through API and integration tests.
5. Update docs pages whenever behavior or endpoints change.

## Design Constraints

- Favor deterministic behavior with explicit seeds.
- Keep adapters decoupled from UI implementation details.
- Preserve stable event and artifact formats for replay tooling.
