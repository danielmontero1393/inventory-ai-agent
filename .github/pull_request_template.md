## Summary

<!-- One or two sentences: what this PR does and why. -->

## Changes

-

## Design decisions

<!-- Trade-offs or choices worth explaining. Delete this section if there are none. -->

## How to test

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

## Checklist

- [ ] Tests pass locally
- [ ] Tried against a running Inventory API (if agent behavior changed)
- [ ] README updated (if behavior or setup changed)
