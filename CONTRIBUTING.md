# Contributing to Lomvar

Thanks for helping make Lomvar better. This guide covers local setup, the checks every change must pass, and the principles that shape the project.

## Development setup

Lomvar requires Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## Running checks

Run the test suite:

```bash
pytest
```

Run the linter:

```bash
ruff check src tests
```

## Project principles

- **Zero runtime dependencies.** The package must install and run on the standard library alone. Development tools belong in the `dev` extra.
- **No network calls.** Lomvar never sends data anywhere. Do not add HTTP clients, telemetry, update checks, or anything else that opens a connection.
- **Never output prompt or response text.** Reports, logs, and terminal output show metadata only, such as token counts, model names, and call-site locations. Prompt and response content must never appear in any output.
- **Estimates stay conservative.** Savings figures should under-promise. When in doubt, report a smaller saving and document the assumption.

## Adding a detector

Each detector is a single module that inspects call data and reports one kind of waste.

1. Create one module in `src/lomvar/detectors/`.
2. Register the detector in `ALL_DETECTORS`.
3. Add tests in `tests/` with savings computed by hand. Write the expected numbers in the test with a comment showing the arithmetic, so a reviewer can check them without running the code.
4. Document the detector in `docs/detectors.md`, covering what it flags, the assumptions behind its estimate, and its limits.

## Pull request checklist

Before you request review, confirm that:

- [ ] Tests were added or updated for the change.
- [ ] `ruff check src tests` passes.
- [ ] No network calls were added.
- [ ] No prompt or response text appears in any output.
- [ ] Documentation was updated, including `docs/detectors.md` for detector changes.

Maintainers review every pull request. Please keep changes focused, and open an issue first for larger design changes.
