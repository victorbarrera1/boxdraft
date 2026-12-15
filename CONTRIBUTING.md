# Contributing to boxdraft

Thanks for helping. Bug reports, label-quality findings and pull requests are
all welcome.

## Set up

```sh
git clone https://github.com/victorbarrera1/boxdraft
cd boxdraft
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

The test suite needs no model and no GPU. A C compiler is used to build a fake
`liblocate_anything` for the C API tests; without one those tests are skipped.

## Branches

- `main` holds released versions only; every release is tagged `vX.Y.Z`.
- `develop` is the integration branch.
- Work on `feature/<short-name>` branched from `develop`, then open a pull
  request into `develop`. Releases go through `release/X.Y.Z`.

## Commits

Small commits, one topic each, in the form `type(scope): description`, where
type is `feat`, `fix`, `docs`, `test`, `refactor`, `style` or `chore`. Keep
code, tests, docs and formatting changes in separate commits when they are
separate topics.

## Before opening a pull request

```sh
ruff check . && ruff format --check .
pytest
```

If your change touches a backend, please also run the tests against a real
build of locate-anything.cpp (`BOXDRAFT_REAL_CLI` / `BOXDRAFT_REAL_LIB`, see the
README) and say in the pull request whether you did.

When reporting a wrong box, include the prompt (`boxdraft prompt ...`), the
model file and mode, and the raw answer from `run/raw/`; most label problems
come from the model, not from boxdraft, and the raw file tells them apart.
