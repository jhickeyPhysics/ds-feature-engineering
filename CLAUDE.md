# Project
A python package that provides functionality to automatically generate features from tabular data. These techniques are derived from Kaggle winning processes. This covers both regression and binary classification tasks.

## Tech Stack
- Language: Python 3.11
- Database: Databricks using Apache Spark via PySpark API.
- Package manager: uv

---

## Commands
| Task | Command |
|------|---------|
| Install deps | `uv sync` |
| Run tests | `uv run pytest` |
| Run single test | `uv run pytest tests/test_foo.py::test_bar -xvs` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Type check | `uv run mypy src/` |
| Build | `uv build` |

---

## Architecture
```
examples/               # Python scripts exemplifying package usage with fake data
src/ds_feature_engineering/
  missing/             # Missing value feature engineering functionality
  aggregations/        # Feature engineering using group by aggregations
  interactions/        # Feature engineer relevant interactions
  encoding/          # Target and categorical encoding techniques
  transformations/  # Numerical feature transformations
  oof/             # Out of fold and pseudo labelling functionality
  selection/       # Feature selection functionality - includes removal of leaky features and those which have drifted between train and test sets
  auto.py            # Entrypoint controller that allows user to automatically generate features and select relevant ones leveraging functionality in the module.
tests/
  conftest.py      # Fixtures 
  regression/      # Regression tests
  unit/            # Unit tests
```
---

## Code Style
- Type hints on all functions — parameters and return types
- Prefer named exports over `import *`
- Use `pathlib.Path` over `os.path`
- Docstrings on public functions only following numpy style; inline comments for non-obvious logic
- Utilise dataclasses and pydantic models when defining interfaces
- Every Docstring should contain an example an

---

## Testing
- Unit tests live in `tests/unit`, mirroring `src/ds_feature_engineering/` structure
- Regression tests live in `tests/regression`, mirroring `src/ds_feature_engineering/` structure
- Use `pytest` fixtures from `conftest.py`
- Unit tests mock external services (see `tests/unit/mocks/`)
- Every new feature needs a test; every bug fix needs a regression test

---

## Git Workflow
- Branch naming: `feat/short-description`, `fix/short-description`, `chore/...`
- Commit style: conventional commits — `feat:`, `fix:`, `chore:`, `docs:`
- Never commit directly to `main`
- PRs require passing CI before merge
