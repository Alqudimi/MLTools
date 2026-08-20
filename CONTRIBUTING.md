# Contributing to MLTools

Thank you for considering contributing to MLTools. This document explains how to
get set up and how contributions are reviewed.

## Getting Started

Install the library and the test dependencies in an isolated environment:

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-test.txt
```

## Running Tests

All behavior contracts are verified by the `pytest` suite in `tests/`. Run the
full suite before opening a pull request:

```bash
pytest tests/
```

The legacy smoke script `test_mltools.py` is also kept in the repository and
should continue to pass.

## Adding Tests

New public behavior must be covered by contract tests under `tests/`. Tests
should be organized by module (for example `test_preprocessing.py`) and grouped
in classes describing the API surface they verify. Each test should assert the
behavioral contract (input validation, edge cases, error paths, output shape),
not internal implementation details.

## Pull Requests

Pull requests are reviewed against the following checklist:

1. Does the change fix a real bug or add verifiable value?
2. Are new behaviors covered by tests that pass locally?
3. Does the existing smoke script (`test_mltools.py`) still pass?
4. Are there no secrets, credentials, or unrelated changes in the diff?

Describe the problem, the reason, the solution, and the tests in the pull
request description so reviewers can assess impact quickly.
