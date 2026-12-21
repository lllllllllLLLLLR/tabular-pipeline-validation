# Tabular Pipelines and Cross-Validation

Build a repeatable path from raw tables to predictions using pandas and scikit-learn. The examples combine column-specific preprocessing with cross-validation so transformations can be fitted within each training fold.

[Follow a column transformer](labs/01-sklearn_API_pipeline_columntransformer.ipynb) · [Project index](https://github.com/lllllllllLLLLLR/lllllllllLLLLLR#projects-by-research-area) · Nov 2025 – Mar 2026 source files · GitHub, Oct 2026

![Five stratified splits with and without shuffling. The pattern shows how row order affects fold membership.](docs/figures/folds.png)

_Five stratified splits with and without shuffling. The pattern shows how row order affects fold membership._ [Notebook · cell 100](labs/01-sklearn_API_pipeline_columntransformer.ipynb)

## What to check

Even an imputation median can leak information when computed on the full table. Fit preprocessing inside each training fold and apply the fitted transformation to its validation fold.

Inspect the training and validation indices in the linked notebook before fitting a transformer.

## Preprocessing checks

The [Titanic pipeline](labs/01-sklearn_API_pipeline_columntransformer.ipynb) demonstrates why raw strings and missing values cause model fitting to fail. The two early examples report only the expected input errors. The final pipeline imputes and encodes each column group within each fold and accepts unseen categories. Reproduce the full split with OpenML access. Smoke tests used synthetic missing values and a rare category.

## What’s inside

- **Core labs** (`labs/`): pandas overview, sklearn pipeline /
  ColumnTransformer, cross-validation and metrics, regression and
  classification evaluation, growing trees / forests, a pure-Python
  gradient-boosting walkthrough, and joblib parallelism / caching.
- **End-of-unit assignments** (`assignments/`): autograded numpy, pandas
  and sklearn exercises (question + test files, carried with their original
  LICENSE / README).
- **In-class AI challenges** (`challenges/`):
  - `challenge1/` — starting-kit data-processing scripts (Python + R) for
    the spectral unmixing challenge.
  - `challenge2/`, `challenge3/` — `model.py` submissions (tabular
    baselines).
  - `tokam2d/` — Tokam 2D plasma image competition submission scripts
    (best submission ~0.74 CV).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest assignments/numpy assignments/pandas assignments/sklearn
jupyter lab labs/
```

## Layout

```
labs/                       # DataCamp lab notebooks + helper plotting scripts
assignments/
├── numpy/                  # numpy_questions.py + tests
├── pandas/                 # pandas_questions.py + tests
└── sklearn/                # sklearn_questions.py + tests
challenges/
├── challenge1/starting_kit/    # spectral unmixing starting kit
├── challenge2/                 # tabular model.py
├── challenge3/                 # tabular model.py
└── tokam2d/                    # Tokam 2D submission scripts
```

## Notes

- Lecture slides (`Datacamp-*.pdf`, `Day-01-*.pdf`, `251217_datacamp_tokam.pdf`)
  and the `DataCamp课程.png` cover image are excluded.
- Competition data files (`.h5` spectra, `vmm_flowdata.csv`, `sota_weights.pth`,
  submission `.zip` archives) are not versioned.
