# pandas & scikit-learn Labs — Data Exercises

Lab notebooks, end-of-unit assignments and in-class AI-challenge submissions
from the DataCamp / M1 Data-Camp week.

## Highlights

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

- Coursework / lab exercises and in-class challenge submissions for the
  DataCamp M1 week.
- Lecture slides (`Datacamp-*.pdf`, `Day-01-*.pdf`, `251217_datacamp_tokam.pdf`)
  and the `DataCamp课程.png` cover image are excluded.
- Competition data files (`.h5` spectra, `vmm_flowdata.csv`, `sota_weights.pth`,
  submission `.zip` archives) are not versioned.
