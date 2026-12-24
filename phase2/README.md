# ML Final Project, Phase 2: baselines and recovery study

Setup (Python 3.13):

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd code
```

Run in this order (seeds are fixed in the scripts; times on a 10-core laptop):

| Command | Output | Time |
|---|---|---|
| `python -m pytest test_models.py` | unit tests | < 1 min |
| `python run_cv.py` | `results/cv_predictions.npz`, `cv_params.json` | ~10 min |
| `python analyze.py` | `baseline_table.csv`, `paired_tests.csv`, `glmhmm_states.csv`, `fig_errors` | < 1 min |
| `python run_synthetic.py` | `results/synthetic_recovery.csv` | ~20 min |
| `python check_lags.py` | `results/lag_sensitivity.json` | < 1 min |
| `python make_tables.py` | `report/*.tex`, `fig_recovery` | < 1 min |

Then `cd ../report && tectonic report.tex`.

**Data.** `data/dev_trials.parquet` holds the development trials (IBL public release, CC-BY 4.0).
To download from the source: `list_sessions.py`, then `fetch_trials.py` (public ONE server).

**Split.** `results/split.csv` (made by `make_split.py`): 103 development mice (all mice seen in
Phase 1) and 50 test mice that were never analysed and are reserved for Phase 3.
Cross-validation folds are `GroupKFold(5)` over the development mice.

**Configuration.** Constants at the top of `run_cv.py` (folds, seed, lags, states),
`run_synthetic.py` (true parameters, sizes, repetitions) and `models.py` (ridge).
