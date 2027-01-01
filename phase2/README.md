# ML Final Project, Phase 2: baselines and recovery study

Setup (Python 3.13):

```sh
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd code
```

Run in this order (seeds are fixed in the scripts; times on a 10-core laptop):

| Command | Output | Time |
|---|---|---|
| `python fetch_trials.py` | `data/bwm_trials.parquet` | depends on network |
| `python make_dev.py` | `data/dev_trials.parquet` | not timed |
| `python -m pytest test_models.py` | unit tests | < 1 min |
| `python run_cv.py` | `results/cv_predictions.npz`, `cv_params.json` | ~10 min |
| `python analyze.py` | `baseline_table.csv`, `paired_tests.csv`, `glmhmm_states.csv`, `fig_errors` | < 1 min |
| `python run_synthetic.py` | `results/synthetic_recovery.csv` | ~20 min |
| `python check_lags.py` | `results/lag_sensitivity.json` | < 1 min |
| `python make_tables.py` | `report/*.tex`, `fig_recovery` | < 1 min |
| `python session_qc.py` (after `fetch_trials.py`, before Phase 3) | `split.csv` QC columns, `session_qc.csv`, `qc_thresholds.json`, `qc_report.json` | < 1 min |

Then `cd ../report && tectonic report.tex`.

**Data.** Trial data (IBL public release, CC-BY 4.0) is not committed; `fetch_trials.py` and `make_dev.py` create it.

**Split.** `results/split.csv` (made by `make_split.py`): 103 development mice (all mice seen in
Phase 1) and 50 test mice that were never analysed and are reserved for Phase 3.
Cross-validation folds are `GroupKFold(5)` over the development mice.

## Belief-GLM-HMM
| Command | Output |
|---|---|
| `python run_ablations.py` | `results/ablations/`: paired tests, per-mouse log-likelihood, parameters |
| `python table5_belief.py` | `results/table5/`: state table, mouse bootstrap, draft paragraph |
| `python make_ablation_tex.py` | `report/ablations_section.tex` |
| `python make_table5_tex.py` | `report/tab_belief_states.tex`, `numbers_belief.tex` |

| Script | Parameter | Effect |
|---|---|---|
| `run_ablations.py` | (none) | all mice, with and without low-performance sessions |
| `run_ablations.py` | `--all-only` | skip the run without low-performance sessions |
| `run_ablations.py` | `--pilot` | random third of the mice, first look only; adds `_pilot` to the folder |
| `run_ablations.py` | `--quick` | smoke test, not reportable; adds `_quick` to the folder |
| `table5_belief.py` | (none) | 200 bootstrap refits |
| `table5_belief.py` | `--boot=N` | N bootstrap refits |
| `table5_belief.py` | `--quick` | smoke test (4 refits by default), not reportable; writes to `table5_quick/` |
| `make_ablation_tex.py` | `--draft` | allow missing sessions; the text says so |
| `make_ablation_tex.py` | `--from-csv` | build from the result files without trial data |


Delete the output folder after changing the model or data, because finished fits are reused.

## Session-quality control (required before Phase 3)

The frozen mouse-level assignments in `results/split.csv` are retained. Before
Phase 3, download the trial table and run the behaviour-only QC from the
`phase2/code` directory:

```sh
python fetch_trials.py
python session_qc.py
```

`fetch_trials.py` writes `phase2/data/bwm_trials.parquet` through the public IBL
ONE API. In `results/split.csv`, `eid` is `subject/date/number`
(e.g. `NYU-29/2020-09-21/001`) for Dev sessions and an IBL UUID for Test sessions;
`session_qc.py` matches both against the trial table. Running `make_split.py`
rewrites `split.csv` without `qc_pass`, so run `session_qc.py` again after it.
`session_qc.py` uses the existing `results/split.csv` assignments and
trial-table metadata/behaviour only. It does not import, fit, or score any
model.

The two numeric cut-offs are calibrated **only on Dev sessions** using the
lower 5th percentile of the Dev-session distribution:
- `minimum_trials`: lower 5th percentile of the number of trial-table rows per
  Dev session, rounded up to an integer;
- `minimum_accuracy_100`: lower 5th percentile of per-session accuracy on
  absolute contrast 1.0. Accuracy is correct left/right choices divided by
  answered left/right choices at that contrast; no-go choices are excluded.

The third condition is presence of at least one contiguous biased block
(`probabilityLeft` equal to 0.2 or 0.8). The same frozen thresholds and the
same three conditions are then applied to Dev and Test. Test behaviour is
used only for this metadata/simple-behaviour QC application, never to choose
thresholds or to fit/score a model.

Outputs:
- `results/qc_thresholds.json`: frozen numeric thresholds and definitions;
- `results/session_qc.csv`: per-session QC measurements and individual rule
  pass/fail flags;
- `results/split.csv`: original `eid`/mouse/lab/split assignments plus
  `qc_pass` and QC measurements;
- `results/qc_report.json`: sessions and mice removed by each rule and by the
  combined rule, separately for Dev and Test.

The script stops with an explicit error if any session in the frozen split is
missing from the downloaded trial table; it does not silently count missing
sessions as QC failures. Re-run `fetch_trials.py` and resolve download failures
before running QC.

Result (sessions removed / mice left with no passing session):

| Rule | Dev (330 sessions, 103 mice) | Test (213 sessions, 50 mice) |
|---|---|---|
| Fewer than 404 trials | 17 / 2 | 55 / 5 |
| Accuracy at 100% contrast below 0.905 | 17 / 5 | 65 / 12 |
| No biased block | 0 / 0 | 5 / 1 |
| Any rule | 30 / 6 | 87 / 16 |

The rule removes a much larger share of Test (41%) than Dev (9%) sessions. The thresholds
come from Dev only and were not changed after seeing this.

**Configuration.** Constants at the top of `run_cv.py` (folds, seed, lags, states),
`run_synthetic.py` (true parameters, sizes, repetitions) and `models.py` (ridge).