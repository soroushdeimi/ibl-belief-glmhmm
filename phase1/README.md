# ML Final Project, Phase 1: data inspection and proposal

Public IBL Brain-Wide-Map behaviour, accessed through the ONE API (CC-BY 4.0).

```sh
pip install ONE-api pandas pyarrow scikit-learn matplotlib
python code/fetch_trials.py   # download trials tables into ibl_cache/ (resumable)
python code/build_table.py    # combine cached tables -> data/bwm_trials.parquet
python code/inspect_data.py   # results/ (json, csv, numbers.tex, baselines_table.tex) and figures/
cd proposal && tectonic -X compile proposal.tex
```

All numbers in the proposal come from `results/numbers.tex` and `results/baselines_table.tex`,
written by `inspect_data.py`. Rerun it after more sessions are downloaded and recompile.
