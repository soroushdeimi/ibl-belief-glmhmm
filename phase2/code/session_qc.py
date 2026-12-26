"""Pre-Phase-3, behaviour-only session QC.

Thresholds are calibrated from development sessions only (never test mice):
  * minimum trials: lower 5th percentile of Dev session trial counts;
  * minimum 100%-contrast accuracy: lower 5th percentile of Dev session
    accuracies, where accuracy is correct choices / choices (no-go excluded);
  * biased-block requirement: at least one contiguous block with
    probabilityLeft equal to 0.2 or 0.8.

The thresholds are written to results/qc_thresholds.json before being
applied unchanged to both Dev and Test. No model is imported, fitted, or
scored here.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "bwm_trials.parquet"
SPLIT = ROOT / "results" / "split.csv"
RESULTS = ROOT / "results"
CALIBRATION_QUANTILE = 0.05
FULL_CONTRAST = 1.0
BIASED_PROBABILITIES = (0.2, 0.8)


def count_biased_blocks(probability_left: pd.Series) -> int:
    """Count contiguous 0.2/0.8 probabilityLeft runs within one session."""
    p = pd.to_numeric(probability_left, errors="coerce").to_numpy(dtype=float)
    if p.size == 0:
        return 0
    # A new run begins when probabilityLeft changes. NaNs are boundaries,
    # not evidence of a biased block.
    same_as_previous = np.zeros(p.size, dtype=bool)
    same_as_previous[1:] = (
        np.isfinite(p[1:]) & np.isfinite(p[:-1]) & (p[1:] == p[:-1])
    )
    run_start = ~same_as_previous
    run_id = np.cumsum(run_start)
    count = 0
    for rid in np.unique(run_id):
        vals = p[run_id == rid]
        if vals.size and np.isfinite(vals[0]) and any(
            np.isclose(vals[0], b, atol=1e-8) for b in BIASED_PROBABILITIES
        ):
            count += 1
    return count


def session_metrics(trials: pd.DataFrame) -> pd.DataFrame:
    """Compute only metadata/simple-behaviour QC measures per eid."""
    required = {
        "eid", "subject", "lab", "trial", "contrastLeft",
        "contrastRight", "choice", "probabilityLeft",
    }
    missing = sorted(required - set(trials.columns))
    if missing:
        raise ValueError(f"Trial table is missing required columns: {missing}")

    rows = []
    for eid, g in trials.groupby("eid", sort=True):
        g = g.sort_values("trial")
        cl = pd.to_numeric(g["contrastLeft"], errors="coerce").to_numpy(float)
        cr = pd.to_numeric(g["contrastRight"], errors="coerce").to_numpy(float)
        choice = pd.to_numeric(g["choice"], errors="coerce").to_numpy(float)
        # IBL signed contrast convention: right stimulus is contrastRight
        # present; left stimulus is contrastLeft present. At full contrast
        # the absolute signed contrast is exactly 1.
        signed_contrast = np.nan_to_num(cr, nan=0.0) - np.nan_to_num(cl, nan=0.0)
        full = np.isclose(np.abs(signed_contrast), FULL_CONTRAST, atol=1e-8)
        # IBL choice convention: -1 = right, +1 = left, 0 = no-go.
        answered = np.isfinite(choice) & (choice != 0)
        full_answered = full & answered
        stimulus_right = np.isfinite(cr) & ~np.isfinite(cl)
        choice_right = choice == -1
        n_full = int(full.sum())
        n_full_answered = int(full_answered.sum())
        n_correct = int((full_answered & (choice_right == stimulus_right)).sum())
        accuracy = (
            float(n_correct / n_full_answered)
            if n_full_answered else np.nan
        )
        n_biased = count_biased_blocks(g["probabilityLeft"])
        rows.append({
            "eid": str(eid),
            "subject": str(g["subject"].iloc[0]),
            "lab": str(g["lab"].iloc[0]),
            "n_trials": int(len(g)),
            "n_full_contrast_trials": n_full,
            "n_full_contrast_choices": n_full_answered,
            "n_full_contrast_correct": n_correct,
            "accuracy_100": accuracy,
            "n_biased_blocks": n_biased,
            "has_biased_blocks": bool(n_biased >= 1),
        })
    return pd.DataFrame(rows)


def calibrate_thresholds(metrics: pd.DataFrame, quantile: float = CALIBRATION_QUANTILE) -> dict:
    """Derive both numeric cut-offs exclusively from Dev-session distributions."""
    if not 0 < quantile < 0.5:
        raise ValueError("Calibration quantile must be between 0 and 0.5.")
    if metrics.empty:
        raise ValueError("No development sessions available for QC calibration.")
    acc = metrics["accuracy_100"].dropna().to_numpy(float)
    if acc.size == 0:
        raise ValueError("No Dev session has an answered 100%-contrast trial.")
    return {
        "calibration_source": "development sessions only",
        "calibration_quantile_lower_tail": quantile,
        "minimum_trials": int(math.ceil(
            np.quantile(metrics["n_trials"].to_numpy(float), quantile)
        )),
        "minimum_accuracy_100": float(np.quantile(acc, quantile)),
        "minimum_biased_blocks": 1,
        "accuracy_definition": (
            "correct left/right choices at abs(contrastRight-contrastLeft)=1 "
            "divided by answered left/right choices at that contrast; no-go excluded"
        ),
        "trial_count_definition": "all rows in the session trial table",
        "biased_block_definition": (
            "a contiguous run where probabilityLeft is 0.2 or 0.8"
        ),
    }


def apply_thresholds(metrics: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    out = metrics.copy()
    out["qc_trials_pass"] = out["n_trials"] >= thresholds["minimum_trials"]
    out["qc_accuracy_pass"] = (
        out["accuracy_100"].notna()
        & (out["accuracy_100"] >= thresholds["minimum_accuracy_100"])
    )
    out["qc_biased_blocks_pass"] = (
        out["n_biased_blocks"] >= thresholds["minimum_biased_blocks"]
    )
    out["qc_pass"] = (
        out["qc_trials_pass"]
        & out["qc_accuracy_pass"]
        & out["qc_biased_blocks_pass"]
    )
    reasons = []
    for row in out.itertuples():
        failed = []
        if not row.qc_trials_pass:
            failed.append("minimum_trials")
        if not row.qc_accuracy_pass:
            failed.append("minimum_accuracy_100")
        if not row.qc_biased_blocks_pass:
            failed.append("biased_blocks_absent")
        reasons.append(";".join(failed))
    out["qc_fail_reasons"] = reasons
    return out


def make_report(merged: pd.DataFrame, thresholds: dict) -> dict:
    report = {"thresholds": thresholds, "by_split": {}}
    for split_name, group in merged.groupby("split"):
        per_mouse = group.groupby("subject")["qc_pass"].any()
        split_result = {
            "sessions_total": int(len(group)),
            "mice_total": int(group["subject"].nunique()),
            "sessions_pass": int(group["qc_pass"].sum()),
            "mice_with_at_least_one_passing_session": int(per_mouse.sum()),
            "sessions_removed_any_rule": int((~group["qc_pass"]).sum()),
            "mice_fully_removed_all_sessions": int((~per_mouse).sum()),
            "removed_by_rule": {},
        }
        for col, label in [
            ("qc_trials_pass", "minimum_trials"),
            ("qc_accuracy_pass", "minimum_accuracy_100"),
            ("qc_biased_blocks_pass", "biased_blocks_absent"),
        ]:
            failed = group.loc[~group[col]]
            per_mouse_rule = group.groupby("subject")[col].any()
            split_result["removed_by_rule"][label] = {
                "sessions": int(len(failed)),
                "mice_with_any_failed_session": int(failed["subject"].nunique()),
                "mice_fully_removed_all_sessions": int((~per_mouse_rule).sum()),
            }
        report["by_split"][str(split_name)] = split_result
    return report

def run(raw_path: Path = RAW, split_path: Path = SPLIT) -> pd.DataFrame:
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw trial table not found: {raw_path}. "
            "Run `python fetch_trials.py` from phase2/code first."
        )
    if not split_path.exists():
        raise FileNotFoundError(
            f"Frozen split not found: {split_path}. "
            "Restore the project's existing results/split.csv before QC."
        )

    split = pd.read_csv(split_path, dtype={"eid": str, "subject": str, "lab": str})
    needed_split = {"eid", "subject", "lab", "split"}
    if not needed_split.issubset(split.columns):
        raise ValueError(f"split.csv must contain {sorted(needed_split)}")
    if split["eid"].duplicated().any():
        raise ValueError("split.csv contains duplicate eids.")
    if not set(split["split"]).issubset({"dev", "test"}):
        raise ValueError("split column must contain only 'dev' and 'test'.")
    if not {"dev", "test"}.issubset(set(split["split"])):
        raise ValueError("Both Dev and Test rows must be present in split.csv.")

    trials = pd.read_parquet(raw_path)
    wanted = set(split["eid"].astype(str))
    trials = trials[trials["eid"].astype(str).isin(wanted)].copy()
    present = set(trials["eid"].astype(str))
    missing_eids = sorted(wanted - present)
    if missing_eids:
        preview = ", ".join(missing_eids[:10])
        raise RuntimeError(
            f"{len(missing_eids)} split sessions are absent from the raw trial "
            f"table (first: {preview}). Re-run fetch_trials.py and check download failures; "
            "QC will not silently treat missing sessions as failures."
        )

    metrics = session_metrics(trials)
    metrics = split[["eid", "split"]].merge(metrics, on="eid", how="left", validate="one_to_one")
    dev_metrics = metrics.loc[metrics["split"] == "dev"].copy()
    thresholds = calibrate_thresholds(dev_metrics)
    scored = apply_thresholds(metrics, thresholds)
    merged = split[["eid", "subject", "lab", "split"]].merge(
        scored[["eid", "n_trials", "n_full_contrast_trials",
                "n_full_contrast_choices", "accuracy_100", "n_biased_blocks",
                "qc_trials_pass", "qc_accuracy_pass", "qc_biased_blocks_pass",
                "qc_pass", "qc_fail_reasons"]],
        on="eid", how="left", validate="one_to_one"
    )

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "qc_thresholds.json").write_text(
        json.dumps(thresholds, indent=2) + "\n"
    )
    scored.to_csv(RESULTS / "session_qc.csv", index=False)
    merged.to_csv(split_path, index=False)
    report = make_report(merged, thresholds)
    (RESULTS / "qc_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW, help="Raw all-session trials parquet")
    parser.add_argument("--split", type=Path, default=SPLIT, help="Frozen metadata split CSV")
    args = parser.parse_args()
    run(args.raw, args.split)


if __name__ == "__main__":
    main()
