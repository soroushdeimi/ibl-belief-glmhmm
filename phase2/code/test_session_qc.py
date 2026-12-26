"""Unit tests for the behaviour-only session QC calculations."""
import numpy as np
import pandas as pd

from session_qc import (
    apply_thresholds,
    calibrate_thresholds,
    count_biased_blocks,
    session_metrics,
)


def test_biased_blocks_are_contiguous_runs():
    assert count_biased_blocks(pd.Series([0.5, 0.2, 0.2, 0.5, 0.8, 0.8, 0.5])) == 2
    assert count_biased_blocks(pd.Series([0.5, 0.5, 0.5])) == 0


def test_session_metrics_full_contrast_accuracy_and_nogo():
    df = pd.DataFrame({
        "eid": ["s1"] * 5,
        "subject": ["m1"] * 5,
        "lab": ["lab"] * 5,
        "trial": range(5),
        "contrastLeft": [np.nan, 1.0, np.nan, 1.0, np.nan],
        "contrastRight": [1.0, np.nan, 1.0, np.nan, 1.0],
        "choice": [-1, 1, 1, -1, 0],
        "probabilityLeft": [0.2, 0.2, 0.5, 0.8, 0.8],
    })
    result = session_metrics(df).iloc[0]
    assert result["n_trials"] == 5
    assert result["n_full_contrast_trials"] == 5
    assert result["n_full_contrast_choices"] == 4
    assert result["n_full_contrast_correct"] == 2
    assert result["accuracy_100"] == 0.5
    assert result["n_biased_blocks"] == 2


def test_thresholds_are_derived_and_combined():
    dev = pd.DataFrame({
        "n_trials": [100, 200, 300, 400],
        "accuracy_100": [0.6, 0.7, 0.8, 0.9],
    })
    thresholds = calibrate_thresholds(dev, quantile=0.25)
    assert thresholds["minimum_trials"] == 175
    assert np.isclose(thresholds["minimum_accuracy_100"], 0.675)

    metrics = pd.DataFrame({
        "n_trials": [200, 100],
        "accuracy_100": [0.8, 0.9],
        "n_biased_blocks": [1, 0],
    })
    result = apply_thresholds(metrics, {
        "minimum_trials": 150,
        "minimum_accuracy_100": 0.7,
        "minimum_biased_blocks": 1,
    })
    assert result["qc_pass"].tolist() == [True, False]
    assert result.loc[1, "qc_fail_reasons"] == "minimum_trials;biased_blocks_absent"
