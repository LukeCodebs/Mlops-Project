"""Focused tests for Stage 4 drift and promotion decisions."""

from pathlib import Path

import pandas as pd
import pytest

from src.mp181.config import load_params
from src.mp181.monitoring import (
    build_drift_report,
    categorical_total_variation,
    population_stability_index,
    promotion_allowed,
)
from src.mp181.preprocessing import clean_training_data


def test_psi_is_zero_for_an_identical_distribution():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert population_stability_index(values, values.copy(), bins=5) == pytest.approx(0.0)


def test_categorical_distance_detects_distribution_change():
    reference = pd.Series(["cotton", "cotton", "silk", "silk"])
    incoming = pd.Series(["cotton", "cotton", "cotton", "cotton"])
    assert categorical_total_variation(reference, incoming) == pytest.approx(0.5)


def test_drift_report_covers_numeric_and_categorical_features():
    params = load_params()
    reference = pd.DataFrame(
        {
            "loom_age_yr": [1, 2, 3, 4],
            "thread_count": [80, 90, 100, 110],
            "power_cuts_min": [10, 20, 30, 40],
            "weaver_exp_yr": [1, 3, 5, 7],
            "humidity_pct": [40, 45, 50, 55],
            "shift_hours": [7.0, 8.0, 9.0, 10.0],
            "fabric": ["cotton", "cotton", "silk", "silk"],
            "shed": ["Shed 1", "Shed 2", "Shed 1", "Shed 2"],
        }
    )
    incoming = reference.copy()
    incoming["power_cuts_min"] = [300, 310, 320, 330]
    incoming["fabric"] = "cotton"

    report = build_drift_report(reference, incoming, params)

    assert set(report["numeric_features"]) == set(params["features"]["numeric"])
    assert set(report["categorical_features"]) == set(params["features"]["categorical"])
    assert report["numeric_features"]["power_cuts_min"]["drifted"] is True
    assert report["categorical_features"]["fabric"]["drifted"] is True


def test_promotion_requires_the_full_configured_improvement():
    assert promotion_allowed(10.0, 9.5, 0.05) is True
    assert promotion_allowed(10.0, 9.51, 0.05) is False


RAW_TRAIN = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


@pytest.mark.skipif(not RAW_TRAIN.exists(), reason="train.csv is DVC-tracked, not in git")
def test_training_cleaning_removes_duplicates_and_corrects_known_issues():
    raw = pd.read_csv(RAW_TRAIN)
    cleaned = clean_training_data(raw)

    assert len(cleaned) == 1000
    assert set(cleaned["fabric"]) == {"cotton", "silk", "polyester"}
    assert cleaned.loc[cleaned["shed"] == "Shed 1", "loom_age_yr"].max() <= 30
