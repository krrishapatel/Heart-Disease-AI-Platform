"""
Tests for probability calibration of the ensemble's risk scores.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease.models import HeartDiseasePredictor, expected_calibration_error

REPO_ROOT = Path(__file__).resolve().parent.parent
README = (REPO_ROOT / "README.md").read_text()


def test_ece_is_zero_when_predictions_match_rates():
    y_true = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]
    y_prob = [0.3] * 10
    assert expected_calibration_error(y_true, y_prob) == pytest.approx(0.0)


def test_ece_measures_the_gap():
    # Every patient is told 0.9 and half have disease, so the gap is 0.4.
    assert expected_calibration_error([0, 1] * 5, [0.9] * 10) == pytest.approx(0.4)


def test_calibrated_model_is_built(trained_predictor):
    assert trained_predictor.calibrated_model is not None
    assert len(trained_predictor.calibrated_model.calibrated_classifiers_) == 5


def test_calibration_metrics_are_recorded(trained_predictor):
    metrics = trained_predictor.calibration_metrics

    assert set(metrics) == {"brier_before", "brier_after", "ece_before", "ece_after", "auc_after"}
    assert all(0.0 <= v <= 1.0 for v in metrics.values())


def test_calibration_does_not_make_brier_worse(trained_predictor):
    metrics = trained_predictor.calibration_metrics
    assert metrics["brier_after"] <= metrics["brier_before"] + 0.005


def test_calibration_keeps_ranking(trained_predictor):
    """Platt scaling is monotonic per fold, so AUC should barely move."""
    after = trained_predictor.calibration_metrics["auc_after"]
    before = trained_predictor.ensemble_metrics["auc"]
    assert abs(after - before) < 0.02


def test_predict_risk_uses_calibrated_scores(trained_predictor, sample_patient):
    result = trained_predictor.predict_risk(sample_patient)

    features = trained_predictor.feature_names
    raw = pd.DataFrame([[float(sample_patient[f]) for f in features]], columns=features)
    scaled = pd.DataFrame(trained_predictor.scaler.transform(raw), columns=features)

    calibrated = trained_predictor.calibrated_model.predict_proba(scaled)[0][1]
    assert result["risk_score"] == pytest.approx(calibrated)


def test_calibration_can_be_turned_off(xy, tmp_path, sample_patient):
    X, y = xy
    predictor = HeartDiseasePredictor(model_dir=str(tmp_path), calibrate=False)
    predictor.create_models(list(X.columns))
    predictor.train_models(X, y)

    assert predictor.calibrated_model is None
    assert predictor.calibration_metrics == {}

    features = predictor.feature_names
    raw = pd.DataFrame([[float(sample_patient[f]) for f in features]], columns=features)
    scaled = pd.DataFrame(predictor.scaler.transform(raw), columns=features)
    expected = predictor.ensemble_model.predict_proba(scaled)[0][1]

    assert predictor.predict_risk(sample_patient)["risk_score"] == pytest.approx(expected)


def test_calibration_error_is_in_a_sane_range(trained_predictor):
    """
    ECE bins 180 test patients into ten buckets, so its exact value swings with
    the library versions and with xgboost being installed or not (CI measured
    0.052 and 0.068 where the README run measured 0.047). Checked as a range.
    """
    metrics = trained_predictor.calibration_metrics
    assert metrics["ece_before"] < 0.15
    assert metrics["ece_after"] < 0.15


def test_readme_brier_numbers_are_reproducible(trained_predictor):
    """Brier averages over every patient, so it holds steady across versions."""
    metrics = trained_predictor.calibration_metrics
    match = re.search(
        r"Brier\s+score\s+goes\s+from\s+([\d.]+)\s+to\s+([\d.]+)", README
    )
    assert match, "no calibration numbers in README"

    for claimed, key in zip(match.groups(), ("brier_before", "brier_after")):
        assert abs(metrics[key] - float(claimed)) <= 0.005, (
            f"{key}: README says {claimed}, measured {metrics[key]:.4f}"
        )
