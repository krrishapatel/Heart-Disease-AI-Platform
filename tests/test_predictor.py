"""
Tests for model training and risk prediction.

Two of these pin bugs that made every prediction meaningless: train_models
referenced three metrics that were never imported, and predict_risk fed raw
clinical values into models trained on standardized ones.
"""

import numpy as np
import pandas as pd
import pytest

from heart_disease_ai_platform import HeartDiseasePredictor

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


@pytest.fixture
def untrained(tmp_path):
    return HeartDiseasePredictor(model_dir=str(tmp_path / "models"))


def test_predict_before_training_raises(untrained, sample_patient):
    """
    It used to reach into a None model and surface as an AttributeError from
    inside a broad except, or worse, return a number from an unfitted model.
    """
    with pytest.raises(RuntimeError, match="not trained"):
        untrained.predict_risk(sample_patient)


def test_train_before_create_raises(untrained, xy):
    X, y = xy
    with pytest.raises(RuntimeError, match="call create_models"):
        untrained.train_models(X, y)


def test_summary_before_training_reports_nothing(untrained):
    """max() over an empty dict used to raise ValueError here."""
    summary = untrained.get_model_performance_summary()
    assert summary["models_trained"] == 0
    assert summary["best_model"] is None
    assert summary["ensemble_created"] is False


def test_every_metric_is_computed(trained_predictor):
    """
    precision_score, recall_score and f1_score were used but never imported, so
    every model raised NameError inside a try/except that logged and continued.
    Training reported success and no model was ever fitted.
    """
    for name, metrics in trained_predictor.performance_metrics.items():
        assert "error" not in metrics, f"{name} failed: {metrics.get('error')}"
        assert set(metrics) == {"accuracy", "precision", "recall", "f1", "auc"}
        for key, value in metrics.items():
            assert isinstance(value, float)
            assert 0.0 <= value <= 1.0, f"{name}.{key} = {value}"


def test_models_beat_chance(trained_predictor):
    """
    Not a benchmark, a floor. The cohort is 55 percent positive, so anything at
    or below that has learned nothing.
    """
    for name, metrics in trained_predictor.performance_metrics.items():
        assert metrics["accuracy"] > 0.60, name
        assert metrics["auc"] > 0.70, name


def test_ensemble_is_scored(trained_predictor):
    """
    predict_risk calls the ensemble, so it is the number that matters. The
    summary used to report only the individual models.
    """
    metrics = trained_predictor.ensemble_metrics
    assert metrics["accuracy"] > 0.60
    assert metrics["auc"] > 0.70


def test_scaler_is_fitted_on_the_training_fold_only(xy, trained_predictor):
    """
    The leakage test. preprocess_data used to scale the full dataset before
    train_models split it, so the scaler saw all 899 rows. It should now have
    seen only the 80 percent training fold.
    """
    X, _ = xy
    assert trained_predictor.scaler.n_samples_seen_ == len(X) - round(len(X) * 0.2)
    assert trained_predictor.scaler.n_samples_seen_ < len(X)


def test_scaler_was_not_fitted_on_the_full_data(xy, trained_predictor):
    """
    Stronger form of the above: a scaler fitted on everything would reproduce
    the full dataset's means exactly.
    """
    X, _ = xy
    assert not np.allclose(trained_predictor.scaler.mean_, X.mean().to_numpy())


def test_predict_risk_scales_its_input(trained_predictor, sample_patient):
    """
    The old predict_risk built a raw feature vector and called predict_proba on
    it, so an age of 65 and a cholesterol of 250 arrived at a model trained on
    values around zero. Feeding the raw row directly should now give a
    different answer from going through predict_risk.
    """
    result = trained_predictor.predict_risk(sample_patient)

    raw_row = pd.DataFrame([[float(sample_patient[f]) for f in FEATURES]], columns=FEATURES)
    unscaled_score = trained_predictor.ensemble_model.predict_proba(raw_row)[0][1]

    assert not np.isclose(result["risk_score"], unscaled_score)


def test_high_risk_patient_scores_higher_than_low_risk(trained_predictor, sample_patient):
    """
    Sanity check on direction. Without the scaling fix both patients came back
    at the same saturated score.
    """
    low_risk = {
        "age": 35, "sex": 0, "cp": 1, "trestbps": 110, "chol": 180,
        "fbs": 0, "restecg": 0, "thalach": 180, "exang": 0,
        "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3,
    }

    high = trained_predictor.predict_risk(sample_patient)["risk_score"]
    low = trained_predictor.predict_risk(low_risk)["risk_score"]

    assert high > low


def test_absent_feature_gets_the_training_median(trained_predictor, sample_patient):
    """
    The old code appended a raw 0 for a missing feature while its comment said
    it used medians. A cholesterol of 0 is not a median, it is an impossible
    reading, and it moved the prediction.
    """
    index = FEATURES.index("chol")
    scaler = trained_predictor.scaler

    # The stored median is in standardized space. Put it back into mg/dl.
    raw_median = (
        scaler.mean_[index]
        + trained_predictor.feature_medians["chol"] * scaler.scale_[index]
    )
    assert 150 < raw_median < 300, raw_median

    partial = {k: v for k, v in sample_patient.items() if k != "chol"}
    absent = trained_predictor.predict_risk(partial)["risk_score"]
    at_median = trained_predictor.predict_risk(
        {**sample_patient, "chol": raw_median}
    )["risk_score"]
    at_zero = trained_predictor.predict_risk({**sample_patient, "chol": 0})["risk_score"]

    assert absent == pytest.approx(at_median)
    assert absent != pytest.approx(at_zero)


def test_result_shape(trained_predictor, sample_patient):
    result = trained_predictor.predict_risk({**sample_patient, "patient_id": "T1"})

    assert result["patient_id"] == "T1"
    assert 0.0 <= result["risk_score"] <= 1.0
    assert 0.5 <= result["confidence"] <= 1.0
    assert result["risk_level"] in {"Very Low", "Low", "Medium", "High", "Critical"}
    assert isinstance(result["explanations"], dict)


@pytest.mark.parametrize(
    "score,level",
    [
        (0.00, "Very Low"), (0.29, "Very Low"),
        (0.30, "Low"), (0.59, "Low"),
        (0.60, "Medium"), (0.79, "Medium"),
        (0.80, "High"), (0.89, "High"),
        (0.90, "Critical"), (1.00, "Critical"),
    ],
)
def test_risk_level_boundaries(untrained, score, level):
    """The five bands the README documents, checked at every edge."""
    assert untrained._get_risk_level(score) == level


def test_xgboost_is_optional(xy, tmp_path):
    """
    xgboost is one of six models, not a requirement. On macOS without libomp it
    also raises XGBoostError rather than ImportError on import, which an
    ImportError-only guard would let take down the whole module.
    """
    X, _ = xy
    predictor = HeartDiseasePredictor(model_dir=str(tmp_path / "models"))
    predictor.create_models(list(X.columns))

    assert len(predictor.models) >= 5
    assert "random_forest" in predictor.models


def test_all_models_failing_raises(xy, tmp_path):
    """
    The old train_models logged each failure and carried on, handing
    _create_ensemble an unfitted model. The failure only appeared later as a
    NotFittedError from the first prediction.
    """
    X, y = xy
    predictor = HeartDiseasePredictor(model_dir=str(tmp_path / "models"))
    predictor.create_models(list(X.columns))

    class Broken:
        def fit(self, X, y):
            raise ValueError("no")

    predictor.models = {name: Broken() for name in predictor.models}

    with pytest.raises(RuntimeError, match="every model failed to train"):
        predictor.train_models(X, y)
