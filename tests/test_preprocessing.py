"""
Tests for cleaning, imputation and the target.

The leakage test is the important one here: the old preprocess_data scaled the
whole dataset before train_models split it.
"""

import pandas as pd
import pytest

from heart_disease_ai_platform import (
    IMPOSSIBLE_ZERO_COLUMNS,
    MISSING_MARKER,
    HeartDiseaseDataProcessor,
)


def make_frame(**overrides) -> pd.DataFrame:
    """One plausible patient row, with named fields overridden."""
    row = {
        "age": 55.0, "sex": 1.0, "cp": 4.0, "trestbps": 130.0, "chol": 240.0,
        "fbs": 0.0, "restecg": 1.0, "thalach": 150.0, "exang": 0.0,
        "oldpeak": 1.2, "slope": 2.0, "ca": 1.0, "thal": 3.0, "num": 0.0,
    }
    row.update(overrides)
    return pd.DataFrame([row])


def test_shape_is_preserved(xy, raw_data):
    X, y = xy
    assert len(X) == len(y) == len(raw_data)
    assert "num" not in X.columns
    assert X.shape[1] == 13


def test_target_is_binary(xy):
    """num is 0-4 in the source. Anything above 0 is disease."""
    _, y = xy
    assert set(y.unique()) == {0, 1}
    assert y.value_counts().to_dict() == {1: 495, 0: 404}


def test_no_nan_survives(xy):
    X, y = xy
    assert not X.isnull().any().any()
    assert not y.isnull().any()


def test_documented_missing_marker_is_removed():
    processor = HeartDiseaseDataProcessor()
    X, _ = processor.preprocess_data(make_frame(thalach=MISSING_MARKER))
    assert X.loc[0, "thalach"] != MISSING_MARKER
    assert processor.missing_before_imputation["thalach"] == 1


@pytest.mark.parametrize("column", IMPOSSIBLE_ZERO_COLUMNS)
def test_impossible_zeros_are_treated_as_missing(column):
    """
    A resting blood pressure or cholesterol of 0 is not a reading. -9 is the
    only marker the dataset documents, so these slipped through as real values.
    """
    processor = HeartDiseaseDataProcessor()
    processor.preprocess_data(make_frame(**{column: 0.0}))
    assert processor.missing_before_imputation[column] == 1


def test_ca_above_three_is_treated_as_missing():
    """ca is documented as 0-3, so the 9s in the files are markers."""
    processor = HeartDiseaseDataProcessor()
    processor.preprocess_data(make_frame(ca=9.0))
    assert processor.missing_before_imputation["ca"] == 1


def test_real_missingness_is_recorded(raw_data):
    """
    Measured counts over all 899 patients. ca and thal are missing for most of
    the cohort, which is worth knowing before trusting either feature.
    """
    processor = HeartDiseaseDataProcessor()
    features = processor.extract_key_features(raw_data)
    processor.preprocess_data(features)

    assert processor.missing_before_imputation == {
        "age": 0, "sex": 0, "cp": 0, "trestbps": 60, "chol": 202, "fbs": 90,
        "restecg": 2, "thalach": 55, "exang": 55, "oldpeak": 62, "slope": 308,
        "ca": 609, "thal": 477, "num": 0,
    }


def test_preprocess_does_not_scale(xy):
    """
    Scaling here was leakage. preprocess_data ran fit_transform on the whole
    dataset before train_models split it, so the test fold's mean and variance
    were baked into the training features. The scaler now lives in
    train_models, fitted on the training fold only, and this asserts the
    features leaving preprocessing are still in clinical units.
    """
    X, _ = xy
    assert X["age"].mean() > 40
    assert X["chol"].mean() > 100
    assert X["trestbps"].max() > 150
