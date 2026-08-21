"""
Tests for the SHAP and LIME explanation paths.

Both are optional dependencies, so these skip when they are not installed. They
are installed in CI, because the SHAP path was silently broken and only running
it catches that.
"""

import warnings

import numpy as np
import pytest

from heart_disease_ai_platform import lime_tabular, shap

requires_shap = pytest.mark.skipif(shap is None, reason="shap not installed")
requires_lime = pytest.mark.skipif(lime_tabular is None, reason="lime not installed")


@requires_shap
def test_shap_explainer_is_built(trained_predictor):
    assert trained_predictor.shap_explainer is not None


@requires_lime
def test_lime_explainer_is_built(trained_predictor):
    assert trained_predictor.lime_explainer is not None


@requires_shap
def test_shap_explanation_is_produced(trained_predictor, sample_patient):
    """
    This is what shap_values actually returns now.

    For a binary classifier current shap returns one
    (samples, features, classes) array, where older versions returned a list of
    one array per class. The old code only unwrapped the list, so each feature
    ended up mapped to a 2-element array and sorting them raised "the truth
    value of an array with more than one element is ambiguous". The failure was
    swallowed into an 'error' key, so explanations just quietly stopped.
    """
    explanations = trained_predictor.predict_risk(sample_patient)["explanations"]

    assert "shap_error" not in explanations, explanations.get("shap_error")
    assert "shap" in explanations

    importance = explanations["shap"]["feature_importance"]
    assert set(importance) == set(trained_predictor.feature_names)
    assert all(isinstance(v, float) for v in importance.values())
    assert all(v >= 0 for v in importance.values()), "magnitudes, so non-negative"
    assert sum(importance.values()) > 0, "an all-zero explanation explains nothing"


@requires_shap
def test_shap_top_features_are_sorted(trained_predictor, sample_patient):
    top = trained_predictor.predict_risk(sample_patient)["explanations"]["shap"]["top_features"]

    assert len(top) == 5
    values = [value for _, value in top]
    assert values == sorted(values, reverse=True)


@requires_lime
def test_lime_explanation_is_produced(trained_predictor, sample_patient):
    explanations = trained_predictor.predict_risk(sample_patient)["explanations"]

    assert "lime_error" not in explanations, explanations.get("lime_error")
    assert len(explanations["lime"]["feature_weights"]) == 5


def test_a_broken_explainer_does_not_break_prediction(trained_predictor, sample_patient):
    """
    An explanation is a nice-to-have. A failure in one should not lose the risk
    score, and should not take the other explainer down with it, which is what
    the old shared try/except did.
    """
    class Exploding:
        def shap_values(self, features):
            raise RuntimeError("boom")

    original = trained_predictor.shap_explainer
    trained_predictor.shap_explainer = Exploding()
    try:
        result = trained_predictor.predict_risk(sample_patient)
    finally:
        trained_predictor.shap_explainer = original

    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["explanations"]["shap_error"] == "boom"
    if lime_tabular is not None:
        assert "lime" in result["explanations"]


def test_predict_proba_keeps_feature_names(trained_predictor):
    """
    The models were fitted on DataFrames, so calling them with the bare arrays
    that SHAP and LIME hand over warned "X does not have valid feature names"
    on every prediction. Promoting that warning to an error pins the fix.
    """
    row = np.zeros((1, len(trained_predictor.feature_names)))

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*valid feature names.*")
        probabilities = trained_predictor._predict_proba(row)

    assert probabilities.shape == (1, 2)
    assert probabilities[0].sum() == pytest.approx(1.0)
