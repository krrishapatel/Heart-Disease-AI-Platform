"""
A second run loads the trained models instead of training them again, and gives
exactly the same scores. It trains again whenever that could change the result.
"""

import pickle

import numpy as np
import pytest

from heart_disease import models
from heart_disease_ai_platform import HeartDiseasePredictor


@pytest.fixture
def saved(trained_predictor, tmp_path, monkeypatch):
    monkeypatch.setattr(trained_predictor, "model_dir", tmp_path)
    trained_predictor.save_trained("key")
    return tmp_path


def test_a_loaded_predictor_scores_identically(saved, trained_predictor, xy):
    loaded = HeartDiseasePredictor(model_dir=str(saved))
    assert loaded.load_trained("key") is True

    rows = trained_predictor.training_fold.to_numpy()
    assert np.array_equal(
        loaded._predict_proba(rows), trained_predictor._predict_proba(rows)
    )
    patient = xy[0].iloc[0].to_dict()
    del patient["chol"]  # filled in from the saved medians
    ours, theirs = (p.predict_risk(patient) for p in (loaded, trained_predictor))
    assert ours["risk_score"] == theirs["risk_score"]
    assert set(ours["explanations"]) == set(theirs["explanations"])
    assert (
        loaded.get_model_performance_summary()
        == trained_predictor.get_model_performance_summary()
    )


def test_another_key_is_not_loaded(saved):
    fresh = HeartDiseasePredictor(model_dir=str(saved))
    assert fresh.load_trained("other") is False
    assert fresh.ensemble_model is None


@pytest.mark.parametrize("damage", [lambda b: b[: len(b) // 2], lambda b: b""])
def test_a_damaged_file_is_not_loaded(saved, damage):
    path = saved / "trained.pkl"
    path.write_bytes(damage(path.read_bytes()))
    fresh = HeartDiseasePredictor(model_dir=str(saved))
    assert fresh.load_trained("key") is False
    assert fresh.ensemble_model is None


def test_nothing_is_saved_after_a_failed_model(
    trained_predictor, tmp_path, monkeypatch
):
    monkeypatch.setattr(trained_predictor, "model_dir", tmp_path)
    monkeypatch.setitem(
        trained_predictor.performance_metrics, "svm", {"error": "no memory"}
    )
    trained_predictor.save_trained("key")
    assert list(tmp_path.iterdir()) == []


def test_a_failed_save_leaves_the_old_file(saved, trained_predictor, monkeypatch):
    before = (saved / "trained.pkl").read_bytes()

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(pickle, "dump", fail)
    trained_predictor.save_trained("new")
    assert [p.name for p in saved.iterdir()] == ["trained.pkl"]
    assert (saved / "trained.pkl").read_bytes() == before


def test_the_key_follows_the_data_settings_and_versions(xy, monkeypatch):
    X, y = xy
    key = models.training_key(X, y, True)
    assert models.training_key(X.copy(), y.copy(), True) == key

    changed = X.copy()
    changed.iloc[0, 0] += 1
    flipped = y.copy()
    flipped.iloc[0] = 1 - flipped.iloc[0]
    assert models.training_key(changed, y, True) != key
    assert models.training_key(X, flipped, True) != key
    assert models.training_key(X, y, False) != key
    monkeypatch.setattr(models.sklearn, "__version__", "0")
    assert models.training_key(X, y, True) != key
