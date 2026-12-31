"""
End-to-end tests for the platform orchestrator.

This replaces the old top-level test_platform.py, which was a script of
functions that caught every exception and returned False. pytest collected
them, warned PytestReturnNotNoneWarning, and recorded 4 passed on a platform
that loaded zero rows and trained no models. A returned False is not a failure,
so the suite was green throughout.
"""

from pathlib import Path

import pytest

from heart_disease_ai_platform import HeartDiseasePlatform, HeartDiseasePredictor

REPO_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_FILES = [
    "cleveland.data",
    "hungarian.data",
    "switzerland.data",
    "long-beach-va.data",
    "heart-disease.names",
]


@pytest.fixture(scope="module")
def platform(tmp_path_factory):
    instance = HeartDiseasePlatform(
        data_dir=str(REPO_ROOT),
        model_dir=str(tmp_path_factory.mktemp("platform_models")),
    )
    assert instance.initialize_system() is True
    return instance


@pytest.mark.parametrize("name", REQUIRED_FILES)
def test_required_file_exists(name):
    assert (REPO_ROOT / name).exists()


def test_initialize_system_trains_models(platform):
    summary = platform.risk_predictor.get_model_performance_summary()

    assert summary["models_trained"] >= 5
    assert summary["ensemble_created"] is True
    assert summary["best_model"] is not None


def test_initialize_system_loaded_all_patients(platform):
    assert len(platform.data_processor.processed_data) == 899


def test_models_are_written_to_disk(platform):
    """
    save_models used to share one try/except across every artifact, and the
    last one was the LIME explainer, which pickle cannot handle. It logged
    "Error saving models" and never mentioned that the models themselves had
    been written, or that the scaler had not been.
    """
    names = {path.name for path in Path(platform.model_dir).glob("*.pkl")}

    assert "ensemble_model.pkl" in names
    assert "random_forest_model.pkl" in names
    assert "scaler.pkl" in names, "a reloaded model cannot standardize without it"
    assert "lime_explainer.pkl" not in names, "not picklable, deliberately skipped"


def test_initialize_system_reports_failure_on_missing_data(tmp_path):
    """
    The failure path. It returns False rather than raising, and main() now
    exits non-zero on it, which it did not before.
    """
    empty = HeartDiseasePlatform(
        data_dir=str(tmp_path), model_dir=str(tmp_path / "models")
    )
    assert empty.initialize_system() is False


def test_demo_runs(platform, capsys):
    platform.run_demo()
    output = capsys.readouterr().out

    assert "DEMO_001" in output
    assert "Risk Score" in output
    assert "Error assessing patient" not in output


def test_no_stray_log_file_is_written(tmp_path, monkeypatch):
    """
    Importing the module used to open cardio_risk_platform.log in the working
    directory, so merely importing it wrote a file. Logging now goes to stderr.
    """
    monkeypatch.chdir(tmp_path)

    import importlib

    import heart_disease_ai_platform

    importlib.reload(heart_disease_ai_platform)

    assert not (tmp_path / "cardio_risk_platform.log").exists()


def test_data_summary_shape(platform):
    summary = platform.data_processor.get_data_summary()

    assert summary["total_patients"] == 899
    assert summary["total_features"] == 13
    assert len(summary["feature_names"]) == 13
    assert set(summary["feature_names"]) <= set(summary["feature_descriptions"])


def test_a_second_run_does_not_train(platform, monkeypatch):
    def fail(*args):
        raise AssertionError("trained again")

    again = HeartDiseasePlatform(
        data_dir=str(REPO_ROOT), model_dir=platform.model_dir
    )
    monkeypatch.setattr(HeartDiseasePredictor, "train_models", fail)
    assert again.initialize_system() is True
    assert (
        again.risk_predictor.get_model_performance_summary()
        == platform.risk_predictor.get_model_performance_summary()
    )
    # initialize_system reports failure as False, so this shows it did train.
    assert again.initialize_system(retrain=True) is False
