"""
Shared fixtures. Loading is instant and training all five models takes under
two seconds, so both are done once per session and shared.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from heart_disease_ai_platform import HeartDiseaseDataProcessor, HeartDiseasePredictor


@pytest.fixture(scope="session")
def processor():
    return HeartDiseaseDataProcessor(data_dir=str(REPO_ROOT))


@pytest.fixture(scope="session")
def raw_data(processor):
    return processor.load_multi_institutional_data()


@pytest.fixture(scope="session")
def xy(processor, raw_data):
    features = processor.extract_key_features(raw_data)
    return processor.preprocess_data(features)


@pytest.fixture(scope="session")
def trained_predictor(xy, tmp_path_factory):
    """A predictor trained on the real data. Writes its models under tmp."""
    X, y = xy
    predictor = HeartDiseasePredictor(
        model_dir=str(tmp_path_factory.mktemp("models"))
    )
    predictor.create_models(list(X.columns))
    predictor.train_models(X, y)
    return predictor


@pytest.fixture
def sample_patient():
    """The high-risk patient from the README's quick start."""
    return {
        "age": 65, "sex": 1, "cp": 4, "trestbps": 160, "chol": 250,
        "fbs": 1, "restecg": 2, "thalach": 140, "exang": 1,
        "oldpeak": 2.5, "slope": 2, "ca": 2, "thal": 6,
    }
