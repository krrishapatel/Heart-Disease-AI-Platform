"""
Heart disease risk scoring on the four UCI cardiac datasets.

data     reads and cleans the raw UCI files
models   trains the classifiers and the voting ensemble, scores risk
explain  SHAP and LIME explanations for one prediction
platform ties them together and runs the demo
"""

import logging

# Log to stderr only. An older configuration opened cardio_risk_platform.log in
# the working directory at import time, so importing the module wrote a file.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)

from .data import (  # noqa: E402
    FIELDS_BEFORE_TERMINATOR,
    IMPOSSIBLE_ZERO_COLUMNS,
    MISSING_MARKER,
    RECORD_TERMINATOR,
    HeartDiseaseDataProcessor,
)
from .explain import lime_tabular, shap  # noqa: E402
from .models import HeartDiseasePredictor, xgb  # noqa: E402
from .platform import HeartDiseasePlatform  # noqa: E402

__all__ = [
    "FIELDS_BEFORE_TERMINATOR",
    "IMPOSSIBLE_ZERO_COLUMNS",
    "MISSING_MARKER",
    "RECORD_TERMINATOR",
    "HeartDiseaseDataProcessor",
    "HeartDiseasePlatform",
    "HeartDiseasePredictor",
    "lime_tabular",
    "shap",
    "xgb",
]
