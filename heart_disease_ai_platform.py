#!/usr/bin/env python3
"""
Heart Disease AI Platform entry point.

The code lives in the heart_disease package. This module re-exports it so
`from heart_disease_ai_platform import ...` keeps working, and runs the
platform end to end when executed.
"""

import argparse
import sys

from heart_disease import (  # noqa: F401
    FIELDS_BEFORE_TERMINATOR,
    IMPOSSIBLE_ZERO_COLUMNS,
    MISSING_MARKER,
    RECORD_TERMINATOR,
    HeartDiseaseDataProcessor,
    HeartDiseasePlatform,
    HeartDiseasePredictor,
    lime_tabular,
    shap,
    xgb,
)


def main() -> bool:
    """Main entry point. Returns whether the run succeeded."""
    parser = argparse.ArgumentParser(description="Heart Disease AI Platform")
    parser.add_argument(
        "--retrain", action="store_true",
        help="train again even if trained models are saved",
    )
    args = parser.parse_args()

    print("Heart Disease AI Platform")
    print("="*50)

    platform = HeartDiseasePlatform()

    if not platform.initialize_system(retrain=args.retrain):
        print("Failed to initialize system. Please check logs for details.")
        return False

    platform.run_demo()
    return True


if __name__ == "__main__":
    # Exit non-zero on failure. This used to print the failure message and
    # still exit 0, so nothing calling it could tell it had not worked.
    sys.exit(0 if main() else 1)
