"""
Tests for the hand-rolled UCI record parser in heart_disease/data.py.

read_records splits a file into 75-field records, records_to_frame picks the
14 used attributes out of each one, and preprocess_data turns the missing
markers into NaN and binarizes the label. These run each step on the real
files and on small synthetic ones built to hit the edge cases.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heart_disease.data import (
    FIELDS_BEFORE_TERMINATOR,
    MISSING_MARKER,
    RECORD_TERMINATOR,
    HeartDiseaseDataProcessor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Diagnosis grade counts (num 0 to 4) per file, measured from the raw files.
LABEL_COUNTS = {
    "cleveland.data": {0: 157, 1: 50, 2: 31, 3: 32, 4: 12},
    "hungarian.data": {0: 188, 1: 37, 2: 26, 3: 28, 4: 15},
    "switzerland.data": {0: 8, 1: 48, 2: 32, 3: 30, 4: 5},
    "long-beach-va.data": {0: 51, 1: 56, 2: 41, 3: 42, 4: 10},
}

# How many of the 14 parsed values in each file are the -9 marker.
MISSING_MARKERS = {
    "cleveland.data": 4,
    "hungarian.data": 781,
    "switzerland.data": 271,
    "long-beach-va.data": 690,
}


def write_records(path: Path, records, line_width: int = 7) -> Path:
    """Write records the way the UCI files do: wrapped, ending in "name"."""
    lines = []
    for record in records:
        tokens = [str(t) for t in record] + [RECORD_TERMINATOR]
        for start in range(0, len(tokens), line_width):
            lines.append(" ".join(tokens[start:start + line_width]))
    path.write_text("\n".join(lines) + "\n")
    return path


def indexed_record():
    """A 75-field record whose value at each position is the position."""
    return list(range(FIELDS_BEFORE_TERMINATOR))


@pytest.fixture
def parser():
    return HeartDiseaseDataProcessor()


@pytest.mark.parametrize("name", sorted(LABEL_COUNTS))
def test_real_file_parses_to_14_numeric_columns(name, parser):
    records, _ = HeartDiseaseDataProcessor.read_records(REPO_ROOT / name)
    frame = parser.records_to_frame(records)

    assert frame.shape == (sum(LABEL_COUNTS[name].values()), 14)
    assert list(frame.columns) == parser.key_features
    assert not frame.isna().any().any(), "every token in these files is numeric"


@pytest.mark.parametrize("name", sorted(LABEL_COUNTS))
def test_real_file_label_grades(name, parser):
    records, _ = HeartDiseaseDataProcessor.read_records(REPO_ROOT / name)
    frame = parser.records_to_frame(records)

    assert frame["num"].value_counts().sort_index().to_dict() == LABEL_COUNTS[name]


@pytest.mark.parametrize("name", sorted(MISSING_MARKERS))
def test_real_file_missing_marker_count(name, parser):
    records, _ = HeartDiseaseDataProcessor.read_records(REPO_ROOT / name)
    frame = parser.records_to_frame(records)

    assert int((frame == MISSING_MARKER).sum().sum()) == MISSING_MARKERS[name]


def test_binary_label_matches_per_file_grades(xy):
    """Grades 1 to 4 all map to 1, grade 0 to 0, across the combined data."""
    _, y = xy
    positives = sum(n for c in LABEL_COUNTS.values() for g, n in c.items() if g > 0)
    negatives = sum(c[0] for c in LABEL_COUNTS.values())

    assert set(y.unique()) == {0, 1}
    assert int(y.sum()) == positives == 495
    assert int((y == 0).sum()) == negatives == 404


def test_wrapped_lines_of_any_width_parse_the_same(tmp_path):
    record = indexed_record()
    for width in (5, 7, 8, 76):
        path = write_records(tmp_path / f"w{width}.data", [record, record], width)
        good, skipped = HeartDiseaseDataProcessor.read_records(path)

        assert skipped == 0
        assert good == [[str(v) for v in record]] * 2


def test_short_and_long_records_are_skipped(tmp_path):
    record = indexed_record()
    path = write_records(
        tmp_path / "mixed.data",
        [record, record[:-1], record + [99], record],
    )
    good, skipped = HeartDiseaseDataProcessor.read_records(path)

    assert len(good) == 2
    assert skipped == 2


def test_trailing_fields_without_terminator_are_dropped(tmp_path):
    path = write_records(tmp_path / "tail.data", [indexed_record()])
    path.write_text(path.read_text() + "1 2 3\n")

    good, skipped = HeartDiseaseDataProcessor.read_records(path)

    assert len(good) == 1
    assert skipped == 0


def test_non_utf8_bytes_do_not_break_parsing(tmp_path):
    """cleveland.data has a stray 0x8e and NULs. latin-1 decodes any byte."""
    path = write_records(tmp_path / "bytes.data", [indexed_record()])
    path.write_bytes(path.read_bytes() + b"\x8e\x00 name\n")

    good, skipped = HeartDiseaseDataProcessor.read_records(path)

    assert len(good) == 1
    assert skipped == 1


def test_records_to_frame_picks_the_documented_positions(parser):
    frame = parser.records_to_frame([[str(v) for v in indexed_record()]])

    assert frame.iloc[0].tolist() == parser.feature_indices


def test_non_numeric_token_becomes_nan(parser):
    record = [str(v) for v in indexed_record()]
    record[parser.feature_indices[0]] = "?"

    frame = parser.records_to_frame([record])

    assert np.isnan(frame.loc[0, "age"])
    assert frame.drop(columns="age").notna().all().all()


def make_frame(rows):
    base = {
        "age": 50.0, "sex": 1.0, "cp": 4.0, "trestbps": 130.0, "chol": 240.0,
        "fbs": 0.0, "restecg": 1.0, "thalach": 150.0, "exang": 0.0,
        "oldpeak": 1.0, "slope": 2.0, "ca": 1.0, "thal": 3.0, "num": 0.0,
    }
    return pd.DataFrame([{**base, **row} for row in rows])


def test_each_missing_marker_is_counted_then_imputed(parser):
    frame = make_frame([
        {"thalach": MISSING_MARKER, "trestbps": 0, "chol": 0, "ca": 9},
        {"thalach": 140.0, "trestbps": 120.0, "chol": 200.0, "ca": 0.0},
        {"thalach": 160.0, "trestbps": 140.0, "chol": 300.0, "ca": 2.0},
    ])

    X, _ = parser.preprocess_data(frame)

    assert parser.missing_before_imputation["thalach"] == 1
    assert parser.missing_before_imputation["trestbps"] == 1
    assert parser.missing_before_imputation["chol"] == 1
    assert parser.missing_before_imputation["ca"] == 1
    assert parser.missing_before_imputation["age"] == 0

    # Each marker is replaced by the median of the two real readings.
    assert X.loc[0, "thalach"] == 150.0
    assert X.loc[0, "trestbps"] == 130.0
    assert X.loc[0, "chol"] == 250.0
    assert X.loc[0, "ca"] == 1.0
    assert not X.isna().any().any()


def test_zero_is_kept_where_it_is_a_real_value(parser):
    """oldpeak, fbs and ca can all be 0. Only trestbps and chol treat it as missing."""
    frame = make_frame([{"oldpeak": 0.0, "fbs": 0.0, "ca": 0.0}, {}])

    X, _ = parser.preprocess_data(frame)

    assert X.loc[0, "oldpeak"] == 0.0
    assert X.loc[0, "fbs"] == 0.0
    assert X.loc[0, "ca"] == 0.0


def test_label_mapping(parser):
    frame = make_frame([{"num": g} for g in (0, 1, 2, 3, 4, MISSING_MARKER)])

    _, y = parser.preprocess_data(frame)

    # A missing diagnosis is filled as 0, so it counts as no disease.
    assert y.tolist() == [0, 1, 1, 1, 1, 0]
