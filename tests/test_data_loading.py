"""
Tests for reading the four UCI data files.

Every one of these pins a bug that shipped. Before this suite the loader used
pd.read_csv and could not parse a single one of the four files, so the platform
trained on nothing and exited 0 while printing a failure message.
"""

from pathlib import Path

import pandas as pd
import pytest

from heart_disease_ai_platform import (
    FIELDS_BEFORE_TERMINATOR,
    RECORD_TERMINATOR,
    HeartDiseaseDataProcessor,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

DATA_FILES = ["cleveland.data", "hungarian.data", "switzerland.data", "long-beach-va.data"]

# Measured, not assumed. cleveland.data has two corrupt bytes and loses the 11
# records around them.
EXPECTED_RECORDS = {
    "cleveland.data": (282, 11),
    "hungarian.data": (294, 0),
    "switzerland.data": (123, 0),
    "long-beach-va.data": (200, 0),
}

TOTAL_PATIENTS = 899


def test_data_files_present():
    for name in DATA_FILES:
        assert (REPO_ROOT / name).exists(), f"{name} is missing"


@pytest.mark.parametrize("name", DATA_FILES)
def test_read_csv_cannot_parse_these_files(name):
    """
    The reason the loader was rewritten.

    These files are not row-per-patient CSV. Each patient is 76 fields wrapped
    over about ten lines of 5, 7 or 8 fields. read_csv raises ParserError on
    three of them and UnicodeDecodeError on cleveland.data, which has a stray
    0x8e byte. If a future pandas ever parses these, this test fails and the
    hand-rolled reader can be revisited.
    """
    with pytest.raises((pd.errors.ParserError, UnicodeDecodeError)):
        pd.read_csv(REPO_ROOT / name, header=None, sep=r"\s+")


@pytest.mark.parametrize("name", DATA_FILES)
def test_record_counts(name):
    good, skipped = HeartDiseaseDataProcessor.read_records(REPO_ROOT / name)
    expected_good, expected_skipped = EXPECTED_RECORDS[name]
    assert (len(good), skipped) == (expected_good, expected_skipped)


@pytest.mark.parametrize("name", DATA_FILES)
def test_every_record_has_75_fields(name):
    good, _ = HeartDiseaseDataProcessor.read_records(REPO_ROOT / name)
    assert all(len(record) == FIELDS_BEFORE_TERMINATOR for record in good)
    assert all(RECORD_TERMINATOR not in record for record in good)


def test_combined_row_count(raw_data):
    """
    899, not the 920 the README used to claim.

    920 is 303 + 294 + 200 + 123, the counts from the separate processed files
    in the UCI distribution. The raw files here yield 282 usable Cleveland
    records, not 303.
    """
    assert len(raw_data) == TOTAL_PATIENTS
    assert sum(count for count, _ in EXPECTED_RECORDS.values()) == TOTAL_PATIENTS


def test_per_source_counts(raw_data):
    assert raw_data["source"].value_counts().to_dict() == {
        "hungarian": 294,
        "cleveland": 282,
        "long_beach_va": 200,
        "switzerland": 123,
    }


def test_feature_indices_match_documented_attribute_numbers():
    """
    heart-disease.names numbers its attributes from 1. The 14 used here are
    3, 4, 9, 10, 12, 16, 19, 32, 38, 40, 41, 44, 51, 58.
    """
    documented = [3, 4, 9, 10, 12, 16, 19, 32, 38, 40, 41, 44, 51, 58]
    processor = HeartDiseaseDataProcessor()

    assert processor.feature_indices == [n - 1 for n in documented]
    assert len(processor.feature_indices) == len(processor.key_features) == 14
    assert max(processor.feature_indices) < FIELDS_BEFORE_TERMINATOR


def test_columns_are_numeric(raw_data):
    processor = HeartDiseaseDataProcessor()
    for column in processor.key_features:
        assert pd.api.types.is_numeric_dtype(raw_data[column]), column


def test_values_fall_in_documented_ranges(raw_data):
    """
    Cheap check that the 14 columns landed on the right fields. Pull the wrong
    index and sex stops being 0/1 or cp stops being 1-4.
    """
    assert raw_data["age"].between(28, 77).all()
    assert set(raw_data["sex"].dropna().unique()) <= {0, 1}
    assert set(raw_data["cp"].dropna().unique()) <= {1, 2, 3, 4}
    assert set(raw_data["restecg"].dropna().unique()) <= {-9, 0, 1, 2}
    assert set(raw_data["num"].dropna().unique()) <= {0, 1, 2, 3, 4}


def test_switzerland_cholesterol_is_all_zero(raw_data):
    """
    Not a reading. Switzerland recorded no cholesterol at all, so a loader that
    treats 0 as a measurement drags the column toward zero for 123 patients.
    """
    switzerland = raw_data[raw_data["source"] == "switzerland"]
    assert (switzerland["chol"] == 0).all()


def test_missing_file_is_skipped_not_fatal(tmp_path):
    processor = HeartDiseaseDataProcessor(data_dir=str(tmp_path))
    assert processor.load_multi_institutional_data().empty


def test_extract_key_features_rejects_a_frame_without_them():
    processor = HeartDiseaseDataProcessor()
    with pytest.raises(ValueError, match="expected columns are absent"):
        processor.extract_key_features(pd.DataFrame({"age": [50]}))


def test_extract_key_features_drops_source(raw_data, processor):
    extracted = processor.extract_key_features(raw_data)
    assert list(extracted.columns) == processor.key_features
    assert "source" not in extracted.columns
