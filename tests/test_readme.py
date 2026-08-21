"""
Checks that the README's claims still match the code.

The README used to quote an accuracy of 87.3%, an AUC of 0.92, and precision,
recall and F1 figures. None of them could have been measured: the loader could
not parse a single data file, and the three functions that compute precision,
recall and F1 were never imported. It also told you to
`pip install -r requirements_github.txt`, which is not a file in this repo, and
linked four docs/*.md pages that do not exist.
"""

import re
from pathlib import Path

from heart_disease_ai_platform import HeartDiseasePredictor

REPO_ROOT = Path(__file__).resolve().parent.parent
README = (REPO_ROOT / "README.md").read_text()


def test_no_references_to_files_that_do_not_exist():
    for name in ("requirements_github.txt", "README_github.md"):
        assert name not in README, name

    for link in re.findall(r"\]\((?!http)([^)#]+)\)", README):
        assert (REPO_ROOT / link).exists(), f"README links to missing {link}"


def test_install_command_names_a_real_file():
    for match in re.findall(r"pip install -r (\S+)", README):
        assert (REPO_ROOT / match).exists(), match


def test_patient_counts_match_the_data(raw_data):
    assert f"**{len(raw_data)} patients total.**" in README

    for source, count in raw_data["source"].value_counts().items():
        assert f"| {count} |" in README, f"{source} count {count} missing"


def test_target_split_matches(xy):
    _, y = xy
    counts = y.value_counts().to_dict()
    assert f"{counts[1]} positive and {counts[0]} negative" in README


def test_missing_counts_match(raw_data, processor):
    features = processor.extract_key_features(raw_data)
    processor.preprocess_data(features)

    for feature, count in processor.missing_before_imputation.items():
        if count == 0:
            continue
        assert re.search(rf"\| {feature} \| {count} \|", README), f"{feature} = {count}"


def test_risk_bands_match_the_thresholds(tmp_path):
    thresholds = HeartDiseasePredictor(model_dir=str(tmp_path)).risk_thresholds

    assert f"| Very Low | 0.0 to {thresholds['low']} |" in README
    assert f"| Low | {thresholds['low']} to {thresholds['medium']} |" in README
    assert f"| Medium | {thresholds['medium']} to {thresholds['high']} |" in README
    assert f"| High | {thresholds['high']} to {thresholds['critical']} |" in README
    assert f"| Critical | {thresholds['critical']} to 1.0 |" in README


def test_feature_table_lists_every_feature(xy):
    X, _ = xy
    for feature in X.columns:
        assert f"| `{feature}` |" in README, feature

    assert "`num` is the target, not a feature." in README


def test_reported_metrics_are_reproducible(trained_predictor):
    """
    Every number in the performance table, checked against a fresh training run
    at the same seed. This is what would have caught the invented figures.

    Compared to 0.02 rather than exactly, so a minor scikit-learn release that
    nudges the third decimal does not turn CI red. The old claims were off by
    0.04 to 0.06, so the tolerance is nowhere near wide enough to hide them.
    """
    tolerance = 0.02
    rows = re.findall(
        r"^\| \*{0,2}([A-Za-z ]+?)\*{0,2} \| \*{0,2}([\d.]+)\*{0,2} \| \*{0,2}([\d.]+)\*{0,2} \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|$",
        README,
        re.MULTILINE,
    )
    assert rows, "no performance table found"

    label_to_key = {
        "Random Forest": "random_forest",
        "Gradient Boosting": "gradient_boosting",
        "Neural Network": "neural_network",
        "SVM": "svm",
        "Logistic Regression": "logistic_regression",
    }

    checked = 0
    for label, accuracy, auc, precision, recall, f1 in rows:
        if label == "Voting ensemble":
            metrics = trained_predictor.ensemble_metrics
        elif label in label_to_key:
            metrics = trained_predictor.performance_metrics[label_to_key[label]]
        else:
            continue

        for claimed, key in zip(
            (accuracy, auc, precision, recall, f1),
            ("accuracy", "auc", "precision", "recall", "f1"),
        ):
            assert abs(metrics[key] - float(claimed)) <= tolerance, (
                f"{label} {key}: README says {claimed}, measured {metrics[key]:.3f}"
            )
        checked += 1

    assert checked == len(label_to_key) + 1, f"only checked {checked} rows"
