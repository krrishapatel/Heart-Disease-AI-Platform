# Heart Disease AI Platform

[![CI](https://github.com/krrishapatel/Heart-Disease-AI-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/krrishapatel/Heart-Disease-AI-Platform/actions/workflows/ci.yml)

Cardiac risk assessment on the UCI heart disease data, with SHAP and LIME
explanations for each prediction.

## Overview

Five scikit-learn models plus an optional XGBoost model are trained on the four
UCI heart disease files, combined into a soft-voting ensemble, and used to score
a patient's risk on a 0 to 1 scale with a per-feature explanation.

- Models: Random Forest, Gradient Boosting, Neural Network,
  SVM, Logistic Regression, and XGBoost when it is installed
- Explanations: SHAP magnitudes and LIME weights for every prediction
- Data: all four UCI cardiac centers, 899 patients
- Risk bands: five, from Very Low to Critical

## Performance

Measured on a single stratified 80/20 split of the 899 patients, seed 42. Run
`python heart_disease_ai_platform.py` to reproduce (measured with scikit-learn 1.7.2, which CI pins in `constraints-ci.txt`).

| Model | Accuracy | AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random Forest | 0.833 | 0.875 | 0.834 | 0.833 | 0.833 |
| SVM | 0.811 | 0.863 | 0.813 | 0.811 | 0.809 |
| Logistic Regression | 0.806 | 0.884 | 0.806 | 0.806 | 0.806 |
| Gradient Boosting | 0.789 | 0.852 | 0.789 | 0.789 | 0.788 |
| Neural Network | 0.761 | 0.828 | 0.762 | 0.761 | 0.761 |
| **Voting ensemble** | **0.817** | **0.872** | 0.817 | 0.817 | 0.816 |

![Accuracy and ROC AUC by model](docs/models.png)

Precision, recall and F1 are weighted averages over both classes, so on this
near-balanced cohort they land close to accuracy. XGBoost is not in the table
because these numbers were taken on a machine without it; it trains as a sixth
model when installed.

This is one split, not cross-validated, so treat the third decimal as noise.
The cohort is 55% positive, so 0.55 accuracy is the floor to beat.

### Calibration

Risk scores go through Platt scaling, fitted with 5-fold cross-validation inside
the training fold. On the 180-patient test split the Brier score goes from
0.1384 to 0.1364 and AUC stays at 0.873. Expected calibration error moves from
0.047 to 0.051, which is noise at this size: the soft-voting ensemble was
already close to calibrated, so the change is small.

## Data

Four raw UCI files, read directly rather than via the pre-processed 14-column
versions:

| Source | Patients | Notes |
|---|---|---|
| Hungarian Institute of Cardiology | 294 | |
| Cleveland Clinic Foundation | 282 | 11 records dropped, see below |
| V.A. Medical Center, Long Beach | 200 | |
| University Hospital, Zurich | 123 | no cholesterol recorded |

**899 patients total.**

Each patient is 76 whitespace-separated fields wrapped over about ten lines and
terminated by the literal token `name`, with line lengths varying between 5 and
8 fields. This is not row-per-patient CSV and `pandas.read_csv` cannot parse any
of the four files. `cleveland.data` also carries a stray `0x8e` byte and two
NULs, so it is decoded as latin-1; the 11 records around the corruption are
malformed and skipped.

14 of the 76 attributes are used: the 13 features plus the `num` diagnosis,
which is binarized to 0 (no disease) and 1 (any of grades 1 to 4). That gives
495 positive and 404 negative.

### Missing data

`-9` is the documented missing marker. Two more are not documented: a
`trestbps` or `chol` of 0 is not a reading, and `ca` is defined as 0 to 3 so the
9s are markers too. Counts over all 899 patients, before median imputation:

| Feature | Missing | Feature | Missing |
|---|---|---|---|
| ca | 609 | oldpeak | 62 |
| thal | 477 | trestbps | 60 |
| slope | 308 | thalach | 55 |
| chol | 202 | exang | 55 |
| fbs | 90 | restecg | 2 |

`ca`, `thal` and `slope` are missing for a third to two thirds of the cohort and
are median-imputed, so their contribution to any prediction should be read with
that in mind.

## Getting started

Python 3.10 or newer.

```bash
git clone https://github.com/krrishapatel/Heart-Disease-AI-Platform
cd Heart-Disease-AI-Platform

pip install -r requirements.txt

# Train and score three sample patients
python heart_disease_ai_platform.py
```

Training all five models takes about two seconds.

```python
from heart_disease_ai_platform import HeartDiseasePlatform

platform = HeartDiseasePlatform()
platform.initialize_system()

result = platform.risk_predictor.predict_risk({
    "age": 65, "sex": 1, "cp": 4, "trestbps": 160, "chol": 250,
    "fbs": 1, "restecg": 2, "thalach": 140, "exang": 1,
    "oldpeak": 2.5, "slope": 2, "ca": 2, "thal": 6,
})

print(result["risk_level"], round(result["risk_score"], 3))
print(result["explanations"]["shap"]["top_features"])
```

Values go in as raw clinical units. `predict_risk` standardizes them with the
scaler fitted on the training fold. Omit a feature and it gets that fold's
median.

## Layout

| Module | What it does |
|---|---|
| `heart_disease/data.py` | Reads the raw UCI files, cleans and imputes |
| `heart_disease/models.py` | Trains the models and the ensemble, scores risk |
| `heart_disease/explain.py` | SHAP and LIME explanations |
| `heart_disease/platform.py` | Runs the whole pipeline and the demo |

`heart_disease_ai_platform.py` is the entry point and re-exports the package.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

114 tests. They pin the data format, the per-file record counts, the missing
markers, the fact that the scaler is fitted after the train/test split rather
than before it, and that `predict_risk` scales its input. One of them rechecks
every number in the performance table above against a fresh training run, so
the table cannot drift away from the code.

## Features

| Feature | Meaning |
|---|---|
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type, 1 to 4 |
| `trestbps` | Resting blood pressure, mm Hg |
| `chol` | Serum cholesterol, mg/dl |
| `fbs` | Fasting blood sugar > 120 mg/dl |
| `restecg` | Resting ECG result, 0 to 2 |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise induced angina |
| `oldpeak` | ST depression from exercise |
| `slope` | Slope of peak exercise ST segment, 1 to 3 |
| `ca` | Major vessels colored by fluoroscopy, 0 to 3 |
| `thal` | Thalassemia: 3 normal, 6 fixed defect, 7 reversible defect |

`num` is the target, not a feature.

## Risk levels

| Band | Score |
|---|---|
| Very Low | 0.0 to 0.3 |
| Low | 0.3 to 0.6 |
| Medium | 0.6 to 0.8 |
| High | 0.8 to 0.9 |
| Critical | 0.9 to 1.0 |

## Limitations

- One 80/20 split, no cross-validation and no hyperparameter search. The
  hyperparameters are hand-picked.
- `ca`, `thal` and `slope` are median-imputed for a large share of the cohort.
- The four institutions differ in what they recorded. Zurich has no cholesterol
  at all, so those 123 patients get the cohort median.
- **Not for clinical use.** This is a demonstration on a public research
  dataset.

## Optional dependencies

`xgboost`, `shap` and `lime` are all optional. Each is checked for at import;
without `shap` and `lime` you still get risk scores, just no explanations.
On macOS `xgboost` also needs OpenMP (`brew install libomp`) or it raises on
import.

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgments

UCI Machine Learning Repository for the heart disease dataset, and the four
institutions that collected it.
