"""
The six classifiers, the voting ensemble and risk scoring.
"""

import hashlib
import logging
import os
import pickle
import platform as python_platform
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import sklearn
# scikit-learn is required, not optional. The old version wrapped these in a
# try/except that printed a warning and carried on, so a missing sklearn turned
# into a NameError several hundred lines later instead of an ImportError here.
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
# precision_score, recall_score and f1_score are used in train_models and were
# missing from this list, so every model raised NameError inside a try/except
# that logged it and moved on. Nothing ever trained.
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.utils import Bunch
from joblib import cpu_count, parallel_backend

from . import explain

# Optional. xgboost is one of six models rather than a requirement.
# Not ImportError. On macOS without libomp, xgboost installs fine and then
# raises XGBoostError on import, which an ImportError-only guard lets through
# and takes the whole module down.
_XGB_IMPORT_ERROR = None
try:
    import xgboost as xgb
except Exception as exc:
    xgb = None
    _XGB_IMPORT_ERROR = exc

logger = logging.getLogger(__name__)

MAX_THREADS = cpu_count()


# libsvm draws its internal cross-validation folds from one random generator per
# process, so two SVC fits at the same time would disturb each other's folds.
_SVC_FIT_LOCK = threading.Lock()


class SerialFitSVC(SVC):
    """SVC whose fits take turns. Everything else can run alongside it."""

    def fit(self, X, y, sample_weight=None):
        with _SVC_FIT_LOCK:
            return super().fit(X, y, sample_weight)

    def __reduce__(self):
        # Saved as a plain SVC, so a saved model loads without this project.
        state = {**self.__getstate__(), '_sklearn_version': sklearn.__version__}
        return SVC, (), state


def voting_from_fitted(estimators, y) -> VotingClassifier:
    """
    A soft-voting ensemble around models already fitted on this training fold.

    VotingClassifier.fit clones and refits every model. Each one has a fixed
    random_state, so that refit reproduces the models we already have.
    """
    voting = VotingClassifier(estimators=estimators, voting='soft')
    voting.le_ = LabelEncoder().fit(y)
    voting.classes_ = voting.le_.classes_
    voting.estimators_ = [model for _, model in estimators]
    voting.named_estimators_ = Bunch(**dict(estimators))
    if hasattr(voting.estimators_[0], 'feature_names_in_'):
        voting.feature_names_in_ = voting.estimators_[0].feature_names_in_
    return voting


def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """
    Average gap between predicted risk and observed rate, over equal-width
    bins, weighted by how many patients land in each bin. 0 means every bin's
    mean prediction equals its share of positives.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.minimum((y_prob * n_bins).astype(int), n_bins - 1)

    error = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            error += in_bin.mean() * abs(y_true[in_bin].mean() - y_prob[in_bin].mean())
    return float(error)


def training_key(X: pd.DataFrame, y: pd.Series, calibrate: bool) -> str:
    """
    Changes whenever training again could give different models: other patients
    or features, other code in this file, or other library versions.
    """
    digest = hashlib.sha256()
    for part in (
        list(X.columns), X.shape, calibrate, python_platform.python_version(),
        sklearn.__version__, np.__version__, pd.__version__,
        getattr(xgb, '__version__', None),
    ):
        digest.update(repr(part).encode())
    digest.update(X.to_numpy(dtype=float).tobytes())
    digest.update(y.to_numpy(dtype=float).tobytes())
    digest.update(Path(__file__).read_bytes())
    return digest.hexdigest()


class HeartDiseasePredictor:
    """
    Advanced cardiac risk prediction system with ensemble methods and explainable AI
    """
    
    def __init__(self, model_dir: str = "models", calibrate: bool = True):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        # Initialize models
        self.models = {}
        self.ensemble_model = None
        self.feature_names = []
        self.shap_explainer = None
        self.lime_explainer = None

        # Fitted on the training fold in train_models and reused at predict
        # time. predict_risk used to feed raw patient values straight into a
        # model trained on standardized features, so an age of 65 arrived where
        # the model was trained on values around zero.
        self.scaler = None
        self.feature_medians = {}

        # Model performance tracking
        self.performance_metrics = {}
        self.ensemble_metrics = {}

        # Platt scaling on top of the ensemble, so a risk score of 0.7 means
        # roughly 70 of 100 such patients have heart disease. Fitted with
        # 5-fold cross-validation inside the training fold, so the calibrator
        # never sees the patients it is fitted to the ensemble on, and the
        # test fold stays untouched for the before and after comparison.
        self.calibrate = calibrate
        self.calibrated_model = None
        self.calibration_metrics = {}
        self.feature_importance = {}

        # The scaled training fold, which LIME samples around.
        self.training_fold = None
        
        # Risk thresholds
        self.risk_thresholds = {
            'low': 0.3,
            'medium': 0.6,
            'high': 0.8,
            'critical': 0.9
        }
    
    def create_models(self, feature_names: List[str]):
        """Create ensemble of advanced ML models for cardiac risk prediction"""
        logger.info("Creating ensemble of ML models...")
        
        self.feature_names = feature_names
        
        # 1. Random Forest - robust for medical data
        self.models['random_forest'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        # 2. XGBoost - high performance gradient boosting
        if xgb is not None:
            self.models['xgboost'] = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='logloss'
            )
        else:
            logger.warning(f"XGBoost unavailable, skipping that model: {_XGB_IMPORT_ERROR}")
        
        # 3. Gradient Boosting - another boosting approach
        self.models['gradient_boosting'] = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42
        )
        
        # 4. Neural Network - for complex patterns
        self.models['neural_network'] = MLPClassifier(
            hidden_layer_sizes=(100, 50, 25),
            activation='relu',
            solver='adam',
            alpha=0.001,
            max_iter=1000,
            random_state=42
        )
        
        # 5. Support Vector Machine - for non-linear patterns
        self.models['svm'] = SerialFitSVC(
            kernel='rbf',
            C=1.0,
            gamma='scale',
            probability=True,
            random_state=42
        )
        
        # 6. Logistic Regression - interpretable baseline
        self.models['logistic_regression'] = LogisticRegression(
            C=1.0,
            max_iter=1000,
            random_state=42,
            class_weight='balanced'
        )
        
        logger.info(f"Created {len(self.models)} ML models")
    
    @staticmethod
    def _score(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Score one fitted model on the held-out fold.

        precision, recall and f1 are weighted averages over both classes, so on
        a near-balanced set like this one they land close to accuracy.
        """
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        return {
            'accuracy': float((y_pred == y_test).mean()),
            'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            'auc': float(roc_auc_score(y_test, y_pred_proba)),
        }

    def train_models(self, X: pd.DataFrame, y: pd.Series):
        """Train all models and create ensemble"""
        logger.info("Training ML models...")

        if not self.models:
            raise RuntimeError("call create_models before train_models")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Fit the scaler on the training fold only, then apply it to the test
        # fold. Scaling before the split let the test fold's mean and variance
        # into the training features.
        self.scaler = StandardScaler()
        X_train = pd.DataFrame(
            self.scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
        )
        X_test = pd.DataFrame(
            self.scaler.transform(X_test), columns=X_test.columns, index=X_test.index
        )

        # Kept for the features a caller omits at predict time. The old code
        # substituted 0 while its comment said it used medians.
        self.feature_medians = X_train.median().to_dict()

        for name, model in self.models.items():
            try:
                logger.info(f"Training {name}...")
                model.fit(X_train, y_train)

                self.performance_metrics[name] = self._score(model, X_test, y_test)

                logger.info(f"{name} trained successfully - Accuracy: {self.performance_metrics[name]['accuracy']:.3f}")

            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                self.performance_metrics[name] = {'error': str(e)}

        # If nothing trained, say so here. The old code carried on and handed
        # _create_ensemble an unfitted model, so the failure only surfaced as a
        # NotFittedError from the first prediction.
        trained = [n for n, m in self.performance_metrics.items() if 'error' not in m]
        if not trained:
            errors = {n: m['error'] for n, m in self.performance_metrics.items()}
            raise RuntimeError(f"every model failed to train: {errors}")
        logger.info(f"{len(trained)} of {len(self.models)} models trained")

        self._create_ensemble(X_train, y_train)

        # Score the ensemble on the same held-out fold. predict_risk calls the
        # ensemble, so a summary that only reported the individual models never
        # measured the thing actually being used.
        self.ensemble_metrics = self._score(self.ensemble_model, X_test, y_test)
        logger.info(f"ensemble accuracy: {self.ensemble_metrics['accuracy']:.3f}")

        if self.calibrate:
            self._calibrate(X_train, y_train, X_test, y_test)

        self.training_fold = X_train
        self._create_explainers(X_train)

        logger.info("Model training completed!")
    
    def _create_ensemble(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Create voting ensemble from the models that beat 0.7 accuracy"""
        trained = {
            name: metrics
            for name, metrics in self.performance_metrics.items()
            if 'error' not in metrics
        }
        if not trained:
            raise RuntimeError("no trained model to build an ensemble from")

        best_name = max(trained, key=lambda name: trained[name]['accuracy'])

        try:
            best_models = [
                (name, self.models[name])
                for name, metrics in trained.items()
                if metrics['accuracy'] > 0.7
            ]

            if len(best_models) >= 2:
                self.ensemble_model = voting_from_fitted(best_models, y_train)
                logger.info(f"Created ensemble with {len(best_models)} models")
            else:
                self.ensemble_model = self.models[best_name]
                logger.info(f"Using best single model: {best_name}")

        except Exception as e:
            # Fall back to the best model that actually trained, not to
            # random_forest, which may be the one that failed.
            logger.error(f"Error creating ensemble, falling back to {best_name}: {e}")
            self.ensemble_model = self.models[best_name]
    

    def _create_explainers(self, X_train: pd.DataFrame):
        """Create SHAP and LIME explainers, where those libraries are installed"""
        self.shap_explainer = explain.build_shap_explainer(self.ensemble_model)
        self.lime_explainer = explain.build_lime_explainer(X_train, self.feature_names)

    def _calibrate(self, X_train: pd.DataFrame, y_train: pd.Series,
                   X_test: pd.DataFrame, y_test: pd.Series):
        """Fit the calibrated ensemble and score it against the raw one."""
        try:
            calibrated = CalibratedClassifierCV(
                clone(self.ensemble_model), method='sigmoid', cv=5, n_jobs=-1
            )
            # Threads, not processes: a new process has to import scikit-learn
            # and xgboost first, which takes longer than the fold it then fits.
            with parallel_backend('threading'):
                calibrated.fit(X_train, y_train)
        except Exception as e:
            logger.error(f"Calibration failed, using raw ensemble scores: {e}")
            return

        before = self.ensemble_model.predict_proba(X_test)[:, 1]
        after = calibrated.predict_proba(X_test)[:, 1]

        self.calibrated_model = calibrated
        self.calibration_metrics = {
            'brier_before': float(brier_score_loss(y_test, before)),
            'brier_after': float(brier_score_loss(y_test, after)),
            'ece_before': expected_calibration_error(y_test, before),
            'ece_after': expected_calibration_error(y_test, after),
            'auc_after': float(roc_auc_score(y_test, after)),
        }
        logger.info(
            f"calibration: Brier {self.calibration_metrics['brier_before']:.4f} "
            f"-> {self.calibration_metrics['brier_after']:.4f}"
        )

    def _predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        predict_proba on a bare array, with the training column names attached.

        The models were fitted on DataFrames, so sklearn warns on every call
        made with a plain array. SHAP and LIME both hand us arrays, so the
        names go back on here.
        """
        frame = pd.DataFrame(np.asarray(features), columns=self.feature_names)
        if self.calibrated_model is None:
            return self.ensemble_model.predict_proba(frame)
        if len(frame) < 1000:
            return self.calibrated_model.predict_proba(frame)

        # What CalibratedClassifierCV.predict_proba does, with the folds scored
        # at the same time. LIME asks for 5,000 rows per explanation. Summed in
        # fold order so the result is identical to the last bit.
        folds = self.calibrated_model.calibrated_classifiers_
        with ThreadPoolExecutor(min(len(folds), MAX_THREADS)) as pool:
            total = np.zeros((len(frame), len(self.calibrated_model.classes_)))
            for proba in pool.map(lambda fold: fold.predict_proba(frame), folds):
                total += proba
        return total / len(folds)

    def predict_risk(self, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Predict cardiac risk for a patient, in the raw clinical units"""
        if self.ensemble_model is None or self.scaler is None:
            raise RuntimeError(
                "the predictor is not trained; call create_models then train_models"
            )

        try:
            # Build the row in the order the model was trained on. Raw clinical
            # values are expected here: age in years, chol in mg/dl.
            raw = []
            for feature in self.feature_names:
                if feature in patient_data:
                    raw.append(float(patient_data[feature]))
                else:
                    # An absent feature gets the training-fold median, which is
                    # 0 in standardized space. The old code appended a raw 0,
                    # which for age or cholesterol is not a median, it is an
                    # impossible reading.
                    raw.append(np.nan)

            absent = [f for f in self.feature_names if f not in patient_data]

            # Any placeholder survives the transform, because the values for
            # absent features are overwritten immediately afterwards.
            features_frame = pd.DataFrame(
                [[0.0 if np.isnan(v) else v for v in raw]], columns=self.feature_names
            )

            # Standardize with the scaler fitted on the training fold. Without
            # this the model saw an age of 65 where it was trained on values
            # around zero, so every prediction was meaningless.
            scaled = pd.DataFrame(
                self.scaler.transform(features_frame), columns=self.feature_names
            )

            # The stored medians are already in standardized space.
            for feature in absent:
                scaled.loc[0, feature] = self.feature_medians.get(feature, 0.0)

            features_array = scaled.to_numpy()

            risk_prob = self._predict_proba(features_array)[0]
            risk_score = risk_prob[1]  # Probability of heart disease

            # Determine risk level
            risk_level = self._get_risk_level(risk_score)
            
            # Generate explanations
            explanations = self._generate_explanations(features_array, patient_data)
            
            return {
                "patient_id": patient_data.get("patient_id", "unknown"),
                "risk_score": float(risk_score),
                "risk_level": risk_level,
                "confidence": float(max(risk_prob)),
                "explanations": explanations,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error in risk prediction: {e}")
            raise
    
    def _get_risk_level(self, risk_score: float) -> str:
        """Determine risk level based on score"""
        if risk_score >= self.risk_thresholds['critical']:
            return "Critical"
        elif risk_score >= self.risk_thresholds['high']:
            return "High"
        elif risk_score >= self.risk_thresholds['medium']:
            return "Medium"
        elif risk_score >= self.risk_thresholds['low']:
            return "Low"
        else:
            return "Very Low"
    
    def _generate_explanations(self, features_array: np.ndarray, patient_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate SHAP and LIME explanations"""
        return explain.generate_explanations(
            self.shap_explainer,
            self.lime_explainer,
            features_array,
            self.feature_names,
            self._predict_proba,
        )

    def _shap_explanation(self, features_array: np.ndarray) -> Dict[str, Any]:
        """Per-feature SHAP magnitudes for one patient, largest first."""
        return explain.shap_explanation(
            self.shap_explainer, features_array, self.feature_names
        )

    def get_model_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive model performance summary"""
        trained = {
            name: metrics
            for name, metrics in self.performance_metrics.items()
            if 'error' not in metrics
        }

        # max() on an empty dict raises, so before training this used to be a
        # ValueError rather than a summary saying nothing is trained.
        best_model = max(trained, key=lambda name: trained[name]['accuracy']) if trained else None

        return {
            'models_trained': len(trained),
            'ensemble_created': self.ensemble_model is not None,
            'best_model': best_model,
            'performance_metrics': self.performance_metrics,
            'ensemble_metrics': self.ensemble_metrics,
            'calibration_metrics': self.calibration_metrics,
            'explainability_available': {
                'shap': self.shap_explainer is not None,
                'lime': self.lime_explainer is not None
            }
        }
    
    def save_models(self):
        """
        Save the fitted models and the scaler.

        One try per artifact. They used to share a block, and the last artifact
        was the LIME explainer, which cannot be pickled at all: it holds a
        lambda from BaseDiscretizer.__init__, so pickle raises "Can't get local
        object". The message was "Error saving models", which read as though
        nothing had been written when in fact everything before it had.
        """
        # The scaler is not optional. Without it a reloaded model has no way to
        # standardize a new patient, which is the bug predict_risk had.
        artifacts = {
            'scaler': self.scaler,
            'ensemble_model': self.ensemble_model,
            'calibrated_model': self.calibrated_model,
        }
        artifacts.update({f'{name}_model': model for name, model in self.models.items()})
        if self.shap_explainer is not None:
            artifacts['shap_explainer'] = self.shap_explainer

        saved = 0
        for name, artifact in artifacts.items():
            if artifact is None:
                continue
            try:
                with open(self.model_dir / f'{name}.pkl', 'wb') as f:
                    pickle.dump(artifact, f)
                saved += 1
            except Exception as e:
                logger.error(f"Could not save {name}: {e}")

        # The LIME explainer is deliberately not saved. It is rebuilt from the
        # training data in _create_explainers, which is cheap.
        logger.info(f"Saved {saved} of {len(artifacts)} artifacts to {self.model_dir}")

    # Everything predict_risk and the summary need. The explainers are rebuilt
    # from these on load, because LIME's cannot be pickled.
    _TRAINED_STATE = (
        'models', 'ensemble_model', 'calibrated_model', 'scaler',
        'feature_names', 'feature_medians', 'training_fold',
        'performance_metrics', 'ensemble_metrics', 'calibration_metrics',
    )

    def save_trained(self, key: str):
        """Save the whole trained predictor so a later run can skip training."""
        failed = any('error' in m for m in self.performance_metrics.values())
        if failed or (self.calibrate and self.calibrated_model is None):
            logger.info("Part of the training failed, so the next run trains again")
            return

        state = {name: getattr(self, name) for name in self._TRAINED_STATE}
        partial = None
        try:
            # Written under another name first, so an interrupted run never
            # leaves half a file where the next run looks.
            with tempfile.NamedTemporaryFile(
                dir=self.model_dir, suffix='.tmp', delete=False
            ) as f:
                partial = f.name
                pickle.dump({'key': key, 'state': state}, f)
            os.replace(partial, self.model_dir / 'trained.pkl')
        except Exception as e:
            logger.error(f"Could not save the trained predictor: {e}")
            if partial is not None:
                Path(partial).unlink(missing_ok=True)

    def load_trained(self, key: str) -> bool:
        """
        Load what save_trained wrote. False if there is nothing saved, it is
        damaged, or it was trained on other data, code or library versions.
        """
        path = self.model_dir / 'trained.pkl'
        if not path.exists():
            return False
        try:
            with open(path, 'rb') as f:
                saved = pickle.load(f)
            if saved['key'] != key:
                logger.info("The saved models are out of date")
                return False
            state = {name: saved['state'][name] for name in self._TRAINED_STATE}
        except Exception as e:
            logger.warning(f"Could not read the saved models: {e}")
            return False

        for name, value in state.items():
            setattr(self, name, value)
        self._create_explainers(self.training_fold)
        return True
