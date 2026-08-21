#!/usr/bin/env python3
"""
🏥 Heart Disease AI Platform - Clean GitHub Version
Advanced cardiac risk assessment system with explainable AI
Removed all Palantir-specific content for open source distribution
"""

import pandas as pd
import numpy as np
import pickle
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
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
from sklearn.preprocessing import StandardScaler

# These three are genuinely optional. Explanations are skipped without shap and
# lime, and xgboost is one of six models rather than a requirement.
# Not ImportError. On macOS without libomp, xgboost installs fine and then
# raises XGBoostError on import, which an ImportError-only guard lets through
# and takes the whole module down.
_XGB_IMPORT_ERROR = None
try:
    import xgboost as xgb
except Exception as exc:
    xgb = None
    _XGB_IMPORT_ERROR = exc

try:
    import shap
except ImportError:
    shap = None

try:
    from lime import lime_tabular
except ImportError:
    lime_tabular = None

# Log to stderr only. The old configuration opened cardio_risk_platform.log in
# the working directory at import time, so importing the module wrote a file.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)

# Every record in the UCI files is 76 whitespace-separated fields, the last of
# which is the literal token "name". The fields wrap across roughly ten lines,
# which is why read_csv cannot parse these files at all.
RECORD_TERMINATOR = "name"
FIELDS_BEFORE_TERMINATOR = 75

# Missing-value markers. -9 is documented. A resting blood pressure or a
# cholesterol of 0 is not a measurement either: Switzerland recorded chol as 0
# for every patient. ca is documented as 0-3, so 9 is a marker too.
MISSING_MARKER = -9
IMPOSSIBLE_ZERO_COLUMNS = ("trestbps", "chol")

class HeartDiseaseDataProcessor:
    """
    Advanced data processor for multi-institutional cardiac data
    Handles data fusion, preprocessing, and feature engineering
    """
    
    def __init__(self, data_dir: str = "."):
        self.data_dir = Path(data_dir)
        self.feature_names = []
        self.processed_data = None
        self.missing_before_imputation = {}
        
        # Define the 14 key features used in heart disease prediction
        self.key_features = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num'
        ]

        # Their positions in a 75-field record, which are the attribute numbers
        # in heart-disease.names minus one: 3, 4, 9, 10, 12, 16, 19, 32, 38, 40,
        # 41, 44, 51, 58.
        self.feature_indices = [2, 3, 8, 9, 11, 15, 18, 31, 37, 39, 40, 43, 50, 57]
        
        # Feature descriptions for explainability
        self.feature_descriptions = {
            'age': 'Patient age in years',
            'sex': 'Patient sex (1=male, 0=female)',
            'cp': 'Chest pain type (1-4)',
            'trestbps': 'Resting blood pressure (mm Hg)',
            'chol': 'Serum cholesterol (mg/dl)',
            'fbs': 'Fasting blood sugar > 120 mg/dl (1=true, 0=false)',
            'restecg': 'Resting ECG results (0-2)',
            'thalach': 'Maximum heart rate achieved',
            'exang': 'Exercise induced angina (1=yes, 0=no)',
            'oldpeak': 'ST depression induced by exercise relative to rest',
            'slope': 'Slope of peak exercise ST segment (1-3)',
            'ca': 'Number of major vessels colored by fluoroscopy (0-3)',
            'thal': 'Thalassemia type (3=normal, 6=fixed defect, 7=reversible defect)',
            'num': 'Diagnosis of heart disease (0=no, 1-4=yes)'
        }
    
    @staticmethod
    def read_records(file_path: Path) -> Tuple[List[List[str]], int]:
        """
        Split one UCI data file into per-patient records.

        These files are not row-per-patient CSV. Each patient is 76
        whitespace-separated fields wrapped over about ten lines and terminated
        by the token "name", and the line lengths vary between 5 and 8 fields.
        read_csv therefore fails on all four files: three raise ParserError
        ("Expected 7 fields in line 2, saw 8") and cleveland.data raises
        UnicodeDecodeError on two corrupt bytes before it gets that far.

        Returns the well-formed records and a count of the malformed ones.
        cleveland.data has 11 malformed records around its corruption, leaving
        282 of 293. The other three files are clean.
        """
        # latin-1 rather than utf-8: cleveland.data carries a stray 0x8e byte
        # and two NULs. Decoding strictly is what raised UnicodeDecodeError.
        text = file_path.read_bytes().decode("latin-1")

        records, current = [], []
        for token in text.split():
            if token == RECORD_TERMINATOR:
                records.append(current)
                current = []
            else:
                current.append(token)

        good = [r for r in records if len(r) == FIELDS_BEFORE_TERMINATOR]
        return good, len(records) - len(good)

    def load_multi_institutional_data(self) -> pd.DataFrame:
        """
        Load and combine data from all four international institutions
        """
        logger.info("Loading multi-institutional cardiac data...")

        data_files = {
            'cleveland': 'cleveland.data',
            'hungarian': 'hungarian.data',
            'switzerland': 'switzerland.data',
            'long_beach_va': 'long-beach-va.data'
        }

        frames = []
        for name, filename in data_files.items():
            file_path = self.data_dir / filename
            if not file_path.exists():
                logger.warning(f"{filename} not found, skipping {name}")
                continue

            records, skipped = self.read_records(file_path)
            if not records:
                logger.error(f"No well-formed records in {filename}")
                continue

            frame = self.records_to_frame(records)
            frame['source'] = name
            frames.append(frame)

            if skipped:
                logger.warning(
                    f"Loaded {name}: {len(records)} patients, "
                    f"skipped {skipped} malformed records"
                )
            else:
                logger.info(f"Loaded {name}: {len(records)} patients")

        if not frames:
            logger.error("No datasets found!")
            return pd.DataFrame()

        combined_data = pd.concat(frames, ignore_index=True)
        logger.info(f"Combined dataset: {len(combined_data)} total patients")
        return combined_data

    def records_to_frame(self, records: List[List[str]]) -> pd.DataFrame:
        """
        Pull the 14 key features out of each 75-field record.

        The indices are the documented attribute numbers from
        heart-disease.names minus one. They were already correct; what was
        missing was a frame with 75 columns to apply them to. read_csv produced
        8 columns, so indexing column 57 raised IndexError.
        """
        rows = [[record[i] for i in self.feature_indices] for record in records]
        frame = pd.DataFrame(rows, columns=self.key_features)
        return frame.apply(pd.to_numeric, errors='coerce')
    
    def extract_key_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Keep the 14 key features and drop the institution label.

        load_multi_institutional_data already selects the columns, because the
        selection has to happen per record while the fields are still a flat
        list. This is the seam where the old code did the positional indexing.
        """
        logger.info("Extracting key features...")

        missing = [c for c in self.key_features if c not in data.columns]
        if missing:
            raise ValueError(f"expected columns are absent: {missing}")

        extracted_data = data[self.key_features].copy()
        logger.info(
            f"Extracted {len(extracted_data.columns)} features "
            f"from {len(extracted_data)} patients"
        )
        return extracted_data
    
    def preprocess_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Clean, impute and binarize. Returns unscaled features.

        Scaling deliberately does not happen here. The old version called
        scaler.fit_transform on the whole dataset before train_models split it,
        so the test fold's mean and variance leaked into the training features.
        The scaler is now fitted inside train_models on the training fold only.
        """
        logger.info("Starting data preprocessing...")

        data_clean = data.copy()

        # -9 is the documented missing marker.
        data_clean = data_clean.replace(MISSING_MARKER, np.nan)

        # A resting blood pressure or cholesterol of 0 is a missing marker too,
        # not a reading. Switzerland recorded chol as 0 for all 123 patients, so
        # treating those as real would drag the column mean toward zero.
        for col in IMPOSSIBLE_ZERO_COLUMNS:
            data_clean.loc[data_clean[col] == 0, col] = np.nan

        # ca is documented as 0-3, so anything above that is not a vessel count.
        data_clean.loc[data_clean['ca'] > 3, 'ca'] = np.nan

        self.missing_before_imputation = {
            col: int(data_clean[col].isnull().sum()) for col in data_clean.columns
        }

        for col in data_clean.columns:
            if data_clean[col].isnull().sum() > 0:
                if col == 'num':
                    data_clean[col] = data_clean[col].fillna(0)
                else:
                    data_clean[col] = data_clean[col].fillna(data_clean[col].median())

        # Convert target to binary (0 = no heart disease, 1+ = heart disease)
        data_clean['num'] = (data_clean['num'] > 0).astype(int)

        X = data_clean.drop('num', axis=1)
        y = data_clean['num']

        logger.info(f"Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y
    
    def get_data_summary(self) -> Dict[str, Any]:
        """Get comprehensive data summary"""
        return {
            'total_patients': len(self.processed_data) if self.processed_data is not None else 0,
            'total_features': len(self.key_features) - 1,  # Exclude target
            'data_sources': ['Cleveland Clinic', 'Hungarian Institute', 'V.A. Medical Center', 'University Hospital Zurich'],
            'feature_names': self.key_features[:-1],  # Exclude target
            'feature_descriptions': self.feature_descriptions
        }
    
    def process_pipeline(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Complete data processing pipeline"""
        logger.info("Running complete data processing pipeline...")
        
        # Load data
        raw_data = self.load_multi_institutional_data()
        if raw_data.empty:
            raise ValueError("No data available for processing")
        
        # Extract features
        feature_data = self.extract_key_features(raw_data)
        
        # Preprocess
        X, y = self.preprocess_data(feature_data)
        
        # Store processed data
        self.processed_data = pd.concat([X, y], axis=1)
        
        logger.info("Data processing pipeline completed successfully!")
        return X, y

class HeartDiseasePredictor:
    """
    Advanced cardiac risk prediction system with ensemble methods and explainable AI
    """
    
    def __init__(self, model_dir: str = "models"):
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
        self.feature_importance = {}
        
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
        self.models['svm'] = SVC(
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
                self.ensemble_model = VotingClassifier(
                    estimators=best_models, voting='soft'
                )
                self.ensemble_model.fit(X_train, y_train)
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
        if shap is not None:
            try:
                # SHAP's TreeExplainer needs a tree model, so reach inside the
                # voting ensemble for one rather than handing it the ensemble.
                base_model = None
                if hasattr(self.ensemble_model, 'estimators_'):
                    for fitted in self.ensemble_model.estimators_:
                        if hasattr(fitted, 'feature_importances_'):
                            base_model = fitted
                            break
                elif hasattr(self.ensemble_model, 'feature_importances_'):
                    base_model = self.ensemble_model

                if base_model is not None:
                    self.shap_explainer = shap.TreeExplainer(base_model)
                    logger.info("SHAP explainer created")
                else:
                    logger.info("No tree model available, skipping SHAP")
            except Exception as e:
                logger.error(f"Error creating SHAP explainer: {e}")
        else:
            logger.info("shap not installed, skipping SHAP explanations")

        if lime_tabular is not None:
            try:
                self.lime_explainer = lime_tabular.LimeTabularExplainer(
                    X_train.values,
                    feature_names=self.feature_names,
                    class_names=['No Heart Disease', 'Heart Disease'],
                    mode='classification'
                )
                logger.info("LIME explainer created")
            except Exception as e:
                logger.error(f"Error creating LIME explainer: {e}")
        else:
            logger.info("lime not installed, skipping LIME explanations")
    
    def _predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        predict_proba on a bare array, with the training column names attached.

        The models were fitted on DataFrames, so sklearn warns on every call
        made with a plain array. SHAP and LIME both hand us arrays, so the
        names go back on here.
        """
        frame = pd.DataFrame(np.asarray(features), columns=self.feature_names)
        return self.ensemble_model.predict_proba(frame)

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
        explanations = {}

        # One try per explainer. They used to share a block, so a SHAP failure
        # meant no LIME explanation either.
        if self.shap_explainer is not None:
            try:
                explanations['shap'] = self._shap_explanation(features_array)
            except Exception as e:
                logger.error(f"Error generating SHAP explanation: {e}")
                explanations['shap_error'] = str(e)

        if self.lime_explainer is not None:
            try:
                lime_exp = self.lime_explainer.explain_instance(
                    features_array[0],
                    self._predict_proba,
                    num_features=5
                )
                explanations['lime'] = {
                    'explanation': str(lime_exp),
                    'feature_weights': lime_exp.as_list()
                }
            except Exception as e:
                logger.error(f"Error generating LIME explanation: {e}")
                explanations['lime_error'] = str(e)

        return explanations

    def _shap_explanation(self, features_array: np.ndarray) -> Dict[str, Any]:
        """
        Per-feature SHAP magnitudes for one patient, largest first.

        shap returns a different shape per version for a binary classifier: a
        list of one array per class, or a single (samples, features, classes)
        array. The old code only unwrapped the list, so with a current shap it
        left a 2D array per feature and sorting them raised "the truth value of
        an array with more than one element is ambiguous".
        """
        shap_values = self.shap_explainer.shap_values(features_array)

        if isinstance(shap_values, list):
            values = np.asarray(shap_values[-1])
        else:
            values = np.asarray(shap_values)
            if values.ndim == 3:
                values = values[:, :, -1]

        magnitudes = np.abs(values[0])
        feature_importance = {
            name: float(value) for name, value in zip(self.feature_names, magnitudes)
        }
        top_features = sorted(
            feature_importance.items(), key=lambda item: item[1], reverse=True
        )[:5]

        return {'top_features': top_features, 'feature_importance': feature_importance}
    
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
        artifacts = {'scaler': self.scaler, 'ensemble_model': self.ensemble_model}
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

class HeartDiseasePlatform:
    """
    Main platform orchestrator for the Heart Disease AI System
    """
    
    def __init__(self, data_dir: str = ".", model_dir: str = "models"):
        # Both were hardcoded, so the only way to point the platform at
        # anything other than the working directory was to chdir.
        self.data_dir = data_dir
        self.model_dir = model_dir
        self.data_processor = None
        self.risk_predictor = None
        self.is_running = False

    def initialize_system(self):
        """Initialize the complete system"""
        logger.info("🚀 Initializing Heart Disease AI Platform...")

        try:
            # Step 1: Initialize data processor
            logger.info("📊 Initializing data processor...")
            self.data_processor = HeartDiseaseDataProcessor(data_dir=self.data_dir)

            # Step 2: Process data pipeline
            logger.info("🔄 Processing multi-institutional data...")
            X, y = self.data_processor.process_pipeline()

            # Step 3: Initialize and train ML models
            logger.info("🤖 Initializing and training ML models...")
            self.risk_predictor = HeartDiseasePredictor(model_dir=self.model_dir)
            self.risk_predictor.create_models(X.columns.tolist())
            self.risk_predictor.train_models(X, y)
            
            # Step 4: Save models
            logger.info("💾 Saving trained models...")
            self.risk_predictor.save_models()
            
            # Step 5: Display system summary
            self.display_system_summary(X, y)
            
            logger.info("✅ System initialization completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Error during system initialization: {e}")
            return False
    
    def display_system_summary(self, X: pd.DataFrame, y: pd.Series):
        """Display comprehensive system summary"""
        print("\n" + "="*80)
        print("🏥 HEART DISEASE AI PLATFORM - SYSTEM SUMMARY")
        print("="*80)
        
        # Data summary
        data_summary = self.data_processor.get_data_summary()
        print(f"\n📊 DATA SUMMARY:")
        print(f"   • Total Patients: {data_summary['total_patients']}")
        print(f"   • Total Features: {data_summary['total_features']}")
        print(f"   • Data Sources: {', '.join(data_summary['data_sources'])}")
        print(f"   • Target Distribution: {y.value_counts().to_dict()}")
        
        # Model performance
        performance_summary = self.risk_predictor.get_model_performance_summary()
        print(f"\n🤖 MODEL PERFORMANCE:")
        print(f"   • Models Trained: {performance_summary['models_trained']}")
        print(f"   • Ensemble Created: {performance_summary['ensemble_created']}")
        print(f"   • Best Model: {performance_summary['best_model']}")
        print(f"   • Explainability: SHAP={performance_summary['explainability_available']['shap']}, LIME={performance_summary['explainability_available']['lime']}")
        
        # Feature information
        print(f"\n🔍 FEATURE INFORMATION:")
        for feature in data_summary['feature_names']:
            desc = data_summary['feature_descriptions'].get(feature, 'No description')
            print(f"   • {feature}: {desc}")
        
        print("\n" + "="*80)
    
    def run_demo(self):
        """Run demonstration with sample patients"""
        logger.info("🎯 Running Heart Disease AI Platform Demo...")
        
        # Sample patients for demonstration
        sample_patients = [
            {
                "patient_id": "DEMO_001",
                "age": 65,
                "sex": 1,
                "cp": 4,
                "trestbps": 160,
                "chol": 250,
                "fbs": 1,
                "restecg": 2,
                "thalach": 140,
                "exang": 1,
                "oldpeak": 2.5,
                "slope": 2,
                "ca": 2,
                "thal": 6
            },
            {
                "patient_id": "DEMO_002", 
                "age": 45,
                "sex": 0,
                "cp": 1,
                "trestbps": 120,
                "chol": 180,
                "fbs": 0,
                "restecg": 0,
                "thalach": 170,
                "exang": 0,
                "oldpeak": 0.0,
                "slope": 1,
                "ca": 0,
                "thal": 3
            },
            {
                "patient_id": "DEMO_003",
                "age": 55,
                "sex": 1,
                "cp": 3,
                "trestbps": 140,
                "chol": 220,
                "fbs": 1,
                "restecg": 1,
                "thalach": 150,
                "exang": 1,
                "oldpeak": 1.5,
                "slope": 2,
                "ca": 1,
                "thal": 6
            }
        ]
        
        print("\n🎯 DEMONSTRATING RISK ASSESSMENT FOR SAMPLE PATIENTS:")
        print("="*80)
        
        for patient in sample_patients:
            try:
                result = self.risk_predictor.predict_risk(patient)
                
                print(f"\n👤 Patient: {result['patient_id']}")
                print(f"   Risk Score: {result['risk_score']:.3f}")
                print(f"   Risk Level: {result['risk_level']}")
                print(f"   Confidence: {result['confidence']:.3f}")
                
                # Show top features from SHAP
                if 'shap' in result['explanations']:
                    print(f"   Top Risk Factors:")
                    for feature, importance in result['explanations']['shap']['top_features'][:3]:
                        print(f"     • {feature}: {importance:.3f}")
                
            except Exception as e:
                print(f"❌ Error assessing patient {patient['patient_id']}: {e}")
        
        print("\n" + "="*80)
        logger.info("Demo completed successfully!")

def main() -> bool:
    """Main entry point. Returns whether the run succeeded."""
    print("🏥 Heart Disease AI Platform")
    print("="*50)

    platform = HeartDiseasePlatform()

    if not platform.initialize_system():
        print("❌ Failed to initialize system. Please check logs for details.")
        return False

    platform.run_demo()
    return True

if __name__ == "__main__":
    # Exit non-zero on failure. This used to print the failure message and
    # still exit 0, so nothing calling it could tell it had not worked.
    sys.exit(0 if main() else 1)
