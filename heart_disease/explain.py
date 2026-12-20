"""
SHAP and LIME explanations for a single prediction.

Both libraries are optional. Without them the predictor still scores risk and
the explanations dict comes back empty.
"""

import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None

try:
    from lime import lime_tabular
except ImportError:
    lime_tabular = None

logger = logging.getLogger(__name__)


def build_shap_explainer(ensemble_model) -> Optional[Any]:
    """A TreeExplainer on the first tree model in the ensemble, or None."""
    if shap is None:
        logger.info("shap not installed, skipping SHAP explanations")
        return None

    try:
        # SHAP's TreeExplainer needs a tree model, so reach inside the
        # voting ensemble for one rather than handing it the ensemble.
        base_model = None
        if hasattr(ensemble_model, 'estimators_'):
            for fitted in ensemble_model.estimators_:
                if hasattr(fitted, 'feature_importances_'):
                    base_model = fitted
                    break
        elif hasattr(ensemble_model, 'feature_importances_'):
            base_model = ensemble_model

        if base_model is None:
            logger.info("No tree model available, skipping SHAP")
            return None

        explainer = shap.TreeExplainer(base_model)
        logger.info("SHAP explainer created")
        return explainer
    except Exception as e:
        logger.error(f"Error creating SHAP explainer: {e}")
        return None


def build_lime_explainer(X_train: pd.DataFrame, feature_names: List[str]) -> Optional[Any]:
    """A LIME tabular explainer over the scaled training fold, or None."""
    if lime_tabular is None:
        logger.info("lime not installed, skipping LIME explanations")
        return None

    try:
        explainer = lime_tabular.LimeTabularExplainer(
            X_train.values,
            feature_names=feature_names,
            class_names=['No Heart Disease', 'Heart Disease'],
            mode='classification'
        )
        logger.info("LIME explainer created")
        return explainer
    except Exception as e:
        logger.error(f"Error creating LIME explainer: {e}")
        return None


def shap_explanation(explainer, features_array: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
    """
    Per-feature SHAP magnitudes for one patient, largest first.

    shap returns a different shape per version for a binary classifier: a
    list of one array per class, or a single (samples, features, classes)
    array. The old code only unwrapped the list, so with a current shap it
    left a 2D array per feature and sorting them raised "the truth value of
    an array with more than one element is ambiguous".
    """
    shap_values = explainer.shap_values(features_array)

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[-1])
    else:
        values = np.asarray(shap_values)
        if values.ndim == 3:
            values = values[:, :, -1]

    magnitudes = np.abs(values[0])
    feature_importance = {
        name: float(value) for name, value in zip(feature_names, magnitudes)
    }
    top_features = sorted(
        feature_importance.items(), key=lambda item: item[1], reverse=True
    )[:5]

    return {'top_features': top_features, 'feature_importance': feature_importance}


def generate_explanations(
    shap_explainer,
    lime_explainer,
    features_array: np.ndarray,
    feature_names: List[str],
    predict_proba: Callable[[np.ndarray], np.ndarray],
) -> Dict[str, Any]:
    """SHAP and LIME explanations for one scaled patient row."""
    explanations = {}

    # One try per explainer. They used to share a block, so a SHAP failure
    # meant no LIME explanation either.
    if shap_explainer is not None:
        try:
            explanations['shap'] = shap_explanation(
                shap_explainer, features_array, feature_names
            )
        except Exception as e:
            logger.error(f"Error generating SHAP explanation: {e}")
            explanations['shap_error'] = str(e)

    if lime_explainer is not None:
        try:
            lime_exp = lime_explainer.explain_instance(
                features_array[0],
                predict_proba,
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
