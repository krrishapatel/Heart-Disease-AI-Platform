"""
Ties the data processor and the predictor together, and runs the demo.
"""

import logging

import pandas as pd

from .data import HeartDiseaseDataProcessor
from .models import HeartDiseasePredictor, training_key

logger = logging.getLogger(__name__)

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

    def initialize_system(self, retrain: bool = False):
        """
        Load the data, then load the trained models, or train and save them if
        there are none for this data and code. `retrain` always trains.
        """
        logger.info("Initializing Heart Disease AI Platform...")

        try:
            # Step 1: Initialize data processor
            logger.info("Initializing data processor...")
            self.data_processor = HeartDiseaseDataProcessor(data_dir=self.data_dir)

            # Step 2: Process data pipeline
            logger.info("Processing multi-institutional data...")
            X, y = self.data_processor.process_pipeline()

            # Step 3: Load the trained models, or train and save them
            self.risk_predictor = HeartDiseasePredictor(model_dir=self.model_dir)
            key = training_key(X, y, self.risk_predictor.calibrate)
            if not retrain and self.risk_predictor.load_trained(key):
                logger.info(f"Loaded trained models from {self.model_dir}")
            else:
                logger.info("Initializing and training ML models...")
                self.risk_predictor.create_models(X.columns.tolist())
                self.risk_predictor.train_models(X, y)

                logger.info("Saving trained models...")
                self.risk_predictor.save_models()
                self.risk_predictor.save_trained(key)

            # Step 4: Display system summary
            self.display_system_summary(X, y)
            
            logger.info("System initialization completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Error during system initialization: {e}")
            return False
    
    def display_system_summary(self, X: pd.DataFrame, y: pd.Series):
        """Display comprehensive system summary"""
        print("\n" + "="*80)
        print("HEART DISEASE AI PLATFORM - SYSTEM SUMMARY")
        print("="*80)
        
        # Data summary
        data_summary = self.data_processor.get_data_summary()
        print(f"\nDATA SUMMARY:")
        print(f"   • Total Patients: {data_summary['total_patients']}")
        print(f"   • Total Features: {data_summary['total_features']}")
        print(f"   • Data Sources: {', '.join(data_summary['data_sources'])}")
        print(f"   • Target Distribution: {y.value_counts().to_dict()}")
        
        # Model performance
        performance_summary = self.risk_predictor.get_model_performance_summary()
        print(f"\nMODEL PERFORMANCE:")
        print(f"   • Models Trained: {performance_summary['models_trained']}")
        print(f"   • Ensemble Created: {performance_summary['ensemble_created']}")
        print(f"   • Best Model: {performance_summary['best_model']}")
        print(f"   • Explainability: SHAP={performance_summary['explainability_available']['shap']}, LIME={performance_summary['explainability_available']['lime']}")
        calibration = performance_summary['calibration_metrics']
        if calibration:
            print(f"   • Calibration (Brier, lower is better): "
                  f"{calibration['brier_before']:.4f} raw, {calibration['brier_after']:.4f} calibrated")
        
        # Feature information
        print(f"\nFEATURE INFORMATION:")
        for feature in data_summary['feature_names']:
            desc = data_summary['feature_descriptions'].get(feature, 'No description')
            print(f"   • {feature}: {desc}")
        
        print("\n" + "="*80)
    
    def run_demo(self):
        """Run demonstration with sample patients"""
        logger.info("Running Heart Disease AI Platform Demo...")
        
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
        
        print("\nDEMONSTRATING RISK ASSESSMENT FOR SAMPLE PATIENTS:")
        print("="*80)
        
        for patient in sample_patients:
            try:
                result = self.risk_predictor.predict_risk(patient)
                
                print(f"\nPatient: {result['patient_id']}")
                print(f"   Risk Score: {result['risk_score']:.3f}")
                print(f"   Risk Level: {result['risk_level']}")
                print(f"   Confidence: {result['confidence']:.3f}")
                
                # Show top features from SHAP
                if 'shap' in result['explanations']:
                    print(f"   Top Risk Factors:")
                    for feature, importance in result['explanations']['shap']['top_features'][:3]:
                        print(f"     • {feature}: {importance:.3f}")
                
            except Exception as e:
                print(f"Error assessing patient {patient['patient_id']}: {e}")
        
        print("\n" + "="*80)
        logger.info("Demo completed successfully!")
