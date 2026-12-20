"""
Reading and cleaning the four UCI heart disease files.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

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
