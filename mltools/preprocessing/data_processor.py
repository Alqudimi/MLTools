"""Advanced data preprocessing and transformation"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, RFE
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple
from datetime import datetime
import warnings

from mltools.utils import Config, get_logger, optimize_memory, detect_feature_types
from mltools.utils.helpers import handle_missing_values

warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Advanced data preprocessing system
    
    Features:
        - Multi-format data loading (CSV, Excel, JSON, Parquet, etc.)
        - Automatic feature type detection
        - Smart missing value handling
        - Memory optimization
        - Train/test splitting with stratification
        - Feature scaling and encoding
        - Quality reporting
    """
    
    def __init__(
        self,
        data: Union[pd.DataFrame, str, None] = None,
        target_column: Optional[str] = None,
        config: Optional[Config] = None
    ):
        """
        Initialize DataProcessor
        
        Parameters:
            data: DataFrame or file path
            target_column: Name of target column
            config: Configuration object
        """
        self.config = config or Config()
        self.logger = get_logger('DataProcessor')
        self.target_column = target_column
        
        self.data = None
        self.original_data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
        self.feature_types = None
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        
        self.processing_history = []
        
        if data is not None:
            self.load_data(data)
    
    def load_data(
        self,
        data: Union[pd.DataFrame, str],
        encoding: str = 'utf-8',
        **kwargs
    ) -> 'DataProcessor':
        """
        Load data from various sources
        
        Parameters:
            data: DataFrame or file path
            encoding: File encoding
            **kwargs: Additional parameters for pd.read_* functions
        
        Returns:
            self for method chaining
        """
        try:
            start_time = datetime.now()
            
            if isinstance(data, pd.DataFrame):
                self.data = data.copy()
                self.logger.info(f"Loaded DataFrame with shape {self.data.shape}")
            
            elif isinstance(data, str):
                file_path = Path(data)
                if not file_path.exists():
                    raise FileNotFoundError(f"File not found: {data}")
                
                file_ext = file_path.suffix.lower()
                
                loaders = {
                    '.csv': lambda: pd.read_csv(data, encoding=encoding, **kwargs),
                    '.xlsx': lambda: pd.read_excel(data, **kwargs),
                    '.xls': lambda: pd.read_excel(data, **kwargs),
                    '.json': lambda: pd.read_json(data, **kwargs),
                    '.parquet': lambda: pd.read_parquet(data, **kwargs),
                    '.feather': lambda: pd.read_feather(data, **kwargs),
                    '.pkl': lambda: pd.read_pickle(data, **kwargs),
                }
                
                if file_ext in loaders:
                    self.data = loaders[file_ext]()
                else:
                    self.data = pd.read_csv(data, encoding=encoding, **kwargs)
                
                self.logger.info(f"Loaded file: {data} with shape {self.data.shape}")
            
            self.original_data = self.data.copy()
            
            if self.config.preprocessing.get('memory_optimization', True):
                self.data = optimize_memory(self.data)
            
            self._analyze_data()
            
            duration = (datetime.now() - start_time).total_seconds()
            self.processing_history.append({
                'step': 'load_data',
                'timestamp': datetime.now(),
                'duration': duration,
                'shape': self.data.shape
            })
            
            return self
            
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            raise
    
    def _analyze_data(self):
        """Analyze data and detect feature types"""
        self.feature_types = detect_feature_types(self.data)
        
        self.logger.info("Data Analysis:")
        self.logger.info(f"  Shape: {self.data.shape}")
        self.logger.info(f"  Numerical features: {len(self.feature_types['numerical'])}")
        self.logger.info(f"  Categorical features: {len(self.feature_types['categorical'])}")
        self.logger.info(f"  Datetime features: {len(self.feature_types['datetime'])}")
        self.logger.info(f"  Missing values: {self.data.isnull().sum().sum()}")
    
    def preprocess(self, fit: bool = True) -> 'DataProcessor':
        """
        Run complete preprocessing pipeline
        
        Parameters:
            fit: Whether to fit transformers (True for training, False for inference)
        
        Returns:
            self for method chaining
        """
        self.logger.info("Starting preprocessing pipeline...")
        
        self._handle_missing_values()
        self._encode_categorical()
        self._scale_numerical()
        self._handle_outliers()
        
        self.logger.info("Preprocessing complete")
        return self
    
    def _handle_missing_values(self):
        """Handle missing values based on configuration"""
        strategy = self.config.preprocessing.get('handle_missing', 'smart')
        threshold = self.config.preprocessing.get('missing_threshold', 0.8)
        
        self.data = handle_missing_values(
            self.data,
            strategy=strategy,
            threshold=threshold
        )
        
        self.logger.info(f"Missing values handled using strategy: {strategy}")
    
    def _encode_categorical(self):
        """Encode categorical features"""
        if not self.feature_types:
            self.feature_types = detect_feature_types(self.data)
        
        categorical_cols = self.feature_types['categorical']
        
        if not categorical_cols:
            return
        
        for col in categorical_cols:
            if col == self.target_column:
                continue
            
            unique_values = self.data[col].nunique()
            
            if unique_values <= 10:
                if col not in self.encoders:
                    self.encoders[col] = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                    encoded = self.encoders[col].fit_transform(self.data[[col]])
                else:
                    encoded = self.encoders[col].transform(self.data[[col]])
                
                encoded_df = pd.DataFrame(
                    encoded,
                    columns=[f"{col}_{i}" for i in range(encoded.shape[1])],
                    index=self.data.index
                )
                
                self.data = pd.concat([self.data.drop(columns=[col]), encoded_df], axis=1)
            else:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    self.data[col] = self.encoders[col].fit_transform(self.data[col].astype(str))
                else:
                    self.data[col] = self.encoders[col].transform(self.data[col].astype(str))
        
        self.logger.info(f"Encoded {len(categorical_cols)} categorical features")
    
    def _scale_numerical(self):
        """Scale numerical features"""
        if not self.feature_types:
            self.feature_types = detect_feature_types(self.data)
        
        numerical_cols = [col for col in self.feature_types['numerical'] 
                         if col != self.target_column and col in self.data.columns]
        
        if not numerical_cols:
            return
        
        scale_method = self.config.preprocessing.get('scale_numerical', 'robust')
        
        if scale_method == 'none':
            return
        
        if 'numerical' not in self.scalers:
            if scale_method == 'robust':
                self.scalers['numerical'] = RobustScaler()
            else:
                self.scalers['numerical'] = StandardScaler()
            
            self.data[numerical_cols] = self.scalers['numerical'].fit_transform(
                self.data[numerical_cols]
            )
        else:
            self.data[numerical_cols] = self.scalers['numerical'].transform(
                self.data[numerical_cols]
            )
        
        self.logger.info(f"Scaled {len(numerical_cols)} numerical features using {scale_method}")
    
    def _handle_outliers(self):
        """Handle outliers if configured"""
        outlier_method = self.config.preprocessing.get('remove_outliers', 'none')
        
        if outlier_method == 'none':
            return
        
        if not self.feature_types:
            self.feature_types = detect_feature_types(self.data)
        
        numerical_cols = [col for col in self.feature_types['numerical'] 
                         if col != self.target_column and col in self.data.columns]
        
        if not numerical_cols or outlier_method == 'none':
            return
        
        for col in numerical_cols:
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            self.data[col] = self.data[col].clip(lower_bound, upper_bound)
        
        self.logger.info("Outliers handled")
    
    def split_data(
        self,
        test_size: Optional[float] = None,
        stratify: Optional[bool] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets
        
        Parameters:
            test_size: Fraction of data for testing
            stratify: Whether to stratify split
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        if self.target_column is None:
            raise ValueError("target_column must be set before splitting")
        
        if self.target_column not in self.data.columns:
            raise ValueError(f"Target column '{self.target_column}' not in data")
        
        test_size = test_size or self.config.splitting.get('test_size', 0.2)
        stratify = stratify if stratify is not None else self.config.splitting.get('stratify', True)
        
        X = self.data.drop(columns=[self.target_column])
        y = self.data[self.target_column]
        
        stratify_arg = y if stratify and y.nunique() < len(y) * 0.5 else None
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.config.random_state,
            stratify=stratify_arg,
            shuffle=self.config.splitting.get('shuffle', True)
        )
        
        self.logger.info(f"Data split: train={len(self.X_train)}, test={len(self.X_test)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def get_data(self) -> pd.DataFrame:
        """Get processed data"""
        return self.data
    
    def get_split_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Get split data"""
        if self.X_train is None:
            raise ValueError("Data not split. Call split_data() first.")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def fit_transform(self, data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Fit and transform data"""
        if data is not None:
            self.data = data.copy()
        
        return self.preprocess(fit=True).get_data()
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted transformers"""
        self.data = data.copy()
        return self.preprocess(fit=False).get_data()
