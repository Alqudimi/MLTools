"""Helper utilities for MLTools"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Any, List, Tuple, Dict
from pandas.api.types import is_numeric_dtype, is_datetime64_any_dtype
import warnings


def save_model(model: Any, filepath: str, compress: int = 3):
    """
    Save model to disk using joblib
    
    Parameters:
        model: Model object to save
        filepath: Path to save the model
        compress: Compression level (0-9)
    """
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, filepath, compress=compress)


def load_model(filepath: str) -> Any:
    """
    Load model from disk
    
    Parameters:
        filepath: Path to the saved model
    
    Returns:
        Loaded model object
    """
    return joblib.load(filepath)


def optimize_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage
    
    Parameters:
        df: Input DataFrame
    
    Returns:
        Memory-optimized DataFrame
    """
    start_memory = df.memory_usage(deep=True).sum() / 1024**2
    
    for col in df.columns:
        col_type = df[col].dtype
        
        if is_numeric_dtype(col_type):
            c_min = df[col].min()
            c_max = df[col].max()
            
            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
        
        elif df[col].dtype == 'object':
            if df[col].nunique() / len(df[col]) < 0.5:
                df[col] = df[col].astype('category')
    
    end_memory = df.memory_usage(deep=True).sum() / 1024**2
    reduction = (start_memory - end_memory) / start_memory * 100
    
    return df


def detect_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Detect and categorize feature types
    
    Parameters:
        df: Input DataFrame
    
    Returns:
        Dictionary with feature type categories
    """
    feature_types = {
        'numerical': [],
        'categorical': [],
        'datetime': [],
        'boolean': [],
        'text': []
    }
    
    feature_types['numerical'] = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_types['categorical'] = df.select_dtypes(include=['object', 'category']).columns.tolist()
    feature_types['datetime'] = df.select_dtypes(include=['datetime64']).columns.tolist()
    feature_types['boolean'] = df.select_dtypes(include=['bool']).columns.tolist()
    
    for col in feature_types['categorical']:
        if df[col].dtype == 'object':
            avg_length = df[col].astype(str).str.len().mean()
            unique_ratio = df[col].nunique() / len(df[col])
            
            if avg_length > 20 or unique_ratio > 0.8:
                feature_types['text'].append(col)
                feature_types['categorical'].remove(col)
    
    return feature_types


def split_features_target(
    df: pd.DataFrame,
    target_column: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split DataFrame into features and target
    
    Parameters:
        df: Input DataFrame
        target_column: Name of target column
    
    Returns:
        Tuple of (features, target)
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in DataFrame")
    
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    return X, y


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = 'smart',
    threshold: float = 0.8
) -> pd.DataFrame:
    """
    Handle missing values in DataFrame
    
    Parameters:
        df: Input DataFrame
        strategy: Strategy for handling missing values
        threshold: Threshold for dropping columns with too many missing values
    
    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()
    
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > threshold].index
    
    if len(cols_to_drop) > 0:
        df = df.drop(columns=cols_to_drop)
    
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                mode_values = df[col].mode()
                fill_value = mode_values.iloc[0] if len(mode_values) > 0 else 'missing'
                df[col] = df[col].fillna(fill_value)
    
    return df
