"""
Data preprocessing utilities for machine learning models.
Provides functions for scaling, encoding, and feature engineering.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_regression, f_classif
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Comprehensive data preprocessing class."""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_selectors = {}
        self.is_fitted = False
    
    def fit_transform(self, X, y=None, categorical_columns=None, 
                     scaling_method='standard', imputation_method='mean',
                     feature_selection_k=None, feature_selection_method='f_regression'):
        """Fit and transform the data in one step."""
        return self.fit(X, y, categorical_columns, scaling_method, 
                       imputation_method, feature_selection_k, 
                       feature_selection_method).transform(X)
    
    def fit(self, X, y=None, categorical_columns=None, 
            scaling_method='standard', imputation_method='mean',
            feature_selection_k=None, feature_selection_method='f_regression'):
        """Fit the preprocessor to the data."""
        X = np.array(X)
        if y is not None:
            y = np.array(y)
        
        # Handle missing values
        if imputation_method:
            self.imputers['numerical'] = SimpleImputer(strategy=imputation_method)
            X_imputed = self.imputers['numerical'].fit_transform(X)
        else:
            X_imputed = X
        
        # Handle categorical variables
        if categorical_columns:
            X_imputed = self._handle_categorical(X_imputed, categorical_columns)
        
        # Feature selection
        if feature_selection_k and y is not None:
            if feature_selection_method == 'f_regression':
                selector = SelectKBest(score_func=f_regression, k=feature_selection_k)
            elif feature_selection_method == 'f_classif':
                selector = SelectKBest(score_func=f_classif, k=feature_selection_k)
            else:
                raise ValueError(f"Unknown feature selection method: {feature_selection_method}")
            
            self.feature_selectors['main'] = selector.fit(X_imputed, y)
            X_selected = self.feature_selectors['main'].transform(X_imputed)
        else:
            X_selected = X_imputed
        
        # Scaling
        if scaling_method:
            if scaling_method == 'standard':
                scaler = StandardScaler()
            elif scaling_method == 'minmax':
                scaler = MinMaxScaler()
            elif scaling_method == 'robust':
                scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown scaling method: {scaling_method}")
            
            self.scalers['main'] = scaler.fit(X_selected)
        
        self.is_fitted = True
        return self
    
    def transform(self, X):
        """Transform the data using fitted preprocessors."""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transforming data.")
        
        X = np.array(X)
        
        # Apply imputation
        if 'numerical' in self.imputers:
            X = self.imputers['numerical'].transform(X)
        
        # Apply feature selection
        if 'main' in self.feature_selectors:
            X = self.feature_selectors['main'].transform(X)
        
        # Apply scaling
        if 'main' in self.scalers:
            X = self.scalers['main'].transform(X)
        
        return X
    
    def _handle_categorical(self, X, categorical_columns):
        """Handle categorical variables with one-hot encoding."""
        # This is a simplified version - in practice, you'd want more sophisticated handling
        return X  # Placeholder
    
    def inverse_transform(self, X):
        """Inverse transform the data."""
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before inverse transforming data.")
        
        X = np.array(X)
        
        # Inverse scaling
        if 'main' in self.scalers:
            X = self.scalers['main'].inverse_transform(X)
        
        return X


class FeatureEngineer:
    """Feature engineering utilities."""
    
    @staticmethod
    def create_interaction_features(X, feature_pairs=None):
        """Create interaction features between pairs of features."""
        X = np.array(X)
        n_features = X.shape[1]
        
        if feature_pairs is None:
            # Create all pairwise interactions
            feature_pairs = [(i, j) for i in range(n_features) for j in range(i+1, n_features)]
        
        interaction_features = []
        for i, j in feature_pairs:
            interaction = X[:, i] * X[:, j]
            interaction_features.append(interaction)
        
        if interaction_features:
            return np.column_stack([X] + interaction_features)
        return X
    
    @staticmethod
    def create_polynomial_features(X, degree=2, interaction_only=False):
        """Create polynomial features."""
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
        return poly.fit_transform(X)
    
    @staticmethod
    def create_statistical_features(X, window_size=3):
        """Create statistical features using rolling windows."""
        X = np.array(X)
        n_samples, n_features = X.shape
        
        # Rolling mean
        rolling_mean = np.zeros_like(X)
        for i in range(window_size, n_samples):
            rolling_mean[i] = np.mean(X[i-window_size:i], axis=0)
        
        # Rolling std
        rolling_std = np.zeros_like(X)
        for i in range(window_size, n_samples):
            rolling_std[i] = np.std(X[i-window_size:i], axis=0)
        
        return np.column_stack([X, rolling_mean, rolling_std])
    
    @staticmethod
    def extract_time_features(datetime_series):
        """Extract time-based features from datetime series."""
        if not isinstance(datetime_series, pd.Series):
            datetime_series = pd.Series(datetime_series)
        
        features = pd.DataFrame()
        features['hour'] = datetime_series.dt.hour
        features['day'] = datetime_series.dt.day
        features['month'] = datetime_series.dt.month
        features['year'] = datetime_series.dt.year
        features['dayofweek'] = datetime_series.dt.dayofweek
        features['quarter'] = datetime_series.dt.quarter
        
        return features.values


class DataValidator:
    """Data validation utilities."""
    
    @staticmethod
    def check_missing_values(X, threshold=0.5):
        """Check for missing values and return statistics."""
        X = np.array(X)
        missing_counts = np.isnan(X).sum(axis=0)
        missing_percentages = missing_counts / X.shape[0]
        
        problematic_features = np.where(missing_percentages > threshold)[0]
        
        return {
            'missing_counts': missing_counts,
            'missing_percentages': missing_percentages,
            'problematic_features': problematic_features,
            'total_missing': missing_counts.sum()
        }
    
    @staticmethod
    def check_outliers(X, method='iqr', threshold=1.5):
        """Detect outliers using various methods."""
        X = np.array(X)
        
        if method == 'iqr':
            Q1 = np.percentile(X, 25, axis=0)
            Q3 = np.percentile(X, 75, axis=0)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers = np.logical_or(X < lower_bound, X > upper_bound)
        
        elif method == 'zscore':
            z_scores = np.abs((X - np.mean(X, axis=0)) / np.std(X, axis=0))
            outliers = z_scores > threshold
        
        else:
            raise ValueError(f"Unknown outlier detection method: {method}")
        
        return {
            'outliers': outliers,
            'outlier_counts': outliers.sum(axis=0),
            'outlier_percentages': outliers.sum(axis=0) / X.shape[0]
        }
    
    @staticmethod
    def check_data_types(X):
        """Check data types and suggest conversions."""
        X = np.array(X)
        
        return {
            'dtype': X.dtype,
            'shape': X.shape,
            'memory_usage': X.nbytes,
            'unique_values_per_feature': [len(np.unique(X[:, i])) for i in range(X.shape[1])]
        }


def normalize_features(X, method='standard'):
    """Normalize features using specified method."""
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    elif method == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")
    
    return scaler.fit_transform(X)


def encode_categorical(X, method='label'):
    """Encode categorical variables."""
    if method == 'label':
        encoder = LabelEncoder()
        return encoder.fit_transform(X)
    elif method == 'onehot':
        encoder = OneHotEncoder(sparse=False)
        return encoder.fit_transform(X.reshape(-1, 1))
    else:
        raise ValueError(f"Unknown encoding method: {method}")


if __name__ == "__main__":
    # Example usage
    print("Testing preprocessing utilities...")
    
    # Generate sample data
    np.random.seed(42)
    X = np.random.randn(100, 5)
    y = np.random.randn(100)
    
    # Test preprocessor
    preprocessor = DataPreprocessor()
    X_processed = preprocessor.fit_transform(X, y, scaling_method='standard')
    
    print(f"Original shape: {X.shape}")
    print(f"Processed shape: {X_processed.shape}")
    print(f"Preprocessor fitted: {preprocessor.is_fitted}") 