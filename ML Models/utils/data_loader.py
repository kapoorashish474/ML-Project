"""
Data loader utilities for machine learning models.
Provides functions to load, generate, and preprocess datasets.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.model_selection import train_test_split
import os


class DataLoader:
    """Utility class for loading and generating datasets."""
    
    @staticmethod
    def load_iris():
        """Load the classic Iris dataset."""
        from sklearn.datasets import load_iris
        iris = load_iris()
        return iris.data, iris.target, iris.feature_names, iris.target_names
    
    @staticmethod
    def load_boston():
        """Load the Boston housing dataset."""
        from sklearn.datasets import fetch_california_housing
        housing = fetch_california_housing()
        return housing.data, housing.target, housing.feature_names
    
    @staticmethod
    def load_breast_cancer():
        """Load the breast cancer dataset."""
        from sklearn.datasets import load_breast_cancer
        cancer = load_breast_cancer()
        return cancer.data, cancer.target, cancer.feature_names, cancer.target_names
    
    @staticmethod
    def load_digits():
        """Load the digits dataset."""
        from sklearn.datasets import load_digits
        digits = load_digits()
        return digits.data, digits.target, digits.images
    
    @staticmethod
    def generate_regression_data(n_samples=1000, n_features=10, noise=0.1, random_state=42):
        """Generate synthetic regression data."""
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=noise,
            random_state=random_state
        )
        return X, y
    
    @staticmethod
    def generate_classification_data(n_samples=1000, n_features=20, n_classes=2, 
                                   n_informative=10, n_redundant=5, random_state=42):
        """Generate synthetic classification data."""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=n_informative,
            n_redundant=n_redundant,
            random_state=random_state
        )
        return X, y
    
    @staticmethod
    def generate_clustering_data(n_samples=300, n_features=2, n_clusters=3, 
                               cluster_std=1.0, random_state=42):
        """Generate synthetic clustering data."""
        X, y = make_blobs(
            n_samples=n_samples,
            n_features=n_features,
            centers=n_clusters,
            cluster_std=cluster_std,
            random_state=random_state
        )
        return X, y
    
    @staticmethod
    def load_csv(filepath, target_column=None):
        """Load data from CSV file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File {filepath} not found.")
        
        df = pd.read_csv(filepath)
        
        if target_column is None:
            return df.values, None, df.columns.tolist()
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")
        
        X = df.drop(columns=[target_column]).values
        y = df[target_column].values
        feature_names = df.drop(columns=[target_column]).columns.tolist()
        
        return X, y, feature_names
    
    @staticmethod
    def split_data(X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    @staticmethod
    def create_polynomial_features(X, degree=2):
        """Create polynomial features from input data."""
        from sklearn.preprocessing import PolynomialFeatures
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        return poly.fit_transform(X)
    
    @staticmethod
    def add_noise(X, noise_level=0.1, random_state=42):
        """Add Gaussian noise to the data."""
        np.random.seed(random_state)
        noise = np.random.normal(0, noise_level, X.shape)
        return X + noise


def load_sample_datasets():
    """Load all sample datasets for demonstration."""
    datasets = {}
    
    # Regression datasets
    datasets['regression'] = {
        'synthetic': DataLoader.generate_regression_data(),
        'housing': DataLoader.load_boston()
    }
    
    # Classification datasets
    datasets['classification'] = {
        'iris': DataLoader.load_iris(),
        'breast_cancer': DataLoader.load_breast_cancer(),
        'digits': DataLoader.load_digits(),
        'synthetic': DataLoader.generate_classification_data()
    }
    
    # Clustering datasets
    datasets['clustering'] = {
        'synthetic': DataLoader.generate_clustering_data()
    }
    
    return datasets


if __name__ == "__main__":
    # Example usage
    print("Loading sample datasets...")
    datasets = load_sample_datasets()
    
    print(f"Regression datasets: {list(datasets['regression'].keys())}")
    print(f"Classification datasets: {list(datasets['classification'].keys())}")
    print(f"Clustering datasets: {list(datasets['clustering'].keys())}") 