"""
Evaluation utilities for machine learning models.
Provides comprehensive metrics and evaluation functions.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    silhouette_score, calinski_harabasz_score, davies_bouldin_score
)
from sklearn.model_selection import cross_val_score, KFold
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Union


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self):
        self.metrics = {}
        self.predictions = {}
        self.true_values = {}
    
    def evaluate_regression(self, y_true: np.ndarray, y_pred: np.ndarray, 
                          model_name: str = "model") -> Dict[str, float]:
        """Evaluate regression model performance."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': self._mean_absolute_percentage_error(y_true, y_pred)
        }
        
        self.metrics[model_name] = metrics
        self.predictions[model_name] = y_pred
        self.true_values[model_name] = y_true
        
        return metrics
    
    def evaluate_classification(self, y_true: np.ndarray, y_pred: np.ndarray,
                              y_prob: Optional[np.ndarray] = None,
                              model_name: str = "model") -> Dict[str, float]:
        """Evaluate classification model performance."""
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        # Add ROC AUC if probabilities are provided
        if y_prob is not None:
            if len(np.unique(y_true)) == 2:  # Binary classification
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            else:  # Multiclass classification
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr')
        
        self.metrics[model_name] = metrics
        self.predictions[model_name] = y_pred
        self.true_values[model_name] = y_true
        
        return metrics
    
    def evaluate_clustering(self, X: np.ndarray, labels: np.ndarray,
                          model_name: str = "model") -> Dict[str, float]:
        """Evaluate clustering model performance."""
        X = np.array(X)
        labels = np.array(labels)
        
        metrics = {
            'silhouette_score': silhouette_score(X, labels),
            'calinski_harabasz_score': calinski_harabasz_score(X, labels),
            'davies_bouldin_score': davies_bouldin_score(X, labels)
        }
        
        self.metrics[model_name] = metrics
        self.predictions[model_name] = labels
        
        return metrics
    
    def cross_validate(self, model, X: np.ndarray, y: np.ndarray,
                      cv: int = 5, scoring: str = 'accuracy') -> Dict[str, float]:
        """Perform cross-validation."""
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scoring)
        
        return {
            'mean_score': cv_scores.mean(),
            'std_score': cv_scores.std(),
            'scores': cv_scores.tolist()
        }
    
    def compare_models(self, model_names: List[str] = None) -> pd.DataFrame:
        """Compare multiple models based on their metrics."""
        if model_names is None:
            model_names = list(self.metrics.keys())
        
        comparison_data = []
        for name in model_names:
            if name in self.metrics:
                metrics = self.metrics[name].copy()
                metrics['model'] = name
                comparison_data.append(metrics)
        
        return pd.DataFrame(comparison_data)
    
    def plot_regression_results(self, model_names: List[str] = None, 
                              figsize: Tuple[int, int] = (12, 8)):
        """Plot regression results."""
        if model_names is None:
            model_names = list(self.metrics.keys())
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Regression Model Comparison', fontsize=16)
        
        # Plot 1: True vs Predicted
        ax1 = axes[0, 0]
        for name in model_names:
            if name in self.predictions and name in self.true_values:
                y_true = self.true_values[name]
                y_pred = self.predictions[name]
                ax1.scatter(y_true, y_pred, alpha=0.6, label=name)
        
        ax1.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
        ax1.set_xlabel('True Values')
        ax1.set_ylabel('Predictions')
        ax1.set_title('True vs Predicted')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Residuals
        ax2 = axes[0, 1]
        for name in model_names:
            if name in self.predictions and name in self.true_values:
                y_true = self.true_values[name]
                y_pred = self.predictions[name]
                residuals = y_true - y_pred
                ax2.scatter(y_pred, residuals, alpha=0.6, label=name)
        
        ax2.axhline(y=0, color='r', linestyle='--')
        ax2.set_xlabel('Predictions')
        ax2.set_ylabel('Residuals')
        ax2.set_title('Residual Plot')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Metrics comparison
        ax3 = axes[1, 0]
        comparison_df = self.compare_models(model_names)
        if not comparison_df.empty:
            metrics_to_plot = ['mse', 'rmse', 'mae', 'r2']
            available_metrics = [m for m in metrics_to_plot if m in comparison_df.columns]
            
            if available_metrics:
                comparison_df[available_metrics].plot(kind='bar', ax=ax3)
                ax3.set_title('Metrics Comparison')
                ax3.set_ylabel('Score')
                ax3.tick_params(axis='x', rotation=45)
        
        # Plot 4: Residual distribution
        ax4 = axes[1, 1]
        for name in model_names:
            if name in self.predictions and name in self.true_values:
                y_true = self.true_values[name]
                y_pred = self.predictions[name]
                residuals = y_true - y_pred
                ax4.hist(residuals, alpha=0.6, label=name, bins=20)
        
        ax4.set_xlabel('Residuals')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Residual Distribution')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def plot_classification_results(self, model_names: List[str] = None,
                                  figsize: Tuple[int, int] = (15, 10)):
        """Plot classification results."""
        if model_names is None:
            model_names = list(self.metrics.keys())
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        fig.suptitle('Classification Model Comparison', fontsize=16)
        
        # Plot 1: Confusion Matrix (first model)
        ax1 = axes[0, 0]
        if model_names and model_names[0] in self.predictions and model_names[0] in self.true_values:
            cm = confusion_matrix(self.true_values[model_names[0]], self.predictions[model_names[0]])
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
            ax1.set_title(f'Confusion Matrix - {model_names[0]}')
            ax1.set_xlabel('Predicted')
            ax1.set_ylabel('Actual')
        
        # Plot 2: Metrics comparison
        ax2 = axes[0, 1]
        comparison_df = self.compare_models(model_names)
        if not comparison_df.empty:
            metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1']
            available_metrics = [m for m in metrics_to_plot if m in comparison_df.columns]
            
            if available_metrics:
                comparison_df[available_metrics].plot(kind='bar', ax=ax2)
                ax2.set_title('Metrics Comparison')
                ax2.set_ylabel('Score')
                ax2.tick_params(axis='x', rotation=45)
        
        # Plot 3: ROC Curve (if probabilities available)
        ax3 = axes[0, 2]
        # Placeholder for ROC curve
        
        # Plot 4: Precision-Recall Curve
        ax4 = axes[1, 0]
        # Placeholder for Precision-Recall curve
        
        # Plot 5: Feature Importance (if available)
        ax5 = axes[1, 1]
        # Placeholder for feature importance
        
        # Plot 6: Learning Curves
        ax6 = axes[1, 2]
        # Placeholder for learning curves
        
        plt.tight_layout()
        plt.show()
    
    def _mean_absolute_percentage_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Percentage Error."""
        return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


class MetricsCalculator:
    """Static methods for calculating various metrics."""
    
    @staticmethod
    def calculate_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate all regression metrics."""
        return {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
    
    @staticmethod
    def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                                       y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
        """Calculate all classification metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        if y_prob is not None:
            if len(np.unique(y_true)) == 2:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob)
            else:
                metrics['roc_auc'] = roc_auc_score(y_true, y_prob, multi_class='ovr')
        
        return metrics
    
    @staticmethod
    def calculate_clustering_metrics(X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Calculate all clustering metrics."""
        return {
            'silhouette_score': silhouette_score(X, labels),
            'calinski_harabasz_score': calinski_harabasz_score(X, labels),
            'davies_bouldin_score': davies_bouldin_score(X, labels)
        }


def print_evaluation_report(metrics: Dict[str, float], model_name: str = "Model"):
    """Print a formatted evaluation report."""
    print(f"\n{'='*50}")
    print(f"EVALUATION REPORT: {model_name}")
    print(f"{'='*50}")
    
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"{metric.upper():<20}: {value:.4f}")
        else:
            print(f"{metric.upper():<20}: {value}")
    
    print(f"{'='*50}")


if __name__ == "__main__":
    # Example usage
    print("Testing evaluation utilities...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    
    # Regression example
    X_reg = np.random.randn(n_samples, 5)
    y_reg_true = np.dot(X_reg, np.random.randn(5)) + np.random.normal(0, 0.1, n_samples)
    y_reg_pred = y_reg_true + np.random.normal(0, 0.2, n_samples)
    
    # Classification example
    y_clf_true = np.random.randint(0, 3, n_samples)
    y_clf_pred = np.random.randint(0, 3, n_samples)
    y_clf_prob = np.random.rand(n_samples, 3)
    
    # Test evaluator
    evaluator = ModelEvaluator()
    
    # Evaluate regression
    reg_metrics = evaluator.evaluate_regression(y_reg_true, y_reg_pred, "regression_model")
    print_evaluation_report(reg_metrics, "Regression Model")
    
    # Evaluate classification
    clf_metrics = evaluator.evaluate_classification(y_clf_true, y_clf_pred, y_clf_prob, "classification_model")
    print_evaluation_report(clf_metrics, "Classification Model") 