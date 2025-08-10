"""
Visualization utilities for machine learning models.
Provides comprehensive plotting functions for data analysis and model results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class DataVisualizer:
    """Comprehensive data visualization class."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
    
    def plot_data_distribution(self, X: np.ndarray, feature_names: List[str] = None,
                              figsize: Tuple[int, int] = None):
        """Plot distribution of features in the dataset."""
        if figsize is None:
            figsize = self.figsize
        
        X = np.array(X)
        n_features = X.shape[1]
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(n_features)]
        
        fig, axes = plt.subplots(2, (n_features + 1) // 2, figsize=figsize)
        axes = axes.flatten() if n_features > 1 else [axes]
        
        for i in range(n_features):
            axes[i].hist(X[:, i], bins=30, alpha=0.7, edgecolor='black')
            axes[i].set_title(f'Distribution of {feature_names[i]}')
            axes[i].set_xlabel(feature_names[i])
            axes[i].set_ylabel('Frequency')
            axes[i].grid(True, alpha=0.3)
        
        # Hide empty subplots
        for i in range(n_features, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_matrix(self, X: np.ndarray, feature_names: List[str] = None,
                               figsize: Tuple[int, int] = None):
        """Plot correlation matrix of features."""
        if figsize is None:
            figsize = self.figsize
        
        X = np.array(X)
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        # Calculate correlation matrix
        df = pd.DataFrame(X, columns=feature_names)
        corr_matrix = df.corr()
        
        plt.figure(figsize=figsize)
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    def plot_scatter_matrix(self, X: np.ndarray, y: Optional[np.ndarray] = None,
                           feature_names: List[str] = None, figsize: Tuple[int, int] = None):
        """Plot scatter matrix of features."""
        if figsize is None:
            figsize = self.figsize
        
        X = np.array(X)
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        df = pd.DataFrame(X, columns=feature_names)
        
        if y is not None:
            df['target'] = y
            hue = 'target'
        else:
            hue = None
        
        sns.pairplot(df, hue=hue, diag_kind='hist', plot_kws={'alpha': 0.6})
        plt.show()
    
    def plot_target_distribution(self, y: np.ndarray, target_name: str = "Target",
                                figsize: Tuple[int, int] = None):
        """Plot distribution of target variable."""
        if figsize is None:
            figsize = self.figsize
        
        y = np.array(y)
        
        plt.figure(figsize=figsize)
        
        if len(np.unique(y)) <= 10:  # Categorical target
            plt.subplot(1, 2, 1)
            sns.countplot(y=y)
            plt.title(f'Distribution of {target_name}')
            plt.xlabel(target_name)
            plt.ylabel('Count')
            
            plt.subplot(1, 2, 2)
            plt.pie(np.bincount(y), labels=np.unique(y), autopct='%1.1f%%')
            plt.title(f'Pie Chart of {target_name}')
        
        else:  # Continuous target
            plt.subplot(1, 2, 1)
            plt.hist(y, bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'Distribution of {target_name}')
            plt.xlabel(target_name)
            plt.ylabel('Frequency')
            
            plt.subplot(1, 2, 2)
            plt.boxplot(y)
            plt.title(f'Box Plot of {target_name}')
            plt.ylabel(target_name)
        
        plt.tight_layout()
        plt.show()
    
    def plot_feature_importance(self, feature_importance: np.ndarray, 
                               feature_names: List[str] = None,
                               top_k: int = 10, figsize: Tuple[int, int] = None):
        """Plot feature importance."""
        if figsize is None:
            figsize = self.figsize
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(feature_importance))]
        
        # Sort features by importance
        indices = np.argsort(feature_importance)[::-1]
        top_indices = indices[:top_k]
        
        plt.figure(figsize=figsize)
        plt.bar(range(len(top_indices)), feature_importance[top_indices])
        plt.xticks(range(len(top_indices)), 
                   [feature_names[i] for i in top_indices], rotation=45, ha='right')
        plt.title(f'Top {top_k} Feature Importance')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()
    
    def plot_learning_curves(self, train_sizes: np.ndarray, train_scores: np.ndarray,
                            val_scores: np.ndarray, figsize: Tuple[int, int] = None):
        """Plot learning curves."""
        if figsize is None:
            figsize = self.figsize
        
        plt.figure(figsize=figsize)
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='r')
        
        plt.plot(train_sizes, val_mean, 'o-', color='g', label='Cross-validation score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='g')
        
        plt.xlabel('Training Examples')
        plt.ylabel('Score')
        plt.title('Learning Curves')
        plt.legend(loc='best')
        plt.grid(True)
        plt.show()
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             class_names: List[str] = None, figsize: Tuple[int, int] = None):
        """Plot confusion matrix."""
        if figsize is None:
            figsize = self.figsize
        
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_prob: np.ndarray,
                      class_names: List[str] = None, figsize: Tuple[int, int] = None):
        """Plot ROC curves."""
        if figsize is None:
            figsize = self.figsize
        
        from sklearn.metrics import roc_curve, auc
        
        plt.figure(figsize=figsize)
        
        if len(np.unique(y_true)) == 2:  # Binary classification
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, color='darkorange', lw=2, 
                    label=f'ROC curve (AUC = {roc_auc:.2f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC) Curve')
            plt.legend(loc="lower right")
        
        else:  # Multiclass classification
            from sklearn.preprocessing import label_binarize
            from itertools import cycle
            
            # Binarize the output
            y_bin = label_binarize(y_true, classes=np.unique(y_true))
            n_classes = y_bin.shape[1]
            
            # Compute ROC curve and ROC area for each class
            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            
            for i in range(n_classes):
                fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc[i] = auc(fpr[i], tpr[i])
            
            colors = cycle(['aqua', 'darkorange', 'cornflowerblue'])
            for i, color in zip(range(n_classes), colors):
                class_name = class_names[i] if class_names else f'Class {i}'
                plt.plot(fpr[i], tpr[i], color=color, lw=2,
                        label=f'{class_name} (AUC = {roc_auc[i]:.2f})')
            
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Multiclass ROC Curves')
            plt.legend(loc="lower right")
        
        plt.grid(True, alpha=0.3)
        plt.show()


class InteractiveVisualizer:
    """Interactive visualization using Plotly."""
    
    @staticmethod
    def plot_3d_scatter(X: np.ndarray, y: Optional[np.ndarray] = None,
                       feature_names: List[str] = None):
        """Create interactive 3D scatter plot."""
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        if X.shape[1] < 3:
            raise ValueError("Need at least 3 features for 3D plot")
        
        df = pd.DataFrame(X[:, :3], columns=feature_names[:3])
        
        if y is not None:
            df['target'] = y
            fig = px.scatter_3d(df, x=feature_names[0], y=feature_names[1], 
                               z=feature_names[2], color='target',
                               title='3D Scatter Plot')
        else:
            fig = px.scatter_3d(df, x=feature_names[0], y=feature_names[1], 
                               z=feature_names[2], title='3D Scatter Plot')
        
        fig.show()
    
    @staticmethod
    def plot_interactive_correlation(X: np.ndarray, feature_names: List[str] = None):
        """Create interactive correlation heatmap."""
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        df = pd.DataFrame(X, columns=feature_names)
        corr_matrix = df.corr()
        
        fig = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns,
            y=corr_matrix.columns,
            colorscale='RdBu',
            zmid=0
        ))
        
        fig.update_layout(
            title='Interactive Correlation Matrix',
            xaxis_title='Features',
            yaxis_title='Features'
        )
        
        fig.show()
    
    @staticmethod
    def plot_model_comparison(metrics_dict: Dict[str, Dict[str, float]]):
        """Create interactive model comparison plot."""
        models = list(metrics_dict.keys())
        metrics = list(metrics_dict[models[0]].keys())
        
        fig = make_subplots(
            rows=1, cols=len(metrics),
            subplot_titles=metrics,
            specs=[[{"type": "bar"} for _ in metrics]]
        )
        
        for i, metric in enumerate(metrics):
            values = [metrics_dict[model].get(metric, 0) for model in models]
            fig.add_trace(
                go.Bar(x=models, y=values, name=metric),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Model Comparison',
            showlegend=False,
            height=400
        )
        
        fig.show()


def create_summary_plots(X: np.ndarray, y: Optional[np.ndarray] = None,
                        feature_names: List[str] = None, target_name: str = "Target"):
    """Create a comprehensive set of summary plots."""
    visualizer = DataVisualizer()
    
    print("Creating data summary plots...")
    
    # Data distribution
    visualizer.plot_data_distribution(X, feature_names)
    
    # Correlation matrix
    visualizer.plot_correlation_matrix(X, feature_names)
    
    # Scatter matrix
    visualizer.plot_scatter_matrix(X, y, feature_names)
    
    # Target distribution
    if y is not None:
        visualizer.plot_target_distribution(y, target_name)


if __name__ == "__main__":
    # Example usage
    print("Testing visualization utilities...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 5
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, 3, n_samples)
    
    feature_names = [f'Feature_{i}' for i in range(n_features)]
    
    # Test visualizer
    visualizer = DataVisualizer()
    
    # Plot data distribution
    visualizer.plot_data_distribution(X, feature_names)
    
    # Plot correlation matrix
    visualizer.plot_correlation_matrix(X, feature_names)
    
    # Plot target distribution
    visualizer.plot_target_distribution(y, "Target")
    
    print("Visualization tests completed!") 