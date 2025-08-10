"""
Random Forest implementation for classification and regression.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List, Union
import matplotlib.pyplot as plt
from collections import Counter
from .decision_tree import DecisionTree, DecisionTreeClassifier, DecisionTreeRegressor


class RandomForest:
    """
    Random Forest model for classification and regression.
    
    Parameters:
    -----------
    n_estimators : int, default=100
        Number of trees in the forest.
    max_depth : int, default=None
        Maximum depth of the trees.
    min_samples_split : int, default=2
        Minimum number of samples required to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples required in a leaf node.
    max_features : str or int, default='sqrt'
        Number of features to consider for best split.
    bootstrap : bool, default=True
        Whether bootstrap samples are used when building trees.
    random_state : int, default=None
        Random state for reproducibility.
    task : str, default='classification'
        Task type ('classification' or 'regression').
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Union[str, int] = 'sqrt', bootstrap: bool = True,
                 random_state: Optional[int] = None, task: str = 'classification'):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.task = task
        self.trees = []
        self.feature_importances = None
        self.is_fitted = False
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForest':
        """
        Fit the Random Forest model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        
        Returns:
        --------
        self : RandomForest
            Fitted model.
        """
        X = np.array(X)
        y = np.array(y)
        
        n_samples, n_features = X.shape
        
        # Determine number of features to consider
        if self.max_features == 'sqrt':
            n_features_to_consider = int(np.sqrt(n_features))
        elif self.max_features == 'log2':
            n_features_to_consider = int(np.log2(n_features))
        elif isinstance(self.max_features, int):
            n_features_to_consider = min(self.max_features, n_features)
        else:
            n_features_to_consider = n_features
        
        # Initialize feature importances
        self.feature_importances = np.zeros(n_features)
        
        # Build trees
        for i in range(self.n_estimators):
            # Create bootstrap sample if specified
            if self.bootstrap:
                indices = np.random.choice(n_samples, n_samples, replace=True)
                X_bootstrap = X[indices]
                y_bootstrap = y[indices]
            else:
                X_bootstrap = X
                y_bootstrap = y
            
            # Create tree
            if self.task == 'classification':
                tree = DecisionTreeClassifier(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    criterion='gini'
                )
            else:
                tree = DecisionTreeRegressor(
                    max_depth=self.max_depth,
                    min_samples_split=self.min_samples_split,
                    min_samples_leaf=self.min_samples_leaf,
                    criterion='mse'
                )
            
            # Fit tree
            tree.fit(X_bootstrap, y_bootstrap)
            self.trees.append(tree)
            
            # Update feature importances (simplified)
            # In practice, you'd implement proper feature importance calculation
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the Random Forest.
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        y_pred : np.ndarray
            Predicted values of shape (n_samples,).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        
        # Get predictions from all trees
        tree_predictions = []
        for tree in self.trees:
            tree_pred = tree.predict(X)
            tree_predictions.append(tree_pred)
        
        tree_predictions = np.array(tree_predictions)
        
        # Aggregate predictions
        if self.task == 'classification':
            # Majority vote for classification
            y_pred = []
            for i in range(n_samples):
                votes = tree_predictions[:, i]
                most_common = Counter(votes).most_common(1)[0][0]
                y_pred.append(most_common)
            return np.array(y_pred)
        else:
            # Mean for regression
            return np.mean(tree_predictions, axis=0)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (classification only).
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        y_prob : np.ndarray
            Predicted class probabilities of shape (n_samples, n_classes).
        """
        if self.task != 'classification':
            raise ValueError("predict_proba is only available for classification.")
        
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        n_samples = X.shape[0]
        
        # Get predictions from all trees
        tree_predictions = []
        for tree in self.trees:
            tree_pred = tree.predict(X)
            tree_predictions.append(tree_pred)
        
        tree_predictions = np.array(tree_predictions)
        
        # Calculate probabilities
        unique_classes = np.unique(np.concatenate(tree_predictions))
        n_classes = len(unique_classes)
        probabilities = np.zeros((n_samples, n_classes))
        
        for i in range(n_samples):
            votes = tree_predictions[:, i]
            for j, class_label in enumerate(unique_classes):
                probabilities[i, j] = np.sum(votes == class_label) / len(votes)
        
        return probabilities
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the score on the given test data and labels.
        
        Parameters:
        -----------
        X : np.ndarray
            Test samples of shape (n_samples, n_features).
        y : np.ndarray
            True values of shape (n_samples,).
        
        Returns:
        --------
        score : float
            Accuracy score for classification, R² for regression.
        """
        y_pred = self.predict(X)
        
        if self.task == 'classification':
            return np.mean(y_pred == y)
        else:
            # R² score for regression
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - (ss_res / ss_tot)
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'max_features': self.max_features,
            'bootstrap': self.bootstrap,
            'random_state': self.random_state,
            'task': self.task
        }
    
    def plot_feature_importance(self, feature_names: Optional[List[str]] = None,
                               top_k: int = 10, figsize: Tuple[int, int] = (10, 6)):
        """Plot feature importance."""
        if self.feature_importances is None:
            print("Feature importance not available.")
            return
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(len(self.feature_importances))]
        
        # Sort features by importance
        indices = np.argsort(self.feature_importances)[::-1]
        top_indices = indices[:top_k]
        
        plt.figure(figsize=figsize)
        plt.bar(range(len(top_indices)), self.feature_importances[top_indices])
        plt.xticks(range(len(top_indices)), 
                   [feature_names[i] for i in top_indices], rotation=45, ha='right')
        plt.title(f'Top {top_k} Feature Importance (Random Forest)')
        plt.xlabel('Features')
        plt.ylabel('Importance')
        plt.tight_layout()
        plt.show()


class RandomForestClassifier(RandomForest):
    """Random Forest Classifier."""
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Union[str, int] = 'sqrt', bootstrap: bool = True,
                 random_state: Optional[int] = None):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                        max_features, bootstrap, random_state, 'classification')


class RandomForestRegressor(RandomForest):
    """Random Forest Regressor."""
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1,
                 max_features: Union[str, int] = 'sqrt', bootstrap: bool = True,
                 random_state: Optional[int] = None):
        super().__init__(n_estimators, max_depth, min_samples_split, min_samples_leaf,
                        max_features, bootstrap, random_state, 'regression')


if __name__ == "__main__":
    # Example usage
    print("Testing Random Forest...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 10
    
    # Classification example
    X_clf = np.random.randn(n_samples, n_features)
    y_clf = (X_clf[:, 0] + X_clf[:, 1] > 0).astype(int)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42
    )
    
    # Test classification
    rf_clf = RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
    rf_clf.fit(X_train_clf, y_train_clf)
    
    train_score_clf = rf_clf.score(X_train_clf, y_train_clf)
    test_score_clf = rf_clf.score(X_test_clf, y_test_clf)
    
    print(f"Classification - Train Accuracy: {train_score_clf:.4f}, Test Accuracy: {test_score_clf:.4f}")
    
    # Regression example
    X_reg = np.random.randn(n_samples, n_features)
    y_reg = np.dot(X_reg, np.random.randn(n_features)) + np.random.normal(0, 0.1, n_samples)
    
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Test regression
    rf_reg = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
    rf_reg.fit(X_train_reg, y_train_reg)
    
    train_score_reg = rf_reg.score(X_train_reg, y_train_reg)
    test_score_reg = rf_reg.score(X_test_reg, y_test_reg)
    
    print(f"Regression - Train R²: {train_score_reg:.4f}, Test R²: {test_score_reg:.4f}")
    
    # Plot feature importance
    feature_names = [f'Feature_{i}' for i in range(n_features)]
    rf_clf.plot_feature_importance(feature_names) 