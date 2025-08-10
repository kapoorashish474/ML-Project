"""
Decision Tree implementation for classification and regression.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List, Union
import matplotlib.pyplot as plt
from collections import Counter


class DecisionTree:
    """
    Decision Tree model for classification and regression.
    
    Parameters:
    -----------
    max_depth : int, default=None
        Maximum depth of the tree.
    min_samples_split : int, default=2
        Minimum number of samples required to split a node.
    min_samples_leaf : int, default=1
        Minimum number of samples required in a leaf node.
    criterion : str, default='gini'
        Criterion for splitting ('gini', 'entropy' for classification;
        'mse', 'mae' for regression).
    task : str, default='classification'
        Task type ('classification' or 'regression').
    """
    
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, criterion: str = 'gini',
                 task: str = 'classification'):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.criterion = criterion
        self.task = task
        self.root = None
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'DecisionTree':
        """
        Fit the decision tree model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        
        Returns:
        --------
        self : DecisionTree
            Fitted model.
        """
        X = np.array(X)
        y = np.array(y)
        
        # Validate inputs
        if self.task == 'classification':
            self.classes = np.unique(y)
        
        # Build the tree
        self.root = self._build_tree(X, y, depth=0)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the decision tree.
        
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
        predictions = []
        
        for sample in X:
            prediction = self._predict_sample(sample, self.root)
            predictions.append(prediction)
        
        return np.array(predictions)
    
    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> 'Node':
        """Recursively build the decision tree."""
        n_samples, n_features = X.shape
        
        # Check stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           n_samples < 2 * self.min_samples_leaf:
            return Node(value=self._get_leaf_value(y))
        
        # Find best split
        best_split = self._find_best_split(X, y)
        
        if best_split is None:
            return Node(value=self._get_leaf_value(y))
        
        feature_idx, threshold = best_split
        
        # Split the data
        left_mask = X[:, feature_idx] <= threshold
        right_mask = ~left_mask
        
        # Check if split is valid
        if np.sum(left_mask) < self.min_samples_leaf or \
           np.sum(right_mask) < self.min_samples_leaf:
            return Node(value=self._get_leaf_value(y))
        
        # Create child nodes
        left_node = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_node = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return Node(
            feature_idx=feature_idx,
            threshold=threshold,
            left=left_node,
            right=right_node
        )
    
    def _find_best_split(self, X: np.ndarray, y: np.ndarray) -> Optional[Tuple[int, float]]:
        """Find the best split for the current node."""
        n_samples, n_features = X.shape
        best_score = float('inf') if self.task == 'regression' else -float('inf')
        best_split = None
        
        for feature_idx in range(n_features):
            thresholds = np.unique(X[:, feature_idx])
            
            for threshold in thresholds:
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or \
                   np.sum(right_mask) < self.min_samples_leaf:
                    continue
                
                score = self._calculate_split_score(y[left_mask], y[right_mask])
                
                if self.task == 'regression':
                    if score < best_score:
                        best_score = score
                        best_split = (feature_idx, threshold)
                else:
                    if score > best_score:
                        best_score = score
                        best_split = (feature_idx, threshold)
        
        return best_split
    
    def _calculate_split_score(self, y_left: np.ndarray, y_right: np.ndarray) -> float:
        """Calculate the score for a split."""
        if self.task == 'classification':
            if self.criterion == 'gini':
                return self._gini_impurity(y_left) + self._gini_impurity(y_right)
            elif self.criterion == 'entropy':
                return self._entropy(y_left) + self._entropy(y_right)
        else:  # regression
            if self.criterion == 'mse':
                return self._mse(y_left) + self._mse(y_right)
            elif self.criterion == 'mae':
                return self._mae(y_left) + self._mae(y_right)
        
        return 0.0
    
    def _gini_impurity(self, y: np.ndarray) -> float:
        """Calculate Gini impurity."""
        if len(y) == 0:
            return 0.0
        
        counts = Counter(y)
        probabilities = [count / len(y) for count in counts.values()]
        return 1 - sum(p ** 2 for p in probabilities)
    
    def _entropy(self, y: np.ndarray) -> float:
        """Calculate entropy."""
        if len(y) == 0:
            return 0.0
        
        counts = Counter(y)
        probabilities = [count / len(y) for count in counts.values()]
        return -sum(p * np.log2(p) for p in probabilities if p > 0)
    
    def _mse(self, y: np.ndarray) -> float:
        """Calculate mean squared error."""
        if len(y) == 0:
            return 0.0
        return np.mean((y - np.mean(y)) ** 2)
    
    def _mae(self, y: np.ndarray) -> float:
        """Calculate mean absolute error."""
        if len(y) == 0:
            return 0.0
        return np.mean(np.abs(y - np.mean(y)))
    
    def _get_leaf_value(self, y: np.ndarray):
        """Get the value for a leaf node."""
        if self.task == 'classification':
            return Counter(y).most_common(1)[0][0]
        else:
            return np.mean(y)
    
    def _predict_sample(self, sample: np.ndarray, node: 'Node'):
        """Predict a single sample by traversing the tree."""
        if node.is_leaf():
            return node.value
        
        if sample[node.feature_idx] <= node.threshold:
            return self._predict_sample(sample, node.left)
        else:
            return self._predict_sample(sample, node.right)
    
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
    
    def get_depth(self) -> int:
        """Get the depth of the tree."""
        return self._get_node_depth(self.root)
    
    def _get_node_depth(self, node: 'Node') -> int:
        """Get the depth of a node."""
        if node.is_leaf():
            return 0
        return 1 + max(self._get_node_depth(node.left), self._get_node_depth(node.right))
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'criterion': self.criterion,
            'task': self.task
        }
    
    def plot_tree(self, feature_names: Optional[List[str]] = None, 
                 figsize: Tuple[int, int] = (15, 10)):
        """Plot the decision tree structure."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting.")
        
        fig, ax = plt.subplots(figsize=figsize)
        self._plot_node(self.root, 0, 0, 1, ax, feature_names)
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        ax.set_aspect('equal')
        ax.axis('off')
        plt.title('Decision Tree Structure')
        plt.show()
    
    def _plot_node(self, node: 'Node', x: float, y: float, width: float, 
                   ax: plt.Axes, feature_names: Optional[List[str]] = None):
        """Recursively plot a node and its children."""
        if node.is_leaf():
            # Plot leaf node
            ax.text(x, y, f'Leaf\n{node.value}', 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen'),
                   ha='center', va='center')
        else:
            # Plot internal node
            feature_name = feature_names[node.feature_idx] if feature_names else f'Feature {node.feature_idx}'
            ax.text(x, y, f'{feature_name}\n≤ {node.threshold:.2f}', 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue'),
                   ha='center', va='center')
            
            # Plot children
            child_width = width / 2
            left_x = x - child_width / 2
            right_x = x + child_width / 2
            child_y = y - 0.2
            
            # Draw edges
            ax.plot([x, left_x], [y, child_y], 'k-')
            ax.plot([x, right_x], [y, child_y], 'k-')
            
            # Recursively plot children
            self._plot_node(node.left, left_x, child_y, child_width, ax, feature_names)
            self._plot_node(node.right, right_x, child_y, child_width, ax, feature_names)


class Node:
    """Node class for the decision tree."""
    
    def __init__(self, feature_idx: Optional[int] = None, threshold: Optional[float] = None,
                 left: Optional['Node'] = None, right: Optional['Node'] = None,
                 value: Optional[Union[int, float]] = None):
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
    
    def is_leaf(self) -> bool:
        """Check if the node is a leaf."""
        return self.left is None and self.right is None


class DecisionTreeClassifier(DecisionTree):
    """Decision Tree Classifier."""
    
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, criterion: str = 'gini'):
        super().__init__(max_depth, min_samples_split, min_samples_leaf, criterion, 'classification')


class DecisionTreeRegressor(DecisionTree):
    """Decision Tree Regressor."""
    
    def __init__(self, max_depth: Optional[int] = None, min_samples_split: int = 2,
                 min_samples_leaf: int = 1, criterion: str = 'mse'):
        super().__init__(max_depth, min_samples_split, min_samples_leaf, criterion, 'regression')


if __name__ == "__main__":
    # Example usage
    print("Testing Decision Tree...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 4
    
    # Classification example
    X_clf = np.random.randn(n_samples, n_features)
    y_clf = (X_clf[:, 0] + X_clf[:, 1] > 0).astype(int)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42
    )
    
    # Test classification
    dt_clf = DecisionTreeClassifier(max_depth=5, criterion='gini')
    dt_clf.fit(X_train_clf, y_train_clf)
    
    train_score_clf = dt_clf.score(X_train_clf, y_train_clf)
    test_score_clf = dt_clf.score(X_test_clf, y_test_clf)
    
    print(f"Classification - Train Accuracy: {train_score_clf:.4f}, Test Accuracy: {test_score_clf:.4f}")
    print(f"Tree Depth: {dt_clf.get_depth()}")
    
    # Regression example
    X_reg = np.random.randn(n_samples, n_features)
    y_reg = np.dot(X_reg, np.random.randn(n_features)) + np.random.normal(0, 0.1, n_samples)
    
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    
    # Test regression
    dt_reg = DecisionTreeRegressor(max_depth=5, criterion='mse')
    dt_reg.fit(X_train_reg, y_train_reg)
    
    train_score_reg = dt_reg.score(X_train_reg, y_train_reg)
    test_score_reg = dt_reg.score(X_test_reg, y_test_reg)
    
    print(f"Regression - Train R²: {train_score_reg:.4f}, Test R²: {test_score_reg:.4f}")
    print(f"Tree Depth: {dt_reg.get_depth()}")
    
    # Plot tree structure
    feature_names = [f'Feature_{i}' for i in range(n_features)]
    dt_clf.plot_tree(feature_names) 