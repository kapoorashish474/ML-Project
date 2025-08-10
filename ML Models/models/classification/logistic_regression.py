"""
Logistic Regression implementation for classification.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler


class LogisticRegression:
    """
    Logistic Regression model for binary and multiclass classification.
    
    Parameters:
    -----------
    learning_rate : float, default=0.01
        Learning rate for gradient descent.
    max_iterations : int, default=1000
        Maximum number of iterations for gradient descent.
    tolerance : float, default=1e-6
        Tolerance for convergence.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
    multi_class : str, default='ovr'
        Strategy for multiclass classification ('ovr' or 'multinomial').
    """
    
    def __init__(self, learning_rate: float = 0.01, max_iterations: int = 1000,
                 tolerance: float = 1e-6, fit_intercept: bool = True,
                 multi_class: str = 'ovr'):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.fit_intercept = fit_intercept
        self.multi_class = multi_class
        self.weights = None
        self.bias = None
        self.classes = None
        self.scaler = StandardScaler()
        self.cost_history = []
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegression':
        """
        Fit the logistic regression model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        
        Returns:
        --------
        self : LogisticRegression
            Fitted model.
        """
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Get unique classes
        self.classes = np.unique(y)
        n_classes = len(self.classes)
        
        if n_classes == 2:
            # Binary classification
            self._fit_binary(X_scaled, y)
        else:
            # Multiclass classification
            if self.multi_class == 'ovr':
                self._fit_ovr(X_scaled, y)
            else:
                self._fit_multinomial(X_scaled, y)
        
        self.is_fitted = True
        return self
    
    def _fit_binary(self, X: np.ndarray, y: np.ndarray):
        """Fit binary classification model."""
        # Convert to binary labels
        y_binary = (y == self.classes[1]).astype(int)
        
        n_samples, n_features = X.shape
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            n_features += 1
        
        # Initialize parameters
        self.weights = np.zeros((n_features, 1))
        
        # Gradient descent
        for iteration in range(self.max_iterations):
            # Forward pass
            y_pred = self._sigmoid(np.dot(X, self.weights))
            
            # Compute gradients
            gradients = self._compute_gradients(X, y_binary.reshape(-1, 1), y_pred)
            
            # Update parameters
            self.weights -= self.learning_rate * gradients
            
            # Compute cost
            cost = self._compute_cost(y_binary.reshape(-1, 1), y_pred)
            self.cost_history.append(cost)
            
            # Check convergence
            if iteration > 0 and abs(self.cost_history[-1] - self.cost_history[-2]) < self.tolerance:
                break
        
        # Extract bias and weights
        if self.fit_intercept:
            self.bias = self.weights[0, 0]
            self.weights = self.weights[1:, 0]
        else:
            self.bias = 0
            self.weights = self.weights.flatten()
    
    def _fit_ovr(self, X: np.ndarray, y: np.ndarray):
        """Fit one-vs-rest multiclass classification model."""
        n_classes = len(self.classes)
        n_samples, n_features = X.shape
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            n_features += 1
        
        # Initialize parameters for each class
        self.weights = np.zeros((n_features, n_classes))
        
        # Train one classifier per class
        for i, class_label in enumerate(self.classes):
            # Create binary labels for current class
            y_binary = (y == class_label).astype(int)
            
            # Initialize weights for current class
            class_weights = np.zeros((n_features, 1))
            
            # Gradient descent for current class
            for iteration in range(self.max_iterations):
                # Forward pass
                y_pred = self._sigmoid(np.dot(X, class_weights))
                
                # Compute gradients
                gradients = self._compute_gradients(X, y_binary.reshape(-1, 1), y_pred)
                
                # Update parameters
                class_weights -= self.learning_rate * gradients
                
                # Check convergence
                if iteration > 0:
                    cost = self._compute_cost(y_binary.reshape(-1, 1), y_pred)
                    if iteration == 1:
                        prev_cost = cost
                    elif abs(cost - prev_cost) < self.tolerance:
                        break
                    prev_cost = cost
            
            self.weights[:, i] = class_weights.flatten()
        
        # Extract bias and weights
        if self.fit_intercept:
            self.bias = self.weights[0, :]
            self.weights = self.weights[1:, :]
        else:
            self.bias = np.zeros(n_classes)
    
    def _fit_multinomial(self, X: np.ndarray, y: np.ndarray):
        """Fit multinomial multiclass classification model."""
        # This is a simplified implementation
        # In practice, you'd use softmax regression
        self._fit_ovr(X, y)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels for samples in X.
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        y_pred : np.ndarray
            Predicted class labels of shape (n_samples,).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        X_scaled = self.scaler.transform(X)
        
        if len(self.classes) == 2:
            # Binary classification
            y_pred = self._predict_binary(X_scaled)
        else:
            # Multiclass classification
            y_pred = self._predict_multiclass(X_scaled)
        
        return y_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities for samples in X.
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        y_prob : np.ndarray
            Predicted class probabilities of shape (n_samples, n_classes).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        X_scaled = self.scaler.transform(X)
        
        if len(self.classes) == 2:
            # Binary classification
            proba = self._predict_proba_binary(X_scaled)
            return np.column_stack([1 - proba, proba])
        else:
            # Multiclass classification
            return self._predict_proba_multiclass(X_scaled)
    
    def _predict_binary(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels."""
        n_samples = X.shape[0]
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            weights = np.concatenate([[self.bias], self.weights])
        else:
            weights = self.weights
        
        # Compute probabilities
        z = np.dot(X, weights)
        probabilities = self._sigmoid(z)
        
        # Convert to class labels
        return np.where(probabilities >= 0.5, self.classes[1], self.classes[0])
    
    def _predict_multiclass(self, X: np.ndarray) -> np.ndarray:
        """Predict multiclass labels using one-vs-rest."""
        n_samples = X.shape[0]
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            weights = np.vstack([self.bias, self.weights])
        else:
            weights = self.weights
        
        # Compute probabilities for each class
        z = np.dot(X, weights)
        probabilities = self._sigmoid(z)
        
        # Return class with highest probability
        return self.classes[np.argmax(probabilities, axis=1)]
    
    def _predict_proba_binary(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class probabilities."""
        n_samples = X.shape[0]
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            weights = np.concatenate([[self.bias], self.weights])
        else:
            weights = self.weights
        
        # Compute probabilities
        z = np.dot(X, weights)
        return self._sigmoid(z)
    
    def _predict_proba_multiclass(self, X: np.ndarray) -> np.ndarray:
        """Predict multiclass probabilities using one-vs-rest."""
        n_samples = X.shape[0]
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            weights = np.vstack([self.bias, self.weights])
        else:
            weights = self.weights
        
        # Compute probabilities for each class
        z = np.dot(X, weights)
        probabilities = self._sigmoid(z)
        
        # Normalize probabilities
        row_sums = probabilities.sum(axis=1)
        probabilities = probabilities / row_sums[:, np.newaxis]
        
        return probabilities
    
    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        """Compute sigmoid function."""
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute gradients for logistic regression."""
        n_samples = X.shape[0]
        error = y_pred - y
        gradients = (1 / n_samples) * np.dot(X.T, error)
        return gradients
    
    def _compute_cost(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute logistic regression cost (cross-entropy)."""
        n_samples = y.shape[0]
        epsilon = 1e-15  # Small value to avoid log(0)
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        cost = -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
        return cost
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the accuracy score on the given test data and labels.
        
        Parameters:
        -----------
        X : np.ndarray
            Test samples of shape (n_samples, n_features).
        y : np.ndarray
            True labels of shape (n_samples,).
        
        Returns:
        --------
        score : float
            Accuracy score.
        """
        y_pred = self.predict(X)
        return np.mean(y_pred == y)
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'learning_rate': self.learning_rate,
            'max_iterations': self.max_iterations,
            'tolerance': self.tolerance,
            'fit_intercept': self.fit_intercept,
            'multi_class': self.multi_class
        }
    
    def plot_cost_history(self, figsize: Tuple[int, int] = (10, 6)):
        """Plot the cost history during training."""
        if not self.cost_history:
            raise ValueError("No cost history available. Model must be fitted first.")
        
        plt.figure(figsize=figsize)
        plt.plot(self.cost_history)
        plt.title('Cost History During Training')
        plt.xlabel('Iteration')
        plt.ylabel('Cost (Cross-Entropy)')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_decision_boundary(self, X: np.ndarray, y: np.ndarray, 
                             figsize: Tuple[int, int] = (10, 6)):
        """Plot decision boundary for 2D data."""
        if X.shape[1] != 2:
            raise ValueError("This plot is only available for 2D data.")
        
        # Create mesh grid
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                            np.arange(y_min, y_max, 0.01))
        
        # Predict on mesh grid
        Z = self.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Plot decision boundary
        plt.figure(figsize=figsize)
        plt.contourf(xx, yy, Z, alpha=0.4)
        plt.scatter(X[:, 0], X[:, 1], c=y, alpha=0.8)
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title('Decision Boundary')
        plt.colorbar()
        plt.show()


if __name__ == "__main__":
    # Example usage
    print("Testing Logistic Regression...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 2
    
    # Binary classification
    X_binary = np.random.randn(n_samples, n_features)
    y_binary = (X_binary[:, 0] + X_binary[:, 1] > 0).astype(int)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X_binary, y_binary, test_size=0.2, random_state=42
    )
    
    # Test binary classification
    lr_binary = LogisticRegression(learning_rate=0.1, max_iterations=1000)
    lr_binary.fit(X_train, y_train)
    
    train_score = lr_binary.score(X_train, y_train)
    test_score = lr_binary.score(X_test, y_test)
    
    print(f"Binary Classification - Train Accuracy: {train_score:.4f}, Test Accuracy: {test_score:.4f}")
    
    # Multiclass classification
    X_multi = np.random.randn(n_samples, n_features)
    y_multi = np.random.randint(0, 3, n_samples)
    
    X_train_multi, X_test_multi, y_train_multi, y_test_multi = train_test_split(
        X_multi, y_multi, test_size=0.2, random_state=42
    )
    
    lr_multi = LogisticRegression(learning_rate=0.1, max_iterations=1000, multi_class='ovr')
    lr_multi.fit(X_train_multi, y_train_multi)
    
    train_score_multi = lr_multi.score(X_train_multi, y_train_multi)
    test_score_multi = lr_multi.score(X_test_multi, y_test_multi)
    
    print(f"Multiclass Classification - Train Accuracy: {train_score_multi:.4f}, Test Accuracy: {test_score_multi:.4f}")
    
    # Plot cost history
    lr_binary.plot_cost_history()
    
    # Plot decision boundary
    lr_binary.plot_decision_boundary(X_test, y_test) 