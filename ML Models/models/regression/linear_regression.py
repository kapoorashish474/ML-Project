"""
Linear Regression implementation with gradient descent optimization.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
import matplotlib.pyplot as plt


class LinearRegression:
    """
    Linear Regression model with gradient descent optimization.
    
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
    """
    
    def __init__(self, learning_rate: float = 0.01, max_iterations: int = 1000,
                 tolerance: float = 1e-6, fit_intercept: bool = True):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.fit_intercept = fit_intercept
        self.weights = None
        self.bias = None
        self.cost_history = []
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearRegression':
        """
        Fit the linear regression model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        
        Returns:
        --------
        self : LinearRegression
            Fitted model.
        """
        X = np.array(X)
        y = np.array(y).reshape(-1, 1)
        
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
            y_pred = self._predict(X)
            
            # Compute gradients
            gradients = self._compute_gradients(X, y, y_pred)
            
            # Update parameters
            self.weights -= self.learning_rate * gradients
            
            # Compute cost
            cost = self._compute_cost(y, y_pred)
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
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the linear model.
        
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
        
        # Add intercept term if specified
        if self.fit_intercept:
            X = np.column_stack([np.ones(n_samples), X])
            weights = np.concatenate([[self.bias], self.weights])
        else:
            weights = self.weights
        
        return np.dot(X, weights)
    
    def _predict(self, X: np.ndarray) -> np.ndarray:
        """Internal prediction method for training."""
        return np.dot(X, self.weights)
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute gradients for gradient descent."""
        n_samples = X.shape[0]
        error = y_pred - y
        gradients = (2 / n_samples) * np.dot(X.T, error)
        return gradients
    
    def _compute_cost(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute mean squared error cost."""
        n_samples = y.shape[0]
        return np.mean((y_pred - y) ** 2)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Return the coefficient of determination R^2 of the prediction.
        
        Parameters:
        -----------
        X : np.ndarray
            Test samples of shape (n_samples, n_features).
        y : np.ndarray
            True values of shape (n_samples,).
        
        Returns:
        --------
        score : float
            R^2 score.
        """
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """Get model parameters."""
        return {
            'weights': self.weights,
            'bias': self.bias,
            'learning_rate': self.learning_rate,
            'max_iterations': self.max_iterations
        }
    
    def plot_cost_history(self, figsize: Tuple[int, int] = (10, 6)):
        """Plot the cost history during training."""
        if not self.cost_history:
            raise ValueError("No cost history available. Model must be fitted first.")
        
        plt.figure(figsize=figsize)
        plt.plot(self.cost_history)
        plt.title('Cost History During Training')
        plt.xlabel('Iteration')
        plt.ylabel('Cost (MSE)')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_predictions(self, X: np.ndarray, y: np.ndarray, figsize: Tuple[int, int] = (10, 6)):
        """Plot true values vs predictions."""
        y_pred = self.predict(X)
        
        plt.figure(figsize=figsize)
        plt.scatter(y, y_pred, alpha=0.6)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('True Values')
        plt.ylabel('Predictions')
        plt.title('True vs Predicted Values')
        plt.grid(True, alpha=0.3)
        plt.show()


class RidgeRegression(LinearRegression):
    """
    Ridge Regression (L2 regularization) implementation.
    
    Parameters:
    -----------
    alpha : float, default=1.0
        Regularization strength.
    learning_rate : float, default=0.01
        Learning rate for gradient descent.
    max_iterations : int, default=1000
        Maximum number of iterations for gradient descent.
    tolerance : float, default=1e-6
        Tolerance for convergence.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
    """
    
    def __init__(self, alpha: float = 1.0, learning_rate: float = 0.01,
                 max_iterations: int = 1000, tolerance: float = 1e-6,
                 fit_intercept: bool = True):
        super().__init__(learning_rate, max_iterations, tolerance, fit_intercept)
        self.alpha = alpha
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute gradients with L2 regularization."""
        n_samples = X.shape[0]
        error = y_pred - y
        
        # Gradient for MSE
        gradients = (2 / n_samples) * np.dot(X.T, error)
        
        # Add L2 regularization gradient (excluding bias term)
        if self.fit_intercept:
            l2_gradients = np.zeros_like(gradients)
            l2_gradients[1:] = (2 * self.alpha / n_samples) * self.weights[1:]
            gradients += l2_gradients
        else:
            gradients += (2 * self.alpha / n_samples) * self.weights
        
        return gradients
    
    def _compute_cost(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute cost with L2 regularization."""
        n_samples = y.shape[0]
        mse = np.mean((y_pred - y) ** 2)
        
        # Add L2 regularization term
        if self.fit_intercept:
            l2_term = self.alpha * np.sum(self.weights[1:] ** 2) / n_samples
        else:
            l2_term = self.alpha * np.sum(self.weights ** 2) / n_samples
        
        return mse + l2_term


class LassoRegression(LinearRegression):
    """
    Lasso Regression (L1 regularization) implementation.
    
    Parameters:
    -----------
    alpha : float, default=1.0
        Regularization strength.
    learning_rate : float, default=0.01
        Learning rate for gradient descent.
    max_iterations : int, default=1000
        Maximum number of iterations for gradient descent.
    tolerance : float, default=1e-6
        Tolerance for convergence.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
    """
    
    def __init__(self, alpha: float = 1.0, learning_rate: float = 0.01,
                 max_iterations: int = 1000, tolerance: float = 1e-6,
                 fit_intercept: bool = True):
        super().__init__(learning_rate, max_iterations, tolerance, fit_intercept)
        self.alpha = alpha
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute gradients with L1 regularization."""
        n_samples = X.shape[0]
        error = y_pred - y
        
        # Gradient for MSE
        gradients = (2 / n_samples) * np.dot(X.T, error)
        
        # Add L1 regularization gradient (excluding bias term)
        if self.fit_intercept:
            l1_gradients = np.zeros_like(gradients)
            l1_gradients[1:] = (self.alpha / n_samples) * np.sign(self.weights[1:])
            gradients += l1_gradients
        else:
            gradients += (self.alpha / n_samples) * np.sign(self.weights)
        
        return gradients
    
    def _compute_cost(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute cost with L1 regularization."""
        n_samples = y.shape[0]
        mse = np.mean((y_pred - y) ** 2)
        
        # Add L1 regularization term
        if self.fit_intercept:
            l1_term = self.alpha * np.sum(np.abs(self.weights[1:])) / n_samples
        else:
            l1_term = self.alpha * np.sum(np.abs(self.weights)) / n_samples
        
        return mse + l1_term


if __name__ == "__main__":
    # Example usage
    print("Testing Linear Regression...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 5
    
    X = np.random.randn(n_samples, n_features)
    true_weights = np.random.randn(n_features)
    true_bias = 2.0
    y = np.dot(X, true_weights) + true_bias + np.random.normal(0, 0.1, n_samples)
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test Linear Regression
    lr = LinearRegression(learning_rate=0.01, max_iterations=1000)
    lr.fit(X_train, y_train)
    
    # Evaluate
    train_score = lr.score(X_train, y_train)
    test_score = lr.score(X_test, y_test)
    
    print(f"Linear Regression - Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
    
    # Test Ridge Regression
    ridge = RidgeRegression(alpha=1.0, learning_rate=0.01, max_iterations=1000)
    ridge.fit(X_train, y_train)
    
    ridge_train_score = ridge.score(X_train, y_train)
    ridge_test_score = ridge.score(X_test, y_test)
    
    print(f"Ridge Regression - Train R²: {ridge_train_score:.4f}, Test R²: {ridge_test_score:.4f}")
    
    # Test Lasso Regression
    lasso = LassoRegression(alpha=0.1, learning_rate=0.01, max_iterations=1000)
    lasso.fit(X_train, y_train)
    
    lasso_train_score = lasso.score(X_train, y_train)
    lasso_test_score = lasso.score(X_test, y_test)
    
    print(f"Lasso Regression - Train R²: {lasso_train_score:.4f}, Test R²: {lasso_test_score:.4f}")
    
    # Plot cost history
    lr.plot_cost_history()
    
    # Plot predictions
    lr.plot_predictions(X_test, y_test) 