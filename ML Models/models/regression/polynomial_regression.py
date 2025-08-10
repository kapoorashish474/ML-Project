"""
Polynomial Regression implementation.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from .linear_regression import LinearRegression


class PolynomialRegression:
    """
    Polynomial Regression model.
    
    Parameters:
    -----------
    degree : int, default=2
        Degree of the polynomial features.
    learning_rate : float, default=0.01
        Learning rate for gradient descent.
    max_iterations : int, default=1000
        Maximum number of iterations for gradient descent.
    tolerance : float, default=1e-6
        Tolerance for convergence.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
    """
    
    def __init__(self, degree: int = 2, learning_rate: float = 0.01,
                 max_iterations: int = 1000, tolerance: float = 1e-6,
                 fit_intercept: bool = True):
        self.degree = degree
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.fit_intercept = fit_intercept
        self.poly_features = None
        self.linear_model = None
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'PolynomialRegression':
        """
        Fit the polynomial regression model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        y : np.ndarray
            Target values of shape (n_samples,).
        
        Returns:
        --------
        self : PolynomialRegression
            Fitted model.
        """
        X = np.array(X)
        y = np.array(y)
        
        # Create polynomial features
        self.poly_features = PolynomialFeatures(degree=self.degree, include_bias=self.fit_intercept)
        X_poly = self.poly_features.fit_transform(X)
        
        # Fit linear model on polynomial features
        self.linear_model = LinearRegression(
            learning_rate=self.learning_rate,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            fit_intercept=False  # Already included in polynomial features
        )
        self.linear_model.fit(X_poly, y)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the polynomial model.
        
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
        X_poly = self.poly_features.transform(X)
        return self.linear_model.predict(X_poly)
    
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
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'degree': self.degree,
            'learning_rate': self.learning_rate,
            'max_iterations': self.max_iterations,
            'tolerance': self.tolerance,
            'fit_intercept': self.fit_intercept
        }
    
    def plot_cost_history(self, figsize: Tuple[int, int] = (10, 6)):
        """Plot the cost history during training."""
        if self.linear_model is None:
            raise ValueError("Model must be fitted first.")
        self.linear_model.plot_cost_history(figsize)
    
    def plot_predictions(self, X: np.ndarray, y: np.ndarray, figsize: Tuple[int, int] = (10, 6)):
        """Plot true values vs predictions."""
        y_pred = self.predict(X)
        
        plt.figure(figsize=figsize)
        plt.scatter(y, y_pred, alpha=0.6)
        plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
        plt.xlabel('True Values')
        plt.ylabel('Predictions')
        plt.title(f'True vs Predicted Values (Polynomial Degree {self.degree})')
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_polynomial_curve(self, X: np.ndarray, y: np.ndarray, 
                            figsize: Tuple[int, int] = (10, 6)):
        """Plot the polynomial curve for 1D data."""
        if X.shape[1] != 1:
            raise ValueError("This plot is only available for 1D data.")
        
        y_pred = self.predict(X)
        
        # Sort for smooth curve
        sort_idx = np.argsort(X.flatten())
        X_sorted = X[sort_idx]
        y_sorted = y[sort_idx]
        y_pred_sorted = y_pred[sort_idx]
        
        plt.figure(figsize=figsize)
        plt.scatter(X_sorted, y_sorted, alpha=0.6, label='Data points')
        plt.plot(X_sorted, y_pred_sorted, 'r-', lw=2, label=f'Polynomial (degree {self.degree})')
        plt.xlabel('X')
        plt.ylabel('y')
        plt.title(f'Polynomial Regression (Degree {self.degree})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()


class ElasticNetRegression(LinearRegression):
    """
    Elastic Net Regression (L1 + L2 regularization) implementation.
    
    Parameters:
    -----------
    alpha : float, default=1.0
        Regularization strength.
    l1_ratio : float, default=0.5
        Mixing parameter for L1 and L2 regularization.
        l1_ratio=1 corresponds to Lasso, l1_ratio=0 corresponds to Ridge.
    learning_rate : float, default=0.01
        Learning rate for gradient descent.
    max_iterations : int, default=1000
        Maximum number of iterations for gradient descent.
    tolerance : float, default=1e-6
        Tolerance for convergence.
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model.
    """
    
    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 learning_rate: float = 0.01, max_iterations: int = 1000,
                 tolerance: float = 1e-6, fit_intercept: bool = True):
        super().__init__(learning_rate, max_iterations, tolerance, fit_intercept)
        self.alpha = alpha
        self.l1_ratio = l1_ratio
    
    def _compute_gradients(self, X: np.ndarray, y: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
        """Compute gradients with Elastic Net regularization."""
        n_samples = X.shape[0]
        error = y_pred - y
        
        # Gradient for MSE
        gradients = (2 / n_samples) * np.dot(X.T, error)
        
        # Add Elastic Net regularization gradient (excluding bias term)
        if self.fit_intercept:
            l1_gradients = np.zeros_like(gradients)
            l2_gradients = np.zeros_like(gradients)
            
            l1_gradients[1:] = (self.alpha * self.l1_ratio / n_samples) * np.sign(self.weights[1:])
            l2_gradients[1:] = (2 * self.alpha * (1 - self.l1_ratio) / n_samples) * self.weights[1:]
            
            gradients += l1_gradients + l2_gradients
        else:
            l1_gradients = (self.alpha * self.l1_ratio / n_samples) * np.sign(self.weights)
            l2_gradients = (2 * self.alpha * (1 - self.l1_ratio) / n_samples) * self.weights
            
            gradients += l1_gradients + l2_gradients
        
        return gradients
    
    def _compute_cost(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """Compute cost with Elastic Net regularization."""
        n_samples = y.shape[0]
        mse = np.mean((y_pred - y) ** 2)
        
        # Add Elastic Net regularization term
        if self.fit_intercept:
            l1_term = self.alpha * self.l1_ratio * np.sum(np.abs(self.weights[1:])) / n_samples
            l2_term = self.alpha * (1 - self.l1_ratio) * np.sum(self.weights[1:] ** 2) / n_samples
        else:
            l1_term = self.alpha * self.l1_ratio * np.sum(np.abs(self.weights)) / n_samples
            l2_term = self.alpha * (1 - self.l1_ratio) * np.sum(self.weights ** 2) / n_samples
        
        return mse + l1_term + l2_term


if __name__ == "__main__":
    # Example usage
    print("Testing Polynomial Regression...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 100
    
    # Create non-linear data
    X = np.linspace(-3, 3, n_samples).reshape(-1, 1)
    y = 2 * X**3 - 5 * X**2 + 3 * X + 10 + np.random.normal(0, 2, (n_samples, 1))
    y = y.flatten()
    
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test different polynomial degrees
    degrees = [1, 2, 3, 4, 5]
    scores = []
    
    for degree in degrees:
        poly_reg = PolynomialRegression(degree=degree, learning_rate=0.01, max_iterations=1000)
        poly_reg.fit(X_train, y_train)
        
        train_score = poly_reg.score(X_train, y_train)
        test_score = poly_reg.score(X_test, y_test)
        scores.append((train_score, test_score))
        
        print(f"Polynomial (degree {degree}) - Train R²: {train_score:.4f}, Test R²: {test_score:.4f}")
    
    # Plot polynomial curves
    poly_reg = PolynomialRegression(degree=3, learning_rate=0.01, max_iterations=1000)
    poly_reg.fit(X_train, y_train)
    poly_reg.plot_polynomial_curve(X, y)
    
    # Test Elastic Net
    print("\nTesting Elastic Net Regression...")
    
    # Generate sample data for Elastic Net
    X_elastic = np.random.randn(1000, 10)
    true_weights = np.random.randn(10)
    true_bias = 2.0
    y_elastic = np.dot(X_elastic, true_weights) + true_bias + np.random.normal(0, 0.1, 1000)
    
    X_train_elastic, X_test_elastic, y_train_elastic, y_test_elastic = train_test_split(
        X_elastic, y_elastic, test_size=0.2, random_state=42
    )
    
    elastic_net = ElasticNetRegression(alpha=0.1, l1_ratio=0.5, learning_rate=0.01, max_iterations=1000)
    elastic_net.fit(X_train_elastic, y_train_elastic)
    
    elastic_train_score = elastic_net.score(X_train_elastic, y_train_elastic)
    elastic_test_score = elastic_net.score(X_test_elastic, y_test_elastic)
    
    print(f"Elastic Net - Train R²: {elastic_train_score:.4f}, Test R²: {elastic_test_score:.4f}") 