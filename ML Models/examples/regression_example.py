"""
Comprehensive example demonstrating all regression models in the ML project.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import DataLoader
from utils.preprocessing import DataPreprocessor
from utils.evaluation import ModelEvaluator
from utils.visualization import DataVisualizer
from models.regression.linear_regression import LinearRegression, RidgeRegression, LassoRegression
from models.regression.polynomial_regression import PolynomialRegression, ElasticNetRegression


def main():
    """Run comprehensive regression example."""
    print("Running Regression Models Example...")
    print("=" * 60)
    print("REGRESSION MODELS DEMONSTRATION")
    print("=" * 60)
    
    # 1. Load and prepare data
    print("\n1. Loading and preparing data...")
    X, y = DataLoader.generate_regression_data(
        n_samples=1000, 
        n_features=10, 
        noise=0.1,
        random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    
    # 2. Data visualization
    print("\n2. Data visualization...")
    visualizer = DataVisualizer()
    
    # Plot first few features
    feature_names = [f'Feature_{i+1}' for i in range(min(5, X_train.shape[1]))]
    # visualizer.plot_data_distribution(X_train[:, :5], feature_names)
    # visualizer.plot_correlation_matrix(X_train[:, :5], feature_names)
    
    # 3. Test different regression models
    print("\n3. Testing regression models...")
    
    models = {
        'Linear Regression': LinearRegression(learning_rate=0.01, max_iterations=1000),
        'Ridge Regression': RidgeRegression(alpha=1.0, learning_rate=0.01, max_iterations=1000),
        'Lasso Regression': LassoRegression(alpha=0.1, learning_rate=0.01, max_iterations=1000),
        'Elastic Net': ElasticNetRegression(alpha=0.1, l1_ratio=0.5, learning_rate=0.01, max_iterations=1000)
    }
    
    evaluator = ModelEvaluator()
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        try:
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            
            # Evaluate
            train_metrics = evaluator.evaluate_regression(y_train, y_pred_train, f"{name} - Training")
            test_metrics = evaluator.evaluate_regression(y_test, y_pred_test, f"{name} - Test")
            
            results[name] = {
                'model': model,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'y_pred_test': y_pred_test
            }
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            continue
    
    # 4. Test Polynomial Regression with different degrees
    print("\n4. Testing Polynomial Regression...")
    
    # Use a subset of features for polynomial regression to avoid overfitting
    X_poly = X_train[:, :3]  # Use only first 3 features
    X_poly_test = X_test[:, :3]
    
    for degree in [1, 2, 3]:  # Limit to degree 3 to avoid numerical issues
        print(f"\nPolynomial Regression (degree {degree})...")
        
        try:
            poly_model = PolynomialRegression(degree=degree)
            poly_model.fit(X_poly, y_train)
            
            y_pred_poly = poly_model.predict(X_poly_test)
            
            # Check for NaN or infinite values
            if np.any(np.isnan(y_pred_poly)) or np.any(np.isinf(y_pred_poly)):
                print(f"Warning: Polynomial degree {degree} produced invalid predictions (NaN/Inf)")
                continue
                
            metrics = evaluator.evaluate_regression(y_test, y_pred_poly, f"Polynomial_{degree}")
            
        except Exception as e:
            print(f"Error with polynomial degree {degree}: {e}")
            continue
    
    # 5. Model comparison
    print("\n5. Model comparison...")
    
    if results:
        print("\nModel Performance Comparison (Test Set):")
        print("-" * 80)
        print(f"{'Model':<20} {'R²':<10} {'RMSE':<10} {'MAE':<10}")
        print("-" * 80)
        
        for name, result in results.items():
            metrics = result['test_metrics']
            print(f"{name:<20} {metrics['r2']:<10.4f} {metrics['rmse']:<10.4f} {metrics['mae']:<10.4f}")
    
    # 6. Feature importance (for linear models)
    print("\n6. Feature importance analysis...")
    
    for name, result in results.items():
        model = result['model']
        if hasattr(model, 'weights') and model.weights is not None:
            print(f"\n{name} Feature Importance:")
            for i, weight in enumerate(model.weights[1:]):  # Skip bias term
                print(f"  Feature {i+1}: {weight:.4f}")
    
    # 7. Cross-validation
    print("\n7. Cross-validation...")
    
    from sklearn.model_selection import cross_val_score
    from sklearn.linear_model import LinearRegression as SklearnLR
    
    # Use sklearn's implementation for comparison
    sklearn_lr = SklearnLR()
    cv_scores = cross_val_score(sklearn_lr, X_train, y_train, cv=5, scoring='r2')
    print(f"Cross-validation R² scores: {cv_scores}")
    print(f"Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n" + "=" * 60)
    print("REGRESSION DEMONSTRATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error running regression example: {e}")
        import traceback
        traceback.print_exc() 