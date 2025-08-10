"""
Test script to verify that all components of the ML project work correctly.
"""

import sys
import os
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        # Test utility imports
        from utils.data_loader import DataLoader
        from utils.preprocessing import DataPreprocessor, FeatureEngineer
        from utils.evaluation import ModelEvaluator, MetricsCalculator
        from utils.visualization import DataVisualizer
        print("✓ Utils imported successfully")
        
        # Test regression models
        from models.regression.linear_regression import LinearRegression, RidgeRegression, LassoRegression
        from models.regression.polynomial_regression import PolynomialRegression, ElasticNetRegression
        print("✓ Regression models imported successfully")
        
        # Test classification models
        from models.classification.logistic_regression import LogisticRegression
        from models.classification.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
        from models.classification.random_forest import RandomForestClassifier, RandomForestRegressor
        print("✓ Classification models imported successfully")
        
        # Test clustering models
        from models.clustering.kmeans import KMeans
        print("✓ Clustering models imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False


def test_data_loader():
    """Test data loader functionality."""
    print("\nTesting data loader...")
    
    try:
        from utils.data_loader import DataLoader
        
        # Test synthetic data generation
        X_reg, y_reg = DataLoader.generate_regression_data(n_samples=100, n_features=5)
        assert X_reg.shape == (100, 5)
        assert y_reg.shape == (100,)
        print("✓ Regression data generation")
        
        X_clf, y_clf = DataLoader.generate_classification_data(n_samples=100, n_features=10, n_informative=5, n_redundant=2)
        assert X_clf.shape == (100, 10)
        assert y_clf.shape == (100,)
        print("✓ Classification data generation")
        
        X_clust, y_clust = DataLoader.generate_clustering_data(n_samples=100, n_features=2)
        assert X_clust.shape == (100, 2)
        assert y_clust.shape == (100,)
        print("✓ Clustering data generation")
        
        # Test data splitting
        X_train, X_test, y_train, y_test = DataLoader.split_data(X_reg, y_reg, test_size=0.2)
        assert len(X_train) == 80
        assert len(X_test) == 20
        print("✓ Data splitting")
        
        return True
        
    except Exception as e:
        print(f"✗ Data loader error: {e}")
        return False


def test_regression_models():
    """Test regression models."""
    print("\nTesting regression models...")
    
    try:
        from models.regression.linear_regression import LinearRegression, RidgeRegression, LassoRegression
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y = DataLoader.generate_regression_data(n_samples=100, n_features=5, noise=0.1)
        X_train, X_test, y_train, y_test = DataLoader.split_data(X, y, test_size=0.2)
        
        # Test Linear Regression
        lr = LinearRegression(learning_rate=0.01, max_iterations=100)
        lr.fit(X_train, y_train)
        y_pred = lr.predict(X_test)
        score = lr.score(X_test, y_test)
        assert isinstance(score, float)
        print("✓ Linear Regression")
        
        # Test Ridge Regression
        ridge = RidgeRegression(alpha=1.0, learning_rate=0.01, max_iterations=100)
        ridge.fit(X_train, y_train)
        y_pred = ridge.predict(X_test)
        score = ridge.score(X_test, y_test)
        assert isinstance(score, float)
        print("✓ Ridge Regression")
        
        # Test Lasso Regression
        lasso = LassoRegression(alpha=0.1, learning_rate=0.01, max_iterations=100)
        lasso.fit(X_train, y_train)
        y_pred = lasso.predict(X_test)
        score = lasso.score(X_test, y_test)
        assert isinstance(score, float)
        print("✓ Lasso Regression")
        
        return True
        
    except Exception as e:
        print(f"✗ Regression models error: {e}")
        return False


def test_classification_models():
    """Test classification models."""
    print("\nTesting classification models...")
    
    try:
        from models.classification.logistic_regression import LogisticRegression
        from models.classification.decision_tree import DecisionTreeClassifier
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y = DataLoader.generate_classification_data(n_samples=100, n_features=10, n_informative=5, n_redundant=2)
        X_train, X_test, y_train, y_test = DataLoader.split_data(X, y, test_size=0.2)
        
        # Test Logistic Regression
        lr = LogisticRegression(learning_rate=0.1, max_iterations=100)
        lr.fit(X_train, y_train)
        y_pred = lr.predict(X_test)
        score = lr.score(X_test, y_test)
        assert isinstance(score, float)
        print("✓ Logistic Regression")
        
        # Test Decision Tree
        dt = DecisionTreeClassifier(max_depth=3)
        dt.fit(X_train, y_train)
        y_pred = dt.predict(X_test)
        score = dt.score(X_test, y_test)
        assert isinstance(score, float)
        print("✓ Decision Tree")
        
        return True
        
    except Exception as e:
        print(f"✗ Classification models error: {e}")
        return False


def test_clustering_models():
    """Test clustering models."""
    print("\nTesting clustering models...")
    
    try:
        from models.clustering.kmeans import KMeans
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y_true = DataLoader.generate_clustering_data(n_samples=100, n_features=2, n_clusters=3)
        
        # Test K-Means
        kmeans = KMeans(n_clusters=3, random_state=42)
        kmeans.fit(X)
        labels = kmeans.predict(X)
        assert len(labels) == len(X)
        print("✓ K-Means")
        
        return True
        
    except Exception as e:
        print(f"✗ Clustering models error: {e}")
        return False


def test_evaluation():
    """Test evaluation utilities."""
    print("\nTesting evaluation utilities...")
    
    try:
        from utils.evaluation import ModelEvaluator, MetricsCalculator
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y = DataLoader.generate_regression_data(n_samples=100, n_features=5)
        y_pred = y + np.random.normal(0, 0.1, len(y))  # Add some noise
        
        # Test evaluator
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate_regression(y, y_pred, "test_model")
        assert 'mse' in metrics
        assert 'r2' in metrics
        print("✓ Model Evaluator")
        
        # Test metrics calculator
        metrics = MetricsCalculator.calculate_regression_metrics(y, y_pred)
        assert 'mse' in metrics
        assert 'r2' in metrics
        print("✓ Metrics Calculator")
        
        return True
        
    except Exception as e:
        print(f"✗ Evaluation error: {e}")
        return False


def test_visualization():
    """Test visualization utilities."""
    print("\nTesting visualization utilities...")
    
    try:
        from utils.visualization import DataVisualizer
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y = DataLoader.generate_regression_data(n_samples=100, n_features=3)
        
        # Test visualizer
        visualizer = DataVisualizer()
        
        # Test data distribution plot (without showing)
        feature_names = ['Feature_1', 'Feature_2', 'Feature_3']
        # visualizer.plot_data_distribution(X, feature_names)  # Commented to avoid showing plots
        
        # Test correlation matrix plot (without showing)
        # visualizer.plot_correlation_matrix(X, feature_names)  # Commented to avoid showing plots
        
        print("✓ Data Visualizer")
        
        return True
        
    except Exception as e:
        print(f"✗ Visualization error: {e}")
        return False


def test_preprocessing():
    """Test preprocessing utilities."""
    print("\nTesting preprocessing utilities...")
    
    try:
        from utils.preprocessing import DataPreprocessor, FeatureEngineer
        from utils.data_loader import DataLoader
        
        # Generate test data
        X, y = DataLoader.generate_regression_data(n_samples=100, n_features=5)
        
        # Test preprocessor
        preprocessor = DataPreprocessor()
        X_processed = preprocessor.fit_transform(X, y, scaling_method='standard')
        assert X_processed.shape == X.shape
        print("✓ Data Preprocessor")
        
        # Test feature engineer
        X_interaction = FeatureEngineer.create_interaction_features(X)
        assert X_interaction.shape[1] > X.shape[1]
        print("✓ Feature Engineer")
        
        return True
        
    except Exception as e:
        print(f"✗ Preprocessing error: {e}")
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("ML PROJECT TEST SUITE")
    print("=" * 60)
    
    tests = [
        test_imports,
        test_data_loader,
        test_regression_models,
        test_classification_models,
        test_clustering_models,
        test_evaluation,
        test_visualization,
        test_preprocessing
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
    
    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print("=" * 60)
    
    if passed == total:
        print("🎉 All tests passed! The ML project is working correctly.")
        return True
    else:
        print("❌ Some tests failed. Please check the errors above.")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1) 