"""
Main script for the Machine Learning Models Collection.
This script provides a command-line interface to run different examples and demonstrations.
"""

import argparse
import sys
import os
import subprocess
from pathlib import Path


def run_regression_example():
    """Run the regression models example."""
    print("Running Regression Models Example...")
    try:
        subprocess.run([sys.executable, "examples/regression_example.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running regression example: {e}")
    except FileNotFoundError:
        print("Error: examples/regression_example.py not found")


def run_classification_example():
    """Run the classification models example."""
    print("Running Classification Models Example...")
    try:
        subprocess.run([sys.executable, "examples/classification_example.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running classification example: {e}")
    except FileNotFoundError:
        print("Error: examples/classification_example.py not found")


def run_clustering_example():
    """Run the clustering models example."""
    print("Running Clustering Models Example...")
    try:
        subprocess.run([sys.executable, "examples/clustering_example.py"], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running clustering example: {e}")
    except FileNotFoundError:
        print("Error: examples/clustering_example.py not found")


def run_all_examples():
    """Run all examples."""
    print("Running All Examples...")
    run_regression_example()
    print("\n" + "="*60 + "\n")
    run_classification_example()
    print("\n" + "="*60 + "\n")
    run_clustering_example()


def test_individual_models():
    """Test individual model implementations."""
    print("Testing Individual Model Implementations...")
    
    # Test regression models
    print("\n1. Testing Regression Models...")
    try:
        from models.regression.linear_regression import LinearRegression, RidgeRegression, LassoRegression
        from models.regression.polynomial_regression import PolynomialRegression
        
        # Test linear regression
        print("Testing Linear Regression...")
        lr = LinearRegression(learning_rate=0.01, max_iterations=100)
        # Add test code here
        
        print("Testing Ridge Regression...")
        ridge = RidgeRegression(alpha=1.0, learning_rate=0.01, max_iterations=100)
        # Add test code here
        
        print("Testing Lasso Regression...")
        lasso = LassoRegression(alpha=0.1, learning_rate=0.01, max_iterations=100)
        # Add test code here
        
        print("Testing Polynomial Regression...")
        poly = PolynomialRegression(degree=2, learning_rate=0.01, max_iterations=100)
        # Add test code here
        
    except ImportError as e:
        print(f"Error importing regression models: {e}")
    
    # Test classification models
    print("\n2. Testing Classification Models...")
    try:
        from models.classification.logistic_regression import LogisticRegression
        from models.classification.decision_tree import DecisionTreeClassifier
        
        print("Testing Logistic Regression...")
        lr_clf = LogisticRegression(learning_rate=0.1, max_iterations=100)
        # Add test code here
        
        print("Testing Decision Tree...")
        dt = DecisionTreeClassifier(max_depth=3)
        # Add test code here
        
    except ImportError as e:
        print(f"Error importing classification models: {e}")
    
    # Test clustering models
    print("\n3. Testing Clustering Models...")
    try:
        from models.clustering.kmeans import KMeans
        
        print("Testing K-Means...")
        kmeans = KMeans(n_clusters=3, random_state=42)
        # Add test code here
        
    except ImportError as e:
        print(f"Error importing clustering models: {e}")


def show_project_info():
    """Show project information and structure."""
    print("=" * 60)
    print("MACHINE LEARNING MODELS COLLECTION")
    print("=" * 60)
    print("\nProject Structure:")
    print("├── models/")
    print("│   ├── regression/")
    print("│   │   ├── linear_regression.py")
    print("│   │   └── polynomial_regression.py")
    print("│   ├── classification/")
    print("│   │   ├── logistic_regression.py")
    print("│   │   └── decision_tree.py")
    print("│   └── clustering/")
    print("│       └── kmeans.py")
    print("├── utils/")
    print("│   ├── data_loader.py")
    print("│   ├── preprocessing.py")
    print("│   ├── evaluation.py")
    print("│   └── visualization.py")
    print("├── examples/")
    print("│   ├── regression_example.py")
    print("│   ├── classification_example.py")
    print("│   └── clustering_example.py")
    print("├── notebooks/")
    print("├── data/")
    print("├── requirements.txt")
    print("├── README.md")
    print("└── main.py")
    
    print("\nAvailable Models:")
    print("Regression:")
    print("  - Linear Regression")
    print("  - Ridge Regression (L2)")
    print("  - Lasso Regression (L1)")
    print("  - Elastic Net (L1 + L2)")
    print("  - Polynomial Regression")
    
    print("\nClassification:")
    print("  - Logistic Regression")
    print("  - Decision Tree")
    print("  - Random Forest (planned)")
    print("  - Support Vector Machine (planned)")
    print("  - Naive Bayes (planned)")
    
    print("\nClustering:")
    print("  - K-Means")
    print("  - Hierarchical Clustering (planned)")
    print("  - DBSCAN (planned)")
    
    print("\nNeural Networks (planned):")
    print("  - Multi-Layer Perceptron")
    print("  - Convolutional Neural Network")
    print("  - Recurrent Neural Network")
    
    print("\nUsage:")
    print("  python main.py --regression     # Run regression examples")
    print("  python main.py --classification # Run classification examples")
    print("  python main.py --clustering     # Run clustering examples")
    print("  python main.py --all            # Run all examples")
    print("  python main.py --test           # Test individual models")
    print("  python main.py --info           # Show this information")


def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")
    
    required_packages = [
        'numpy', 'pandas', 'scikit-learn', 'matplotlib', 
        'seaborn', 'plotly', 'jupyter'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\nMissing packages: {', '.join(missing_packages)}")
        print("Install them using: pip install -r requirements.txt")
        return False
    else:
        print("\nAll dependencies are installed!")
        return True


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Machine Learning Models Collection")
    parser.add_argument('--regression', action='store_true', help='Run regression examples')
    parser.add_argument('--classification', action='store_true', help='Run classification examples')
    parser.add_argument('--clustering', action='store_true', help='Run clustering examples')
    parser.add_argument('--all', action='store_true', help='Run all examples')
    parser.add_argument('--test', action='store_true', help='Test individual models')
    parser.add_argument('--info', action='store_true', help='Show project information')
    parser.add_argument('--check-deps', action='store_true', help='Check dependencies')
    
    args = parser.parse_args()
    
    if args.info:
        show_project_info()
    elif args.check_deps:
        check_dependencies()
    elif args.regression:
        run_regression_example()
    elif args.classification:
        run_classification_example()
    elif args.clustering:
        run_clustering_example()
    elif args.all:
        run_all_examples()
    elif args.test:
        test_individual_models()
    else:
        # Default: show info and run all examples
        show_project_info()
        print("\n" + "="*60)
        print("Running all examples...")
        print("="*60)
        run_all_examples()


if __name__ == "__main__":
    main() 