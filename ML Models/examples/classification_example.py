"""
Comprehensive example demonstrating all classification models in the ML project.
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
from models.classification.logistic_regression import LogisticRegression
from models.classification.decision_tree import DecisionTreeClassifier
from models.classification.random_forest import RandomForestClassifier


def main():
    """Run comprehensive classification example."""
    print("Running Classification Models Example...")
    print("=" * 60)
    print("CLASSIFICATION MODELS DEMONSTRATION")
    print("=" * 60)
    
    # 1. Load and prepare data
    print("\n1. Loading and preparing data...")
    X, y = DataLoader.generate_classification_data(
        n_samples=1000, 
        n_features=20, 
        n_informative=10,
        n_redundant=5,
        n_classes=3,
        random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = DataLoader.split_data(X, y, test_size=0.2, random_state=42)
    print(f"Training set size: {X_train.shape}")
    print(f"Test set size: {X_test.shape}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # 2. Data visualization
    print("\n2. Data visualization...")
    visualizer = DataVisualizer()
    
    # Plot first few features
    feature_names = [f'Feature_{i+1}' for i in range(min(5, X_train.shape[1]))]
    # visualizer.plot_data_distribution(X_train[:, :5], feature_names)
    # visualizer.plot_target_distribution(y_train, "Target Distribution")
    
    # 3. Test different classification models
    print("\n3. Testing classification models...")
    
    models = {
        'Logistic Regression': LogisticRegression(learning_rate=0.1, max_iterations=1000),
        'Decision Tree': DecisionTreeClassifier(max_depth=5),
        'Random Forest': RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)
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
            
            # Get probabilities if available
            y_prob_train = None
            y_prob_test = None
            if hasattr(model, 'predict_proba'):
                try:
                    y_prob_train = model.predict_proba(X_train)
                    y_prob_test = model.predict_proba(X_test)
                except:
                    pass
            
            # Evaluate
            train_metrics = evaluator.evaluate_classification(y_train, y_pred_train, y_prob_train, f"{name} - Training")
            test_metrics = evaluator.evaluate_classification(y_test, y_pred_test, y_prob_test, f"{name} - Test")
            
            results[name] = {
                'model': model,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'y_pred_test': y_pred_test,
                'y_prob_test': y_prob_test
            }
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            continue
    
    # 4. Binary classification example
    print("\n4. Binary classification example...")
    
    # Create binary classification data
    X_binary, y_binary = DataLoader.generate_classification_data(
        n_samples=500, 
        n_features=10, 
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    X_train_binary, X_test_binary, y_train_binary, y_test_binary = DataLoader.split_data(
        X_binary, y_binary, test_size=0.2, random_state=42
    )
    
    # Train binary classifier
    binary_model = LogisticRegression(learning_rate=0.1, max_iterations=1000)
    binary_model.fit(X_train_binary, y_train_binary)
    
    y_pred_binary = binary_model.predict(X_test_binary)
    y_prob_binary = binary_model.predict_proba(X_test_binary)
    
    # For binary classification, use only the positive class probability
    if y_prob_binary is not None and y_prob_binary.shape[1] == 2:
        y_prob_binary = y_prob_binary[:, 1]  # Use positive class probability
    
    binary_metrics = evaluator.evaluate_classification(
        y_test_binary, y_pred_binary, y_prob_binary, "Binary_Classification"
    )
    
    # 5. Model comparison
    print("\n5. Model comparison...")
    
    if results:
        print("\nModel Performance Comparison (Test Set):")
        print("-" * 80)
        print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
        print("-" * 80)
        
        for name, result in results.items():
            metrics = result['test_metrics']
            print(f"{name:<20} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} {metrics['recall']:<10.4f} {metrics['f1']:<10.4f}")
    
    # 6. Feature importance
    print("\n6. Feature importance analysis...")
    
    for name, result in results.items():
        model = result['model']
        if hasattr(model, 'feature_importances_'):
            print(f"\n{name} Feature Importance (Top 5):")
            importances = model.feature_importances_
            top_indices = np.argsort(importances)[-5:][::-1]
            for i, idx in enumerate(top_indices):
                print(f"  Feature {idx+1}: {importances[idx]:.4f}")
    
    # 7. Decision boundary visualization (for 2D data)
    print("\n7. Decision boundary visualization...")
    
    # Create 2D data for visualization
    X_2d, y_2d = DataLoader.generate_classification_data(
        n_samples=300, 
        n_features=2, 
        n_informative=2,
        n_redundant=0,
        n_classes=2,
        random_state=42
    )
    
    try:
        # Train a simple classifier on 2D data
        model_2d = LogisticRegression(learning_rate=0.1, max_iterations=1000)
        model_2d.fit(X_2d, y_2d)
        
        # Plot decision boundary
        # visualizer.plot_decision_boundary(model_2d, X_2d, y_2d, "Logistic Regression Decision Boundary")
        print("Decision boundary plot would be shown here (commented out for automation)")
        
    except Exception as e:
        print(f"Could not plot decision boundary: {e}")
    
    # 8. Cross-validation
    print("\n8. Cross-validation...")
    
    from sklearn.model_selection import cross_val_score
    from sklearn.linear_model import LogisticRegression as SklearnLR
    
    # Use sklearn's implementation for comparison
    sklearn_lr = SklearnLR(random_state=42, max_iter=1000)
    cv_scores = cross_val_score(sklearn_lr, X_train, y_train, cv=5, scoring='accuracy')
    print(f"Cross-validation accuracy scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n" + "=" * 60)
    print("CLASSIFICATION DEMONSTRATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error running classification example: {e}")
        import traceback
        traceback.print_exc() 