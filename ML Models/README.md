# Machine Learning Models Collection

A comprehensive collection of machine learning models implemented in Python, covering various algorithms for regression, classification, clustering, and deep learning.

## Project Structure

```
ML Models/
├── models/
│   ├── regression/
│   │   ├── linear_regression.py
│   │   ├── polynomial_regression.py
│   │   ├── ridge_regression.py
│   │   ├── lasso_regression.py
│   │   └── elastic_net.py
│   ├── classification/
│   │   ├── logistic_regression.py
│   │   ├── decision_tree.py
│   │   ├── random_forest.py
│   │   ├── svm.py
│   │   ├── naive_bayes.py
│   │   └── knn.py
│   ├── clustering/
│   │   ├── kmeans.py
│   │   ├── hierarchical_clustering.py
│   │   └── dbscan.py
│   ├── ensemble/
│   │   ├── gradient_boosting.py
│   │   ├── xgboost_model.py
│   │   └── voting_classifier.py
│   └── neural_networks/
│       ├── mlp.py
│       ├── cnn.py
│       └── lstm.py
├── utils/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── evaluation.py
│   └── visualization.py
├── examples/
│   ├── regression_example.py
│   ├── classification_example.py
│   ├── clustering_example.py
│   └── neural_network_example.py
├── notebooks/
│   ├── 01_linear_regression.ipynb
│   ├── 02_classification_models.ipynb
│   ├── 03_clustering_analysis.ipynb
│   └── 04_neural_networks.ipynb
├── data/
│   └── sample_datasets/
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ML-Models
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run the example scripts to see the models in action:

```bash
python examples/regression_example.py
python examples/classification_example.py
python examples/clustering_example.py
python examples/neural_network_example.py
```

### Jupyter Notebooks

Launch Jupyter to explore interactive examples:

```bash
jupyter notebook notebooks/
```

## Models Included

### Regression Models
- **Linear Regression**: Basic linear regression with gradient descent
- **Polynomial Regression**: Non-linear regression using polynomial features
- **Ridge Regression**: Linear regression with L2 regularization
- **Lasso Regression**: Linear regression with L1 regularization
- **Elastic Net**: Linear regression with both L1 and L2 regularization

### Classification Models
- **Logistic Regression**: Binary and multiclass classification
- **Decision Tree**: Tree-based classification and regression
- **Random Forest**: Ensemble of decision trees
- **Support Vector Machine**: SVM for classification
- **Naive Bayes**: Probabilistic classifier
- **K-Nearest Neighbors**: Instance-based learning

### Clustering Models
- **K-Means**: Partition-based clustering
- **Hierarchical Clustering**: Tree-based clustering
- **DBSCAN**: Density-based clustering

### Ensemble Methods
- **Gradient Boosting**: Sequential ensemble learning
- **XGBoost**: Optimized gradient boosting
- **Voting Classifier**: Combination of multiple classifiers

### Neural Networks
- **Multi-Layer Perceptron**: Feedforward neural network
- **Convolutional Neural Network**: CNN for image processing
- **Long Short-Term Memory**: LSTM for sequential data

## Features

- **Modular Design**: Each model is implemented as a separate class
- **Consistent Interface**: All models follow the same API (fit, predict, evaluate)
- **Comprehensive Evaluation**: Built-in metrics and visualization tools
- **Easy to Extend**: Simple to add new models or modify existing ones
- **Documentation**: Detailed docstrings and examples for each model

## Contributing

Feel free to contribute by:
- Adding new models
- Improving existing implementations
- Adding more examples and use cases
- Enhancing documentation

## License

This project is open source and available under the MIT License. 