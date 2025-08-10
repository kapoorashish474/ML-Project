"""
Comprehensive example demonstrating clustering models.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add parent directory to path to import models
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.clustering.kmeans import KMeans, find_optimal_k
from utils.data_loader import DataLoader
from utils.evaluation import ModelEvaluator, print_evaluation_report
from utils.visualization import DataVisualizer


def main():
    """Main function to demonstrate clustering models."""
    print("=" * 60)
    print("CLUSTERING MODELS DEMONSTRATION")
    print("=" * 60)
    
    # Load and prepare data
    print("\n1. Loading and preparing data...")
    
    # Generate synthetic clustering data
    X, y_true = DataLoader.generate_clustering_data(
        n_samples=1000, n_features=2, n_clusters=4, cluster_std=1.0
    )
    
    print(f"Dataset size: {X.shape}")
    print(f"True number of clusters: {len(np.unique(y_true))}")
    print(f"True cluster distribution: {np.bincount(y_true)}")
    
    # Data visualization
    print("\n2. Data visualization...")
    visualizer = DataVisualizer()
    
    # Plot data distribution
    feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
    visualizer.plot_data_distribution(X, feature_names)
    visualizer.plot_correlation_matrix(X, feature_names)
    
    # Plot true clusters
    plt.figure(figsize=(10, 8))
    for i in range(len(np.unique(y_true))):
        cluster_points = X[y_true == i]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                   label=f'True Cluster {i}', alpha=0.7)
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title('True Clusters')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Test K-Means clustering
    print("\n3. Testing K-Means clustering...")
    
    # Test with known number of clusters
    kmeans_known = KMeans(n_clusters=4, random_state=42)
    kmeans_known.fit(X)
    
    labels_known = kmeans_known.predict(X)
    
    # Evaluate clustering
    clustering_metrics = evaluator.evaluate_clustering(X, labels_known, "KMeans_Known")
    print_evaluation_report(clustering_metrics, "K-Means (k=4)")
    
    # Plot clustering results
    kmeans_known.plot_clusters(X)
    
    # Find optimal number of clusters
    print("\n4. Finding optimal number of clusters...")
    
    optimal_k, best_score = find_optimal_k(X, k_range=range(2, 11), random_state=42)
    print(f"Optimal number of clusters: {optimal_k}")
    print(f"Best silhouette score: {best_score:.4f}")
    
    # Plot elbow method
    kmeans_known.plot_elbow_method(X, k_range=range(1, 11))
    
    # Test with optimal k
    kmeans_optimal = KMeans(n_clusters=optimal_k, random_state=42)
    kmeans_optimal.fit(X)
    
    labels_optimal = kmeans_optimal.predict(X)
    optimal_metrics = evaluator.evaluate_clustering(X, labels_optimal, "KMeans_Optimal")
    print_evaluation_report(optimal_metrics, f"K-Means (k={optimal_k})")
    
    # Plot optimal clustering
    kmeans_optimal.plot_clusters(X)
    
    # Compare different k values
    print("\n5. Comparing different k values...")
    
    k_values = [2, 3, 4, 5, 6, 7, 8]
    results = {}
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(X)
        labels = kmeans.predict(X)
        
        metrics = evaluator.evaluate_clustering(X, labels, f"KMeans_k{k}")
        results[k] = metrics
        
        print(f"k={k}: Silhouette={metrics['silhouette_score']:.4f}, "
              f"Calinski-Harabasz={metrics['calinski_harabasz_score']:.2f}")
    
    # Plot comparison
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    silhouette_scores = [results[k]['silhouette_score'] for k in k_values]
    plt.plot(k_values, silhouette_scores, 'bo-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Score vs k')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    ch_scores = [results[k]['calinski_harabasz_score'] for k in k_values]
    plt.plot(k_values, ch_scores, 'ro-')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Calinski-Harabasz Score')
    plt.title('Calinski-Harabasz Score vs k')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Test with different initialization methods
    print("\n6. Testing different initialization methods...")
    
    init_methods = ['kmeans++', 'random']
    
    for init_method in init_methods:
        kmeans = KMeans(n_clusters=4, init_method=init_method, random_state=42)
        kmeans.fit(X)
        
        labels = kmeans.predict(X)
        metrics = evaluator.evaluate_clustering(X, labels, f"KMeans_{init_method}")
        
        print_evaluation_report(metrics, f"K-Means ({init_method})")
        
        # Plot results
        plt.figure(figsize=(10, 8))
        for k in range(4):
            cluster_points = X[labels == k]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       label=f'Cluster {k}', alpha=0.7)
        
        plt.scatter(kmeans.centroids[:, 0], kmeans.centroids[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')
        
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title(f'K-Means Clustering ({init_method})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    # Test with different data shapes
    print("\n7. Testing with different data shapes...")
    
    # Create different cluster shapes
    np.random.seed(42)
    
    # Circular clusters
    n_samples = 300
    centers = np.array([[0, 0], [4, 0], [2, 3]])
    X_circular = np.random.randn(n_samples, 2)
    
    cluster_sizes = [100, 100, 100]
    start_idx = 0
    for i, (center, size) in enumerate(zip(centers, cluster_sizes)):
        end_idx = start_idx + size
        X_circular[start_idx:end_idx] += center
        start_idx = end_idx
    
    # Test K-Means on circular data
    kmeans_circular = KMeans(n_clusters=3, random_state=42)
    kmeans_circular.fit(X_circular)
    
    labels_circular = kmeans_circular.predict(X_circular)
    circular_metrics = evaluator.evaluate_clustering(X_circular, labels_circular, "KMeans_Circular")
    
    print_evaluation_report(circular_metrics, "K-Means (Circular Clusters)")
    
    # Plot circular clustering
    kmeans_circular.plot_clusters(X_circular)
    
    # Real dataset example
    print("\n8. Real dataset example...")
    
    try:
        # Use iris dataset for clustering
        X_iris, y_iris, feature_names, target_names = DataLoader.load_iris()
        
        # Use only first 2 features for visualization
        X_iris_2d = X_iris[:, :2]
        
        # Find optimal k for iris data
        optimal_k_iris, best_score_iris = find_optimal_k(X_iris_2d, k_range=range(2, 8), random_state=42)
        print(f"Optimal k for iris data: {optimal_k_iris}")
        
        # Cluster iris data
        kmeans_iris = KMeans(n_clusters=optimal_k_iris, random_state=42)
        kmeans_iris.fit(X_iris_2d)
        
        labels_iris = kmeans_iris.predict(X_iris_2d)
        iris_metrics = evaluator.evaluate_clustering(X_iris_2d, labels_iris, "KMeans_Iris")
        
        print_evaluation_report(iris_metrics, "K-Means (Iris Dataset)")
        
        # Plot iris clustering
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        for i in range(len(np.unique(y_iris))):
            cluster_points = X_iris_2d[y_iris == i]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       label=f'True: {target_names[i]}', alpha=0.7)
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.title('True Iris Classes')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        for k in range(optimal_k_iris):
            cluster_points = X_iris_2d[labels_iris == k]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       label=f'Cluster {k}', alpha=0.7)
        
        plt.scatter(kmeans_iris.centroids[:, 0], kmeans_iris.centroids[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, label='Centroids')
        
        plt.xlabel(feature_names[0])
        plt.ylabel(feature_names[1])
        plt.title(f'K-Means Clustering (k={optimal_k_iris})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"Could not load iris dataset: {e}")
    
    # Model comparison
    print("\n9. Model comparison...")
    
    # Compare all clustering results
    comparison_df = evaluator.compare_models()
    print("\nClustering Model Comparison:")
    print(comparison_df[['model', 'silhouette_score', 'calinski_harabasz_score']].to_string(index=False))
    
    print("\n" + "=" * 60)
    print("CLUSTERING DEMONSTRATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main() 