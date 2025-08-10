"""
K-Means Clustering implementation.
"""

import numpy as np
from typing import Optional, Tuple, Dict, List
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score


class KMeans:
    """
    K-Means clustering algorithm.
    
    Parameters:
    -----------
    n_clusters : int, default=3
        Number of clusters to form.
    max_iterations : int, default=300
        Maximum number of iterations for a single run.
    tolerance : float, default=1e-4
        Tolerance for convergence.
    random_state : int, default=None
        Random state for reproducibility.
    init_method : str, default='kmeans++'
        Method for initialization ('kmeans++', 'random').
    """
    
    def __init__(self, n_clusters: int = 3, max_iterations: int = 300,
                 tolerance: float = 1e-4, random_state: Optional[int] = None,
                 init_method: str = 'kmeans++'):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.random_state = random_state
        self.init_method = init_method
        self.centroids = None
        self.labels = None
        self.inertia = None
        self.is_fitted = False
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def fit(self, X: np.ndarray) -> 'KMeans':
        """
        Fit the K-Means model.
        
        Parameters:
        -----------
        X : np.ndarray
            Training data of shape (n_samples, n_features).
        
        Returns:
        --------
        self : KMeans
            Fitted model.
        """
        X = np.array(X)
        n_samples, n_features = X.shape
        
        # Initialize centroids
        self.centroids = self._initialize_centroids(X)
        
        # K-Means algorithm
        for iteration in range(self.max_iterations):
            # Assign points to nearest centroid
            old_labels = self.labels.copy() if self.labels is not None else None
            self.labels = self._assign_clusters(X)
            
            # Update centroids
            self._update_centroids(X)
            
            # Check convergence
            if old_labels is not None and np.all(self.labels == old_labels):
                break
            
            # Check tolerance
            if old_labels is not None:
                centroid_shift = np.max(np.linalg.norm(
                    self.centroids - self._compute_centroids(X, old_labels), axis=1
                ))
                if centroid_shift < self.tolerance:
                    break
        
        # Compute inertia
        self.inertia = self._compute_inertia(X)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict cluster labels for samples in X.
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        labels : np.ndarray
            Cluster labels of shape (n_samples,).
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions.")
        
        X = np.array(X)
        return self._assign_clusters(X)
    
    def _initialize_centroids(self, X: np.ndarray) -> np.ndarray:
        """Initialize centroids using specified method."""
        n_samples, n_features = X.shape
        
        if self.init_method == 'kmeans++':
            return self._kmeans_plus_plus(X)
        elif self.init_method == 'random':
            # Random initialization
            indices = np.random.choice(n_samples, self.n_clusters, replace=False)
            return X[indices]
        else:
            raise ValueError(f"Unknown initialization method: {self.init_method}")
    
    def _kmeans_plus_plus(self, X: np.ndarray) -> np.ndarray:
        """K-Means++ initialization."""
        n_samples, n_features = X.shape
        centroids = np.zeros((self.n_clusters, n_features))
        
        # Choose first centroid randomly
        first_centroid_idx = np.random.randint(n_samples)
        centroids[0] = X[first_centroid_idx]
        
        # Choose remaining centroids
        for k in range(1, self.n_clusters):
            # Compute distances to existing centroids
            distances = np.min([np.sum((X - centroid) ** 2, axis=1) 
                              for centroid in centroids[:k]], axis=0)
            
            # Choose next centroid with probability proportional to distance squared
            probabilities = distances / np.sum(distances)
            next_centroid_idx = np.random.choice(n_samples, p=probabilities)
            centroids[k] = X[next_centroid_idx]
        
        return centroids
    
    def _assign_clusters(self, X: np.ndarray) -> np.ndarray:
        """Assign each point to the nearest centroid."""
        n_samples = X.shape[0]
        distances = np.zeros((n_samples, self.n_clusters))
        
        for k in range(self.n_clusters):
            distances[:, k] = np.sum((X - self.centroids[k]) ** 2, axis=1)
        
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X: np.ndarray):
        """Update centroids based on current cluster assignments."""
        for k in range(self.n_clusters):
            cluster_points = X[self.labels == k]
            if len(cluster_points) > 0:
                self.centroids[k] = np.mean(cluster_points, axis=0)
    
    def _compute_centroids(self, X: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Compute centroids for given labels."""
        centroids = np.zeros((self.n_clusters, X.shape[1]))
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                centroids[k] = np.mean(cluster_points, axis=0)
        return centroids
    
    def _compute_inertia(self, X: np.ndarray) -> float:
        """Compute the inertia (within-cluster sum of squares)."""
        inertia = 0.0
        for k in range(self.n_clusters):
            cluster_points = X[self.labels == k]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - self.centroids[k]) ** 2)
        return inertia
    
    def score(self, X: np.ndarray) -> float:
        """
        Return the negative mean silhouette coefficient.
        
        Parameters:
        -----------
        X : np.ndarray
            Samples of shape (n_samples, n_features).
        
        Returns:
        --------
        score : float
            Negative mean silhouette coefficient.
        """
        labels = self.predict(X)
        return -silhouette_score(X, labels)
    
    def get_params(self) -> Dict:
        """Get model parameters."""
        return {
            'n_clusters': self.n_clusters,
            'max_iterations': self.max_iterations,
            'tolerance': self.tolerance,
            'random_state': self.random_state,
            'init_method': self.init_method
        }
    
    def plot_clusters(self, X: np.ndarray, figsize: Tuple[int, int] = (10, 8)):
        """Plot the clustering results."""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before plotting.")
        
        if X.shape[1] != 2:
            raise ValueError("This plot is only available for 2D data.")
        
        labels = self.predict(X)
        
        plt.figure(figsize=figsize)
        
        # Plot data points
        for k in range(self.n_clusters):
            cluster_points = X[labels == k]
            plt.scatter(cluster_points[:, 0], cluster_points[:, 1], 
                       label=f'Cluster {k}', alpha=0.7)
        
        # Plot centroids
        plt.scatter(self.centroids[:, 0], self.centroids[:, 1], 
                   c='red', marker='x', s=200, linewidths=3, 
                   label='Centroids')
        
        plt.xlabel('Feature 1')
        plt.ylabel('Feature 2')
        plt.title(f'K-Means Clustering (k={self.n_clusters})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_elbow_method(self, X: np.ndarray, k_range: range = range(1, 11),
                         figsize: Tuple[int, int] = (10, 6)):
        """Plot the elbow method to find optimal k."""
        inertias = []
        silhouette_scores = []
        
        for k in k_range:
            if k == 1:
                inertias.append(0)
                silhouette_scores.append(0)
                continue
            
            kmeans = KMeans(n_clusters=k, random_state=self.random_state)
            kmeans.fit(X)
            inertias.append(kmeans.inertia)
            silhouette_scores.append(-kmeans.score(X))
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot inertia
        ax1.plot(k_range, inertias, 'bo-')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method')
        ax1.grid(True, alpha=0.3)
        
        # Plot silhouette score
        ax2.plot(k_range, silhouette_scores, 'ro-')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Analysis')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def find_optimal_k(X: np.ndarray, k_range: range = range(2, 11),
                  random_state: int = 42) -> Tuple[int, float]:
    """
    Find optimal number of clusters using elbow method and silhouette analysis.
    
    Parameters:
    -----------
    X : np.ndarray
        Data to cluster.
    k_range : range
        Range of k values to test.
    random_state : int
        Random state for reproducibility.
    
    Returns:
    --------
    optimal_k : int
        Optimal number of clusters.
    best_score : float
        Best silhouette score.
    """
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        kmeans.fit(X)
        score = -kmeans.score(X)  # Convert back to positive silhouette score
        silhouette_scores.append(score)
    
    optimal_k = k_range[np.argmax(silhouette_scores)]
    best_score = max(silhouette_scores)
    
    return optimal_k, best_score


if __name__ == "__main__":
    # Example usage
    print("Testing K-Means Clustering...")
    
    # Generate sample data
    np.random.seed(42)
    n_samples = 1000
    n_features = 2
    
    # Create clusters
    centers = np.array([[0, 0], [4, 4], [-2, 3]])
    X = np.random.randn(n_samples, n_features)
    
    # Add cluster structure
    cluster_sizes = [400, 350, 250]
    start_idx = 0
    for i, (center, size) in enumerate(zip(centers, cluster_sizes)):
        end_idx = start_idx + size
        X[start_idx:end_idx] += center
        start_idx = end_idx
    
    # Test K-Means
    kmeans = KMeans(n_clusters=3, random_state=42)
    kmeans.fit(X)
    
    # Evaluate
    labels = kmeans.predict(X)
    silhouette_avg = -kmeans.score(X)
    
    print(f"K-Means Results:")
    print(f"Number of clusters: {kmeans.n_clusters}")
    print(f"Inertia: {kmeans.inertia:.2f}")
    print(f"Silhouette Score: {silhouette_avg:.4f}")
    print(f"Cluster sizes: {[np.sum(labels == i) for i in range(kmeans.n_clusters)]}")
    
    # Find optimal k
    optimal_k, best_score = find_optimal_k(X)
    print(f"\nOptimal k: {optimal_k} (Silhouette Score: {best_score:.4f})")
    
    # Plot results
    kmeans.plot_clusters(X)
    kmeans.plot_elbow_method(X) 