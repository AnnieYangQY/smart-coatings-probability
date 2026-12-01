"""Whitened PCA, class-covariance directions, and logistic probability model."""
import numpy as np
from scipy.linalg import eigh
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class CoatingClassifier:
    def __init__(self, n_components=192, n_directions=16, c=0.01):
        self.n_components, self.n_directions, self.c = n_components, n_directions, c

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[1] <= 6 or set(np.unique(y)) != {0, 1}:
            raise ValueError('Expected a 2D feature matrix with six process columns and binary labels 0 and 1')
        self.scan_scaler = StandardScaler().fit(X[:, 6:])
        self.process_scaler = StandardScaler().fit(X[:, :6])
        scan = self.scan_scaler.transform(X[:, 6:])
        self.pca = PCA(n_components=self.n_components, svd_solver='full', random_state=4602).fit(scan)
        factors = self._factors(X)
        s0 = np.cov(factors[y == 0], rowvar=False)
        s1 = np.cov(factors[y == 1], rowvar=False)
        eigenvalues, vectors = eigh(s1, s0)
        if np.any(eigenvalues <= 0):
            raise ValueError('Class covariance eigenvalues must be positive')
        selected = np.argsort(-np.abs(np.log(eigenvalues)))[:self.n_directions]
        self.directions = vectors[:, selected]
        self.factor_mean = factors.mean(axis=0)
        design = self._design(factors)
        self.design_scaler = StandardScaler().fit(design)
        self.classifier = LogisticRegression(C=self.c, max_iter=5000, tol=1e-6).fit(self.design_scaler.transform(design), y)
        return self

    def _factors(self, X):
        scan = self.scan_scaler.transform(X[:, 6:])
        scores = self.pca.transform(scan) / np.sqrt(self.pca.explained_variance_)
        return np.column_stack((scores, self.process_scaler.transform(X[:, :6])))

    def _design(self, factors):
        quadratic = ((factors - self.factor_mean) @ self.directions) ** 2
        return np.column_stack((factors, quadratic))

    def predict_proba(self, X):
        factors = self._factors(np.asarray(X, dtype=np.float64))
        return self.classifier.predict_proba(self.design_scaler.transform(self._design(factors)))[:, 1]
