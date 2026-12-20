"""Exact kNN with bounded pairwise distance matrices."""

import numpy as np

from ._validation import binary_target, feature_matrix, integer_option


def _euclidean_block(query, training):
    # Scaling by a power of two preserves exact binary ratios while squaring.
    maximum_delta = np.zeros((len(query), len(training)))
    feature_pairs = tuple(zip(query.T, training.T, strict=True))
    with np.errstate(over="ignore"):
        for query_feature, train_feature in feature_pairs:
            delta = query_feature[:, None] - train_feature[None, :]
            np.maximum(maximum_delta, np.abs(delta), out=maximum_delta)
        _, exponents = np.frexp(maximum_delta)
        squares = np.zeros_like(maximum_delta)
        for query_feature, train_feature in feature_pairs:
            delta = query_feature[:, None] - train_feature[None, :]
            normalized = np.ldexp(delta, -exponents)
            squares += normalized * normalized
        return np.ldexp(np.sqrt(squares), exponents)


class KNNClassifier:
    """Euclidean kNN with deterministic ordering and optional distance weighting."""

    def __init__(self, *, n_neighbors=7, weights="distance", query_block=128, train_block=1024):
        self.n_neighbors = integer_option(n_neighbors, "n_neighbors", 1)
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.weights = weights
        self.query_block = integer_option(query_block, "query_block", 1)
        self.train_block = integer_option(train_block, "train_block", 1)
        self._X = None

    def fit(self, X, y):
        features = feature_matrix(X)
        target = binary_target(y, len(features))
        if len(features) < self.n_neighbors:
            raise ValueError("n_neighbors exceeds the number of training rows")
        self._X = features.copy()
        self._y = target.copy()
        self.n_features_in_ = features.shape[1]
        return self

    def kneighbors(self, X):
        if self._X is None:
            raise RuntimeError("fit the model before finding neighbors")
        features = feature_matrix(X, n_features=self.n_features_in_)
        k = self.n_neighbors
        distances = np.empty((len(features), k))
        indices = np.empty((len(features), k), dtype=np.intp)
        for start in range(0, len(features), self.query_block):
            query = features[start : start + self.query_block]
            block_distances = np.empty((len(query), 0))
            block_indices = np.empty((len(query), 0), dtype=np.intp)
            for offset in range(0, len(self._X), self.train_block):
                training = self._X[offset : offset + self.train_block]
                pairwise = _euclidean_block(query, training)
                train_indices = np.broadcast_to(np.arange(offset, offset + len(training)), pairwise.shape)
                candidates = np.concatenate((block_distances, pairwise), axis=1)
                candidate_indices = np.concatenate((block_indices, train_indices), axis=1)
                order = np.lexsort((candidate_indices, candidates), axis=1)[:, :k]
                block_distances = np.take_along_axis(candidates, order, axis=1)
                block_indices = np.take_along_axis(candidate_indices, order, axis=1)
            stop = start + len(query)
            distances[start:stop] = block_distances
            indices[start:stop] = block_indices
        if not np.isfinite(distances).all():
            raise ValueError("neighbor distances exceed float64 range; rescale features")
        return distances, indices

    def predict_proba(self, X):
        distances, indices = self.kneighbors(X)
        labels = self._y[indices]
        if self.weights == "uniform":
            positive = labels.mean(axis=1)
        else:
            exact = distances == 0
            has_exact = exact.any(axis=1, keepdims=True)
            # d_min/d_i gives inverse-distance weights without taking 1/d_min.
            scaled = np.divide(
                distances[:, :1], distances, out=np.zeros_like(distances), where=distances > 0,
            )
            weights = np.where(has_exact, exact, scaled)
            positive = (weights * labels).sum(axis=1) / weights.sum(axis=1)
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
