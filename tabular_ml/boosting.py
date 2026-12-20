"""Binary logistic boosting with Newton updates and validation early stopping."""

import numpy as np

from ._validation import binary_target, feature_matrix, integer_option, positive_weights, real_option
from .tree import _fit_score_tree, _tree_values


def _sigmoid(scores):
    return np.exp(-np.logaddexp(0.0, -scores))


def _binary_log_loss(target, scores, weights=None):
    point_losses = np.logaddexp(0.0, np.where(target == 1, -scores, scores))
    return float(np.average(point_losses, weights=weights))


class LogisticBoostingClassifier:
    """An additive ensemble of regularized trees fitted in logit space."""

    def __init__(
        self, *, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=8,
        l2=1.0, patience=12, min_delta=1e-5,
    ):
        self.n_estimators = integer_option(n_estimators, "n_estimators", 1)
        self.learning_rate = real_option(learning_rate, "learning_rate", 0, strictly=True)
        if self.learning_rate > 1:
            raise ValueError("learning_rate cannot exceed 1")
        self.max_depth = integer_option(max_depth, "max_depth", 0)
        self.min_samples_leaf = integer_option(min_samples_leaf, "min_samples_leaf", 1)
        self.l2 = real_option(l2, "l2", 0)
        self.patience = integer_option(patience, "patience", 1)
        self.min_delta = real_option(min_delta, "min_delta", 0)
        self._trees = None

    def fit(self, X, y, *, sample_weight=None, validation=None):
        features = feature_matrix(X, allow_nan=True)
        target = binary_target(y, len(features))
        weights = positive_weights(sample_weight, len(features))
        validation_losses = []
        if validation is not None:
            X_val, y_val = validation
            val_features = feature_matrix(X_val, n_features=features.shape[1], allow_nan=True)
            val_target = binary_target(y_val, len(val_features))

        prevalence = np.clip(np.average(target, weights=weights), 1e-10, 1 - 1e-10)
        bias = float(np.log(prevalence) - np.log1p(-prevalence))
        scores = np.full(len(features), bias)
        train_losses = [_binary_log_loss(target, scores, weights)]
        if validation is not None:
            val_scores = np.full(len(val_features), bias)
            validation_losses.append(_binary_log_loss(val_target, val_scores))

        trees = []
        best_iteration = 0
        patience_loss = validation_losses[0] if validation is not None else np.inf
        stale_iterations = 0
        for iteration in range(1, self.n_estimators + 1):
            probabilities = _sigmoid(scores)
            numerator = weights * (target - probabilities)
            denominator = weights * np.maximum(probabilities * (1 - probabilities), 1e-12)
            tree = _fit_score_tree(
                features, numerator, denominator,
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                l2=self.l2, min_gain=1e-12,
            )
            trees.append(tree)
            scores += self.learning_rate * _tree_values(tree, features)
            train_losses.append(_binary_log_loss(target, scores, weights))

            if validation is None:
                best_iteration = iteration
                continue
            val_scores += self.learning_rate * _tree_values(tree, val_features)
            validation_loss = _binary_log_loss(val_target, val_scores)
            if validation_loss < validation_losses[best_iteration]:
                best_iteration = iteration
            validation_losses.append(validation_loss)
            if validation_loss < patience_loss - self.min_delta:
                patience_loss = validation_loss
                stale_iterations = 0
            else:
                stale_iterations += 1
                if stale_iterations == self.patience:
                    break

        self._trees = tuple(trees[:best_iteration])
        self._bias = bias
        self.n_features_in_ = features.shape[1]
        self.best_iteration_ = best_iteration
        self.train_loss_ = tuple(train_losses)
        self.validation_loss_ = tuple(validation_losses)
        return self

    def decision_function(self, X):
        if self._trees is None:
            raise RuntimeError("fit the model before predicting")
        features = feature_matrix(X, n_features=self.n_features_in_, allow_nan=True)
        scores = np.full(len(features), self._bias)
        for tree in self._trees:
            scores += self.learning_rate * _tree_values(tree, features)
        return scores

    def predict_proba(self, X):
        positive = _sigmoid(self.decision_function(X))
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
