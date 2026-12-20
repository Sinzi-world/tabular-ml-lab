"""Exact binary CART, including learned routing for missing values."""

from dataclasses import dataclass

import numpy as np

from ._validation import binary_target, feature_matrix, integer_option, positive_weights, real_option


@dataclass(frozen=True, slots=True)
class _Split:
    feature: int
    threshold: float
    missing_left: bool
    gain: float

    def left_mask(self, column):
        return np.where(np.isnan(column), self.missing_left, column <= self.threshold)


@dataclass(frozen=True, slots=True)
class _Node:
    value: float
    split: _Split | None = None
    left: "_Node | None" = None
    right: "_Node | None" = None


def _best_split(X, numerator, denominator, min_samples_leaf, l2, min_gain):
    total_numerator = numerator.sum()
    total_denominator = denominator.sum()
    parent_score = total_numerator * (total_numerator / (total_denominator + l2))
    best = None

    for feature, column in enumerate(X.T):
        observed = np.flatnonzero(~np.isnan(column))
        if observed.size == 0:
            continue
        order = observed[np.argsort(column[observed], kind="stable")]
        values = column[order]
        cut_sizes = np.flatnonzero(values[1:] > values[:-1]) + 1
        missing = np.isnan(column)
        missing_count = np.count_nonzero(missing)
        if missing_count:
            # A cut after the last observed value can isolate the missing rows.
            cut_sizes = np.append(cut_sizes, order.size)
        if cut_sizes.size == 0:
            continue

        left_base = np.cumsum(numerator[order])[cut_sizes - 1]
        left_weight = np.cumsum(denominator[order])[cut_sizes - 1]
        missing_numerator = numerator[missing].sum()
        missing_weight = denominator[missing].sum()
        right_base = np.cumsum(numerator[order][::-1])[::-1]
        right_weight = np.cumsum(denominator[order][::-1])[::-1]
        right_base = np.append(right_base, 0.0)[cut_sizes]
        right_weight = np.append(right_weight, 0.0)[cut_sizes]

        for missing_left in (False, True) if missing_count else (False,):
            left_count = cut_sizes + missing_count * missing_left
            right_count = len(column) - left_count
            valid = (left_count >= min_samples_leaf) & (right_count >= min_samples_leaf)
            if not valid.any():
                continue
            left_sum = left_base + missing_numerator * missing_left
            right_sum = right_base + missing_numerator * (not missing_left)
            left_den = left_weight + missing_weight * missing_left
            right_den = right_weight + missing_weight * (not missing_left)
            gain = np.full(cut_sizes.size, -np.inf)
            gain[valid] = (
                left_sum[valid] * (left_sum[valid] / (left_den[valid] + l2))
                + right_sum[valid] * (right_sum[valid] / (right_den[valid] + l2))
                - parent_score
            )
            index = int(np.argmax(gain))
            if gain[index] <= (min_gain if best is None else best.gain):
                continue

            cut = cut_sizes[index]
            lower = values[cut - 1]
            threshold = lower
            if cut < order.size:
                upper = values[cut]
                midpoint = lower / 2 + upper / 2
                if lower <= midpoint < upper:
                    threshold = midpoint
            if not missing_count:
                # An unseen missing value follows the more populated child.
                missing_left = left_count[index] >= right_count[index]
            best = _Split(feature, float(threshold), bool(missing_left), float(gain[index]))

    return best


def _fit_score_tree(X, numerator, denominator, *, max_depth, min_samples_leaf, l2, min_gain):
    def grow(features, num, den, depth):
        value = float(num.sum() / (den.sum() + l2))
        if depth == max_depth or len(num) < 2 * min_samples_leaf:
            return _Node(value)
        split = _best_split(features, num, den, min_samples_leaf, l2, min_gain)
        if split is None:
            return _Node(value)
        left = split.left_mask(features[:, split.feature])
        return _Node(
            value,
            split,
            grow(features[left], num[left], den[left], depth + 1),
            grow(features[~left], num[~left], den[~left], depth + 1),
        )

    return grow(X, numerator, denominator, 0)


def _tree_values(root, X):
    output = np.empty(X.shape[0])
    pending = [(root, np.arange(len(X)))]
    while pending:
        node, rows = pending.pop()
        if node.split is None:
            output[rows] = node.value
            continue
        left = node.split.left_mask(X[rows, node.split.feature])
        if left.any():
            pending.append((node.left, rows[left]))
        if not left.all():
            pending.append((node.right, rows[~left]))
    return output


class CartClassifier:
    """Binary classification tree with exact weighted Gini splits."""

    def __init__(self, *, max_depth=5, min_samples_leaf=5, min_gain=1e-12):
        self.max_depth = integer_option(max_depth, "max_depth", 0)
        self.min_samples_leaf = integer_option(min_samples_leaf, "min_samples_leaf", 1)
        self.min_gain = real_option(min_gain, "min_gain", 0)
        self._root = None

    def fit(self, X, y, *, sample_weight=None):
        features = feature_matrix(X, allow_nan=True)
        target = binary_target(y, len(features))
        weights = positive_weights(sample_weight, len(features))
        root = _fit_score_tree(
            features, weights * target, weights,
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            l2=0.0, min_gain=self.min_gain,
        )
        self._root = root
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, X):
        if self._root is None:
            raise RuntimeError("fit the model before predicting")
        features = feature_matrix(X, n_features=self.n_features_in_, allow_nan=True)
        positive = _tree_values(self._root, features)
        return np.column_stack((1 - positive, positive))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
