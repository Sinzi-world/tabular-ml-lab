"""Shape and input checks shared by the estimators."""

import numpy as np


def feature_matrix(values, *, n_features=None, allow_nan=False):
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or not all(matrix.shape):
        raise ValueError("X must be a non-empty 2-D feature matrix")
    if n_features is not None and matrix.shape[1] != n_features:
        raise ValueError(f"X must have {n_features} features")
    invalid = np.isinf(matrix) if allow_nan else ~np.isfinite(matrix)
    if invalid.any():
        raise ValueError("X contains non-finite values")
    return matrix


def binary_target(values, n_rows):
    target = np.asarray(values, dtype=np.float64)
    if target.shape != (n_rows,) or not np.isin(target, [0.0, 1.0]).all():
        raise ValueError("y must be a 1-D array with one 0 or 1 per row")
    return target


def positive_weights(values, n_rows):
    if values is None:
        return np.ones(n_rows)
    weights = np.asarray(values, dtype=np.float64)
    if weights.shape != (n_rows,) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("sample_weight must contain one positive finite weight per row")
    return weights


def integer_option(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def real_option(value, name, minimum, *, strictly=False):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number")
    number = float(value)
    if not np.isfinite(number) or number < minimum or (strictly and number == minimum):
        relation = ">" if strictly else ">="
        raise ValueError(f"{name} must be finite and {relation} {minimum}")
    return number
