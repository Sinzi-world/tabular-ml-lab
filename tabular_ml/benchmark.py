"""Reproduce the README metrics without downloading data."""

import argparse

import numpy as np

from . import CartClassifier, KNNClassifier, LogisticBoostingClassifier


def _moons(rng, n_samples):
    y = np.arange(n_samples) % 2
    angles = rng.uniform(0, np.pi, size=n_samples)
    x1 = np.where(y == 0, np.cos(angles), 1 - np.cos(angles))
    x2 = np.where(y == 0, np.sin(angles), 0.5 - np.sin(angles))
    return np.column_stack((x1, x2)) + rng.normal(0, 0.20, (n_samples, 2)), y


def _missing_rules(rng, n_samples):
    X = rng.normal(size=(n_samples, 8))
    # Missingness is deliberately correlated with the label in the generator.
    telemetry_missing = rng.random(n_samples) < 0.13
    rule_a = (X[:, 0] > 0.7) & (X[:, 1] < -0.3)
    rule_b = (X[:, 2] * X[:, 3] > 0.8) & (X[:, 4] > 0.2)
    scores = -2.9 + 2.8 * rule_a + 2.5 * rule_b + 3.2 * telemetry_missing + 0.5 * X[:, 6]
    y = (rng.random(n_samples) < 1 / (1 + np.exp(-scores))).astype(int)
    X[rng.random(X.shape) < 0.05] = np.nan
    X[telemetry_missing, 5] = np.nan
    return X, y


def _split_by_class(target, rng):
    train, validation, test = [], [], []
    for label in np.unique(target):
        group = rng.permutation(np.flatnonzero(target == label))
        first = int(0.60 * len(group))
        second = int(0.80 * len(group))
        train.extend(group[:first])
        validation.extend(group[first:second])
        test.extend(group[second:])
    return tuple(rng.permutation(part) for part in (train, validation, test))


def _knn_features(train, test):
    medians = np.nanmedian(train, axis=0)
    train_filled = np.where(np.isnan(train), medians, train)
    test_filled = np.where(np.isnan(test), medians, test)
    scale = train_filled.std(axis=0)
    scale[scale == 0] = 1
    if np.isnan(train).any():
        # Missingness conveys information in the rules generator.
        train_missing = np.isnan(train)
        test_missing = np.isnan(test)
        return (
            np.column_stack(((train_filled - medians) / scale, train_missing)),
            np.column_stack(((test_filled - medians) / scale, test_missing)),
        )
    return (train_filled - medians) / scale, (test_filled - medians) / scale


def _roc_auc(target, probabilities):
    _, inverse, counts = np.unique(probabilities, return_inverse=True, return_counts=True)
    # Tied predictions get their average rank. The constant baseline has AUC 0.5.
    rank_per_score = np.cumsum(counts) - (counts - 1) / 2
    positive_ranks = rank_per_score[inverse[target == 1]].sum()
    positives = np.count_nonzero(target)
    negatives = len(target) - positives
    return (positive_ranks - positives * (positives + 1) / 2) / (positives * negatives)


def _metrics(target, probabilities):
    limited = np.clip(probabilities, 1e-12, 1 - 1e-12)
    loss = -np.where(target == 1, np.log(limited), np.log1p(-limited)).mean()
    predicted = probabilities >= 0.5
    balanced_accuracy = (predicted[target == 1].mean() + (~predicted[target == 0]).mean()) / 2
    return _roc_auc(target, probabilities), loss, balanced_accuracy


def _run(dataset, seed, n_samples):
    rng = np.random.default_rng(seed)
    X, y = dataset(rng, n_samples)
    train, validation, test = _split_by_class(y, rng)
    X_train, y_train, X_test, y_test = X[train], y[train], X[test], y[test]
    knn_train, knn_test = _knn_features(X_train, X_test)

    cart = CartClassifier(max_depth=5, min_samples_leaf=15).fit(X_train, y_train)
    knn = KNNClassifier(n_neighbors=31, weights="uniform").fit(knn_train, y_train)
    boosted = LogisticBoostingClassifier(n_estimators=140, max_depth=3).fit(
        X_train, y_train, validation=(X[validation], y[validation]),
    )
    predictions = {
        "Prior": np.full(len(test), y_train.mean()),
        "CART": cart.predict_proba(X_test)[:, 1],
        "kNN": knn.predict_proba(knn_test)[:, 1],
        "Newton boosting": boosted.predict_proba(X_test)[:, 1],
    }
    return {name: _metrics(y_test, probabilities) for name, probabilities in predictions.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[12, 37, 91])
    parser.add_argument("--samples", type=int, default=2400)
    args = parser.parse_args()
    if args.samples < 500 or any(seed < 0 for seed in args.seeds):
        parser.error("use at least 500 samples and non-negative seeds")

    print(f"Seeds {args.seeds}, rows per seed {args.samples}, train/validation/test 60/20/20")
    for title, dataset in [("Moons", _moons), ("Missing rules", _missing_rules)]:
        results = [_run(dataset, seed, args.samples) for seed in args.seeds]
        print(f"\n{title}\n{'Model':<18} {'ROC AUC':>9} {'Log loss':>9} {'Bal. acc':>9}")
        for name in results[0]:
            auc, loss, accuracy = np.mean([result[name] for result in results], axis=0)
            print(f"{name:<18} {auc:9.3f} {loss:9.3f} {accuracy:9.3f}")


if __name__ == "__main__":
    main()
