import unittest

import numpy as np

from tabular_ml import CartClassifier, KNNClassifier, LogisticBoostingClassifier
from tabular_ml.benchmark import _knn_features, _roc_auc, _split_by_class
from tabular_ml.tree import _best_split


class TestCart(unittest.TestCase):
    def test_learns_missing_direction(self):
        X = [[-2], [-1], [1], [2], [np.nan], [np.nan]]
        model = CartClassifier(max_depth=1, min_samples_leaf=1).fit(X, [0, 0, 1, 1, 1, 1])
        np.testing.assert_array_equal(model.predict([[-1], [np.nan], [1]]), [0, 1, 1])

    def test_can_isolate_missing_rows_from_constant_values(self):
        model = CartClassifier(max_depth=1, min_samples_leaf=2).fit(
            [[1], [1], [np.nan], [np.nan]], [0, 0, 1, 1],
        )
        np.testing.assert_array_equal(model.predict([[1], [np.nan]]), [0, 1])

    def test_weighted_leaf_probability(self):
        model = CartClassifier(max_depth=0).fit([[0], [1]], [0, 1], sample_weight=[4, 1])
        np.testing.assert_allclose(model.predict_proba([[10]]), [[0.8, 0.2]])

    def test_min_leaf_prevents_isolating_a_single_row(self):
        model = CartClassifier(min_samples_leaf=2).fit([[0], [1], [2]], [0, 0, 1])
        np.testing.assert_allclose(model.predict_proba([[0], [2]])[:, 1], [1 / 3, 1 / 3])

    def test_unseen_missing_value_follows_majority_child(self):
        model = CartClassifier(max_depth=1, min_samples_leaf=1).fit(
            [[0], [1], [2], [3], [4]], [0, 0, 0, 1, 1],
        )
        self.assertEqual(model.predict([[np.nan]])[0], 0)

    def test_exact_gain_matches_exhaustive_weighted_search(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            X = rng.integers(0, 5, size=(24, 4)).astype(float)
            X[rng.random(X.shape) < 0.2] = np.nan
            w = rng.uniform(0.1, 2, size=len(X))
            wy = w * rng.integers(0, 2, size=len(X))

            def score(mask):
                return wy[mask].sum() ** 2 / w[mask].sum()

            split = _best_split(X, wy, w, min_samples_leaf=3, l2=0, min_gain=1e-10)
            parent = score(np.ones(len(X), dtype=bool))
            expected = 0.0
            for column in X.T:
                observed = ~np.isnan(column)
                for threshold in np.unique(column[observed]):
                    for missing_left in (True, False):
                        left = np.where(observed, column <= threshold, missing_left)
                        if left.sum() >= 3 and (~left).sum() >= 3:
                            expected = max(expected, score(left) + score(~left) - parent)
            self.assertIsNotNone(split)
            self.assertAlmostEqual(split.gain, expected)
            left = split.left_mask(X[:, split.feature])
            self.assertAlmostEqual(score(left) + score(~left) - parent, expected)


class TestKNN(unittest.TestCase):
    def test_matches_brute_force_for_multiple_block_sizes(self):
        rng = np.random.default_rng(19)
        X = rng.integers(-4, 5, (53, 5)).astype(float)
        y = rng.integers(0, 2, len(X))
        query = np.vstack((X[:7], rng.normal(size=(9, 5))))
        distances = np.linalg.norm(query[:, None, :] - X[None, :, :], axis=2)
        expected = np.argsort(distances, kind="stable", axis=1)[:, :9]
        for query_block, train_block in ((1, 3), (6, 12), (200, 200)):
            model = KNNClassifier(
                n_neighbors=9, weights="uniform", query_block=query_block, train_block=train_block,
            ).fit(X, y)
            actual_distances, actual_indices = model.kneighbors(query)
            np.testing.assert_array_equal(actual_indices, expected)
            np.testing.assert_allclose(actual_distances, np.take_along_axis(distances, expected, axis=1))
            np.testing.assert_allclose(model.predict_proba(query)[:, 1], y[expected].mean(axis=1))

    def test_ties_use_training_index_order(self):
        model = KNNClassifier(n_neighbors=2, train_block=1).fit([[-2], [2], [-2], [2]], [0, 1, 0, 1])
        np.testing.assert_array_equal(model.kneighbors([[0]])[1], [[0, 1]])

    def test_duplicate_points_dominate_weighted_prediction(self):
        model = KNNClassifier(n_neighbors=4).fit([[2], [2], [5], [6]], [0, 1, 1, 1])
        np.testing.assert_allclose(model.predict_proba([[2]]), [[0.5, 0.5]])

    def test_inverse_distances(self):
        model = KNNClassifier(n_neighbors=2).fit([[1], [3]], [1, 0])
        np.testing.assert_allclose(model.predict_proba([[0]]), [[0.25, 0.75]])

    def test_fit_takes_an_independent_copy(self):
        X = np.array([[0.0], [1.0]])
        y = np.array([0.0, 1.0])
        model = KNNClassifier(n_neighbors=1).fit(X, y)
        X[:] = 10
        y[:] = 1
        np.testing.assert_array_equal(model.predict([[0], [1]]), [0, 1])

    def test_large_but_representable_distance(self):
        model = KNNClassifier(n_neighbors=1).fit([[1e200, 1e200]], [1])
        distance, _ = model.kneighbors([[0, 0]])
        np.testing.assert_allclose(distance, [[np.sqrt(2) * 1e200]])


class TestBoosting(unittest.TestCase):
    def test_reduces_log_loss_and_probabilities_sum_to_one(self):
        X = np.linspace(-1, 1, 160).reshape(-1, 1)
        y = (X[:, 0] > 0).astype(int)
        model = LogisticBoostingClassifier(n_estimators=30, min_samples_leaf=3).fit(X, y)
        self.assertLess(model.train_loss_[-1], 0.15)
        self.assertEqual(model.best_iteration_, 30)
        np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
        np.testing.assert_array_equal(model.predict(X), y)

    def test_keeps_prior_when_every_update_harms_validation(self):
        X = np.linspace(-1, 1, 100).reshape(-1, 1)
        train_y = (X[:, 0] > 0).astype(int)
        model = LogisticBoostingClassifier(n_estimators=40, patience=4).fit(
            X, train_y, validation=(X, 1 - train_y),
        )
        self.assertEqual(model.best_iteration_, 0)
        self.assertEqual(len(model.validation_loss_), 5)
        np.testing.assert_allclose(model.predict_proba(X), 0.5)

    def test_prediction_uses_minimum_loss_prefix(self):
        rng = np.random.default_rng(33)
        X = rng.normal(size=(240, 2))
        expected = (X[:, 0] > 0).astype(int)
        target = np.where(rng.random(len(X)) < 0.2, 1 - expected, expected)
        settings = {"max_depth": 4, "min_samples_leaf": 4}
        model = LogisticBoostingClassifier(n_estimators=60, **settings).fit(
            X[:160], target[:160], validation=(X[160:], target[160:]),
        )
        self.assertEqual(model.best_iteration_, np.argmin(model.validation_loss_))
        self.assertGreater(model.best_iteration_, 0)
        prefix = LogisticBoostingClassifier(n_estimators=model.best_iteration_, **settings).fit(
            X[:160], target[:160],
        )
        np.testing.assert_allclose(model.decision_function(X[160:]), prefix.decision_function(X[160:]))

    def test_single_class_and_missing_values_are_supported(self):
        model = LogisticBoostingClassifier(n_estimators=5).fit([[1], [np.nan]], [1, 1])
        self.assertTrue(np.isfinite(model.decision_function([[2], [np.nan]])).all())
        np.testing.assert_array_equal(model.predict([[2], [np.nan]]), [1, 1])


class TestValidation(unittest.TestCase):
    def test_bad_labels_and_wrong_feature_count(self):
        for model in (CartClassifier(), KNNClassifier(n_neighbors=1), LogisticBoostingClassifier(n_estimators=1)):
            with self.subTest(model=type(model).__name__):
                with self.assertRaises(RuntimeError):
                    model.predict([[0]])
                with self.assertRaises(ValueError):
                    model.fit([[0], [1]], [0, 2])
                model.fit([[0], [1]], [0, 1])
                with self.assertRaises(ValueError):
                    model.predict([[0, 1]])
                with self.assertRaises(ValueError):
                    model.predict([[np.inf]])

    def test_knn_dimension_and_missing_checks(self):
        with self.assertRaises(ValueError):
            KNNClassifier(n_neighbors=2).fit([[0]], [1])
        with self.assertRaises(ValueError):
            KNNClassifier(n_neighbors=1).fit([[np.nan]], [1])

    def test_validation_must_match_training_feature_count(self):
        with self.assertRaises(ValueError):
            LogisticBoostingClassifier().fit([[0], [1]], [0, 1], validation=([[1, 2]], [1]))


class TestBenchmarkProtocol(unittest.TestCase):
    def test_split_is_disjoint_and_preserves_every_row(self):
        y = np.repeat([0, 1], [80, 20])
        train, validation, test = _split_by_class(y, np.random.default_rng(37))
        for split, expected in zip((train, validation, test), (60, 20, 20), strict=True):
            self.assertEqual(len(split), expected)
            self.assertAlmostEqual(y[split].mean(), 0.2)
        np.testing.assert_array_equal(np.sort(np.concatenate((train, validation, test))), np.arange(100))

    def test_preprocessing_uses_training_statistics(self):
        train, test = _knn_features(np.array([[0.0], [2.0], [np.nan]]), np.array([[1000.0], [np.nan]]))
        np.testing.assert_allclose(train[:, 0], [-np.sqrt(1.5), np.sqrt(1.5), 0])
        np.testing.assert_array_equal(test[:, 1], [0, 1])
        self.assertGreater(test[0, 0], 1000)
        self.assertEqual(test[1, 0], 0)

    def test_auc_handles_ties(self):
        y = np.array([1, 0, 1, 0])
        self.assertEqual(_roc_auc(y, np.array([0.1, 0.1, 0.1, 0.1])), 0.5)
        self.assertEqual(_roc_auc(y, np.array([0.5, 0.1, 0.5, 0.4])), 1.0)


if __name__ == "__main__":
    unittest.main()
