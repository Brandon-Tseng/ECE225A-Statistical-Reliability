"""Acceptance checks. Run: python -m unittest -v test_statistics.
Statsmodels is optional for one independent Newcombe cross-check.
"""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest, norm

from src import simulation
from src.confidence_intervals import (
    METHODS, wald_interval, wilson_interval, clopper_pearson_interval,
    newcombe_interval, classification_intervals, pairwise_comparisons,
)
from src.preprocessing import load_data, split_data, AGE_GROUPS, DATA_PATH
from src.baseline import prepare_features, build_model, evaluate_model


class IntervalTests(unittest.TestCase):
    def test_reference_cases_and_vectorization(self):
        k = np.array([0, 1, 5, 9, 10, 50])
        n = np.array([10, 10, 10, 10, 10, 100])
        for method, function in METHODS.items():
            lower, upper = function(k, n)
            self.assertTrue(np.all(lower <= upper))
            if method != "Wald":
                self.assertTrue(np.all(lower >= 0) and np.all(upper <= 1))
            for i, (successes, trials) in enumerate(zip(k, n)):
                np.testing.assert_allclose(function(successes, trials), [lower[i], upper[i]], atol=1e-14)
                if method == "Wald":
                    estimate = successes / trials
                    if successes in (0, trials):
                        expected = (estimate, estimate)
                    else:
                        expected = norm.interval(0.95, loc=estimate,
                                                 scale=np.sqrt(estimate * (1 - estimate) / trials))
                else:
                    reference_method = "wilson" if method == "Wilson" else "exact"
                    reference = binomtest(int(successes), int(trials)).proportion_ci(method=reference_method)
                    expected = (reference.low, reference.high)
                np.testing.assert_allclose([lower[i], upper[i]], expected, atol=1e-10)
        self.assertEqual(wilson_interval(0, 10)[0], 0)
        self.assertEqual(wilson_interval(10, 10)[1], 1)
        self.assertEqual(clopper_pearson_interval(0, 10)[0], 0)
        self.assertEqual(clopper_pearson_interval(10, 10)[1], 1)
        self.assertLess(wald_interval(1, 10)[0], 0)
        self.assertGreater(wald_interval(9, 10)[1], 1)

    def test_invalid_and_zero_counts(self):
        for function in METHODS.values():
            self.assertTrue(np.isnan(function(0, 0)).all())
            lower, upper = function([0, 1], [0, 10])
            self.assertTrue(np.isnan(lower[0]) and np.isnan(upper[0]))
            self.assertTrue(np.isfinite(lower[1]) and np.isfinite(upper[1]))
            for k, n in [(-1, 10), (11, 10), (0, -1), (0.5, 10), (1, 10.5), (np.nan, 10), (1, np.inf)]:
                with self.assertRaises(ValueError):
                    function(k, n)
            for alpha in [0, 1, -0.1, np.nan]:
                with self.assertRaises(ValueError):
                    function(1, 10, alpha)

    def test_newcombe_properties(self):
        difference, lower, upper = newcombe_interval(5, 10, 50, 100)
        self.assertEqual(difference, 0)
        self.assertLess(lower, 0)
        self.assertGreater(upper, 0)
        forward = newcombe_interval(1, 10, 9, 25)
        reverse = newcombe_interval(9, 25, 1, 10)
        np.testing.assert_allclose(reverse, [-forward[0], -forward[2], -forward[1]], atol=1e-14)
        self.assertTrue(np.isnan(newcombe_interval(0, 0, 5, 10)).all())
        # An independent numerical comparison with statsmodels 0.15.0 is
        # checked separately below rather than duplicating our formula here.

    def test_newcombe_independent_statsmodels(self):
        try:
            from statsmodels.stats.proportion import confint_proportions_2indep
        except ImportError:
            self.skipTest("Install statsmodels==0.15.0 for independent Newcombe verification.")
        for ka, na, kb, nb in [(1, 10, 9, 25), (0, 10, 10, 10), (5, 10, 50, 100), (50, 100, 70, 100)]:
            reference = confint_proportions_2indep(ka, na, kb, nb, method="newcomb", compare="diff", alpha=0.05)
            np.testing.assert_allclose(newcombe_interval(ka, na, kb, nb)[1:], reference, atol=1e-12)

    def test_empty_group_is_undefined(self):
        counts = evaluate_model(np.array([0, 1]), np.array([0, 1]), np.array(["Under 30"] * 2))
        intervals = classification_intervals(counts)
        empty = intervals[intervals["age_group"] != "Under 30"]
        self.assertTrue(empty[["estimate", "lower_bound", "upper_bound", "width"]].isna().all().all())
        comparisons = pairwise_comparisons(counts)
        self.assertTrue(comparisons["contains_zero"].isna().all())


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = simulation.run_simulation()

    def test_shape_reproducibility_and_shared_draws(self):
        self.assertEqual(len(self.results), 75)
        self.assertEqual(len(self.results.groupby(["n", "p"])), 25)
        self.assertTrue((self.results["repetitions"] == 10000).all())
        self.assertTrue(self.results["coverage"].between(0, 1).all())
        self.assertTrue((self.results["average_width"] >= 0).all())
        calls = []
        def record(function):
            def wrapped(k, n, alpha):
                calls.append((k.copy(), n))
                return function(k, n, alpha)
            return wrapped
        with patch.dict(simulation.METHODS, {name: record(fn) for name, fn in METHODS.items()}):
            repeated = simulation.run_simulation()
        pd.testing.assert_frame_equal(self.results, repeated)
        rng = np.random.default_rng(42)
        self.assertEqual(len(calls), 75)
        position = 0
        for n in simulation.SAMPLE_SIZES:
            for p in simulation.PROBABILITIES:
                expected = rng.binomial(n, p, size=10000)
                for _ in METHODS:
                    np.testing.assert_array_equal(calls[position][0], expected)
                    self.assertEqual(calls[position][1], n)
                    position += 1

    def test_binomial_pmf_coverage(self):
        # All 75 conditions, not only representative ones; six Monte Carlo SEs.
        for row in self.results.itertuples():
            k = np.arange(row.n + 1)
            lower, upper = METHODS[row.method](k, row.n)
            exact = np.sum(binom.pmf(k, row.n, row.p) * ((lower <= row.p) & (row.p <= upper)))
            standard_error = np.sqrt(exact * (1 - exact) / row.repetitions)
            self.assertLessEqual(abs(row.coverage - exact), 6 * standard_error + 1 / row.repetitions)
            if row.method == "Clopper–Pearson":
                self.assertGreaterEqual(exact, 0.95 - 1e-12)


@unittest.skipUnless(DATA_PATH.exists(), "Real-data tests require data/bank-full.csv")
class DatasetModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_data()
        cls.train, cls.test = split_data(cls.data)
        cls.x_train, cls.y_train, _ = prepare_features(cls.train)
        cls.x_test, cls.y_test, cls.groups = prepare_features(cls.test)
        cls.model = build_model(cls.x_train)
        cls.model.fit(cls.x_train, cls.y_train)
        cls.predictions = (cls.model.predict_proba(cls.x_test)[:, 1] >= 0.5).astype(int)
        cls.counts = evaluate_model(cls.y_test, cls.predictions, cls.groups)

    def test_data_split_and_features(self):
        self.assertEqual(len(self.data), 45211)
        self.assertEqual(len(self.train), 31647)
        self.assertEqual(len(self.test), 13564)
        self.assertFalse(set(self.train.index) & set(self.test.index))
        self.assertEqual(set(self.train.index) | set(self.test.index), set(self.data.index))
        self.assertTrue(self.data["age_group"].isin(AGE_GROUPS).all())
        for label, mask in zip(AGE_GROUPS, [self.data.age < 30,
                                          (self.data.age >= 30) & (self.data.age < 50),
                                          self.data.age >= 50]):
            np.testing.assert_array_equal(self.data.age_group == label, mask)
        full_counts = self.data.groupby(["age_group", "y"]).size()
        test_counts = self.test.groupby(["age_group", "y"]).size()
        self.assertTrue((abs(test_counts - full_counts * len(self.test) / len(self.data)) <= 1).all())
        self.assertIn("age", self.x_train)
        self.assertNotIn("duration", self.x_train)
        self.assertNotIn("age_group", self.x_train)
        self.assertNotIn("y", self.x_train)
        train_again, test_again = split_data(self.data)
        pd.testing.assert_frame_equal(self.train, train_again)
        pd.testing.assert_frame_equal(self.test, test_again)

    def test_training_only_preprocessing(self):
        preprocessor = self.model.named_steps["preprocessor"]
        scaler = preprocessor.named_transformers_["numeric"]
        numeric = self.x_train.select_dtypes(include="number")
        self.assertEqual(scaler.n_samples_seen_, len(self.train))
        np.testing.assert_allclose(scaler.mean_, numeric.mean().to_numpy())
        encoder = preprocessor.named_transformers_["categorical"]
        categorical = self.x_train.select_dtypes(exclude="number")
        for column, categories in zip(categorical.columns, encoder.categories_):
            self.assertEqual(set(categories), set(categorical[column].unique()))
        np.testing.assert_array_equal(self.predictions, self.model.predict(self.x_test))
        self.assertLess(self.model.named_steps["classifier"].n_iter_[0], 1000)

    def test_counts_intervals_and_comparisons(self):
        self.assertEqual(self.counts.total_samples.sum(), len(self.test))
        for row in self.counts.itertuples():
            mask = self.groups.to_numpy() == row.age_group
            truth, predicted = self.y_test.to_numpy()[mask], self.predictions[mask]
            self.assertEqual(row.TP, np.sum((truth == 1) & (predicted == 1)))
            self.assertEqual(row.FP, np.sum((truth == 0) & (predicted == 1)))
            self.assertEqual(row.TN, np.sum((truth == 0) & (predicted == 0)))
            self.assertEqual(row.FN, np.sum((truth == 1) & (predicted == 0)))
            self.assertEqual(row.TP + row.FP + row.TN + row.FN, row.total_samples)
        intervals = classification_intervals(self.counts)
        self.assertEqual(len(intervals), 18)
        for row in intervals.itertuples():
            group = self.counts.set_index("age_group").loc[row.age_group]
            self.assertEqual(row.trials, group.actual_positives if row.metric == "TPR" else group.actual_negatives)
            self.assertEqual(row.successes, group.TP if row.metric == "TPR" else group.FP)
        comparisons = pairwise_comparisons(self.counts)
        self.assertEqual(len(comparisons), 6)
        self.assertTrue((comparisons.contains_zero == ((comparisons.lower_bound <= 0) & (comparisons.upper_bound >= 0))).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)

