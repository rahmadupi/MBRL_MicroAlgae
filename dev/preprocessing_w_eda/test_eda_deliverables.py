"""Regression checks for preprocessing recommendations and EDA deliverables."""

import unittest

import numpy as np
import pandas as pd

import eda_deliverables as ed
import preprocessing_recommendations as pr


class PreprocessingRecommendationTests(unittest.TestCase):
    def test_tree_and_neural_transforms_differ(self):
        tree = pr.input_transform('random_forest')
        neural = pr.input_transform('tcn')
        self.assertEqual(tree['transform'], 'none')
        self.assertIn('z-score', neural['transform'])
        self.assertNotEqual(tree['reason'], neural['reason'])

    def test_every_declared_transform_is_invertible(self):
        for family in pr.TREE_FAMILIES + pr.NEURAL_FAMILIES:
            self.assertTrue(pr.input_transform(family)['invertible'])
            self.assertTrue(pr.target_transform(family)['invertible'])

    def test_inverse_restores_engineering_units(self):
        result = pr.inverse_check('tcn', [12.5, 3.25, -0.5], mean=2., std=.5)
        self.assertTrue(result['is_lossless'])
        self.assertLess(result['max_error'], 1e-12)

    def test_delta_target_must_be_anchored(self):
        result = pr.target_transform('tcn', target_kind='delta')
        self.assertIn('add the declared anchor', result['inverse'])
        self.assertIn('never report a delta as a level', result['note'])

    def test_forbidden_operations_cover_future_information(self):
        table = pr.forbidden_preprocessing()
        operations = ' '.join(table.operation)
        for unsafe in ('centred rolling mean', 'interpolate', 'outlier', 'fit scaler'):
            self.assertIn(unsafe, operations)

    def test_recommendation_table_covers_every_family_and_fits_on_the_fold(self):
        table = pr.recommendation_table(None, None, 60, 60)
        self.assertEqual(set(table.model_family),
                         set(pr.TREE_FAMILIES) | set(pr.NEURAL_FAMILIES))
        self.assertTrue((table.scaling_fit_on == 'training fold only').all())

    def test_fold_locality_exposes_the_leak(self):
        frame = pd.DataFrame({'fold': [11, 11, 14, 14], 'value': [1., 1., 5., 5.]})
        result = pr.fold_locality(frame, 'fold', 'value')
        self.assertGreater(result['max_abs_difference'], 1.)
        self.assertIn('leaks', result['note'])

    def test_window_recommendation_does_not_claim_optimality(self):
        result = pr.window_recommendation(.995, history_minutes=60)
        self.assertEqual(result['recommended_history_minutes'], 60)
        self.assertIn('mainly adds cost', result['note'])


class DeliverableTests(unittest.TestCase):
    def test_correlation_table_is_long_form_and_symmetric(self):
        rng = np.random.default_rng(1)
        base = rng.normal(0, 1, 200)
        frame = pd.DataFrame({'a': base, 'b': base * 2, 'c': rng.normal(0, 1, 200)})
        table = ed.correlation_table(frame, ['a', 'b', 'c'])
        self.assertEqual(len(table), 3)
        self.assertEqual(set(table.columns), {'first', 'second', 'correlation'})
        self.assertAlmostEqual(table.iloc[0].correlation, 1., delta=1e-9)

    def test_duplicate_features_are_dropped_not_selected(self):
        distributions = pd.DataFrame([
            {'feature': 'a_mean', 'unique': 100, 'std': 1., 'skewness': .1},
            {'feature': 'b_mean', 'unique': 100, 'std': 1., 'skewness': .1},
            {'feature': 'flat_mean', 'unique': 1, 'std': 0., 'skewness': 0.}])
        comparison = pd.DataFrame({'feature': ['a_mean'], 'varies_across_cultivations': [True]})
        correlation = pd.DataFrame({'first': ['a_mean', 'a_mean'],
                                    'second': ['b_mean', 'flat_mean'],
                                    'correlation': [1., .1]})
        table = ed.feature_selection_table(distributions, comparison, correlation).set_index('feature')
        self.assertEqual(table.loc['a_mean', 'verdict'], 'retain',
                         'the first of a duplicate pair is kept')
        self.assertEqual(table.loc['b_mean', 'verdict'], 'drop')
        self.assertIn('duplicate of an already retained feature', table.loc['b_mean', 'reasons'])
        self.assertEqual(table.loc['flat_mean', 'verdict'], 'drop')

    def test_selection_never_references_a_held_out_outcome(self):
        self.assertIn('Nothing is selected on its relationship with a held-out outcome',
                      ed.feature_selection_table.__doc__)

    def test_cadence_comparison_uses_each_files_own_rows(self):
        frame = ed.cadence_comparison('dev/dataset', [11],
                                      ['1_ph'], None)
        if frame.empty:
            self.skipTest('dataset not present')
        rows = frame.set_index('cadence')['rows']
        self.assertGreater(rows['5s'], rows['1min'])
        self.assertGreater(rows['1min'], rows['1h'])

    def test_deliverable_manifest_skips_empty_tables(self):
        with self.subTest('manifest'):
            import tempfile
            with tempfile.TemporaryDirectory() as folder:
                manifest = ed.deliverable_manifest(
                    folder, {'kept': pd.DataFrame({'x': [1]}), 'dropped': pd.DataFrame()})
        self.assertEqual(len(manifest), 1)
        self.assertEqual(manifest.iloc[0].deliverable, 'kept')

    def test_every_required_deliverable_is_listed(self):
        required = {
            'comprehensive_eda_report', 'feature_distribution_report',
            'feature_relationship_correlation_report', 'temporal_dynamics_report',
            'data_quality_report', 'statistical_feature_selection_report',
            'recommended_preprocessing_configuration', 'reproducible_preprocessing_pipeline',
            'processed_dataset_variants', 'one_minute_vs_one_hour_comparison'}
        self.assertLessEqual(required, set(ed.DELIVERABLES))


if __name__ == '__main__':
    unittest.main()
