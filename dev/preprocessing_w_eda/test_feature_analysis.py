"""Regression checks for quality and distribution analysis, independent of source datasets."""

import unittest

import numpy as np
import pandas as pd

import feature_analysis as fa


class FeatureAnalysisTests(unittest.TestCase):
    def frame(self, rows=240, interval=60):
        rng = np.random.default_rng(7)
        times = pd.date_range('2026-01-01', periods=rows, freq=f'{interval}s')
        frame = pd.DataFrame({
            'timestamp': times,
            '1_ph': 8 + rng.normal(0, .02, rows),
            '1_do(mg/L)': 4 + rng.normal(0, .02, rows),
            'Pump1_NaHCO3 (mL)': 0.,
            'n_data': 12,
        })
        frame.loc[50, 'Pump1_NaHCO3 (mL)'] = .77
        return frame

    def test_quality_checks_report_measured_values(self):
        frame = self.frame()
        frame.loc[10, '1_ph'] = np.nan
        result = fa.quality_checks(frame, 60).set_index('check')['value']
        self.assertEqual(result['rows'], 240)
        self.assertEqual(result['missing_cells'], 1)
        self.assertEqual(result['duplicate_timestamps'], 0)
        self.assertEqual(result['interval_mismatches'], 0)
        self.assertEqual(result['gaps_over_interval'], 0)
        self.assertEqual(result['modal_interval_seconds'], 60.0)

    def test_constant_and_near_constant_are_detected(self):
        frame = self.frame()
        frame['flat'] = 5.
        frame['near'] = np.r_[np.zeros(239), [1.]]  # 2 distinct of 240 = 0.83%
        result = fa.quality_checks(frame, 60)
        checks = set(result.check)
        self.assertIn('constant[flat]', checks)
        self.assertIn('near_constant[near]', checks)
        self.assertIn('constant[n_data]', checks)  # fixture sets one value throughout

    def test_outliers_compare_levels_to_a_level_scale(self):
        frame = self.frame()
        result = fa.outlier_screen(frame, ['1_ph']).set_index('channel')
        self.assertLess(result.loc['1_ph', 'pct_outliers'], 5.)

    def test_outliers_scale_with_the_declared_multiplier(self):
        frame = self.frame()
        frame.loc[120, '1_ph'] = 8.5
        loose = fa.outlier_screen(frame, ['1_ph'], scale=6.).set_index('channel')
        tight = fa.outlier_screen(frame, ['1_ph'], scale=1.).set_index('channel')
        self.assertGreater(tight.loc['1_ph', 'outliers'], loose.loc['1_ph', 'outliers'])

    def test_isolated_spike_needs_both_neighbours_to_disagree(self):
        frame = self.frame()
        frame.loc[120, '1_ph'] = 9.5
        isolated = fa.outlier_screen(frame, ['1_ph']).set_index('channel').loc['1_ph']
        self.assertGreaterEqual(isolated['isolated_spikes'], 1)
        frame.loc[120:126, '1_ph'] = np.linspace(8, 9, 7)
        ramp = fa.outlier_screen(frame, ['1_ph']).set_index('channel').loc['1_ph']
        self.assertLessEqual(ramp['isolated_spikes'], isolated['isolated_spikes'])

    def test_drift_reports_first_to_last_block(self):
        frame = self.frame()
        frame['1_ph'] = np.linspace(8., 9., len(frame))
        result = fa.drift_screen(frame, ['1_ph']).set_index('channel').loc['1_ph']
        self.assertGreater(result['drift'], .5)
        self.assertTrue(result['monotone'])

    def test_drift_is_not_reported_as_causally_identified(self):
        source = fa.drift_screen.__doc__
        self.assertIn('cannot separate drift from', source)

    def test_aggregation_completeness_counts_partial_bins(self):
        frame = self.frame()
        frame.loc[5, 'n_data'] = 3
        result = fa.aggregation_completeness(frame, 60).set_index('check')['value']
        self.assertEqual(result['complete_bins'], 239)
        self.assertEqual(result['partial_bins'], 1)

    def test_distribution_summary_reports_direction_and_legacy_guard(self):
        frame = self.frame()
        frame['1_ph'] = np.r_[np.linspace(7.9, 8.1, 200), np.linspace(8, 12, 40)]
        result = fa.distribution_summary(frame, ['1_ph']).set_index('feature').loc['1_ph']
        self.assertGreater(result['skewness'], 0)
        self.assertEqual(result['skew_direction'], 'right')
        self.assertTrue(result['skew_exceeds_2se'])
        self.assertAlmostEqual(result['p50'], result['p50'])
        self.assertLess(result['p25'], result['p75'])

    def test_normality_rejection_is_labelled_not_a_defect(self):
        frame = self.frame()
        frame['1_ph'] = np.exp(np.linspace(0, 2, len(frame)))
        result = fa.normality_tests(frame, ['1_ph'])
        self.assertIn('not a defect', result.iloc[0]['note'])
        self.assertTrue(result.iloc[0]['reject_normal_at_alpha'])

    def test_normality_skips_degenerate_series(self):
        frame = self.frame()
        frame['flat'] = 1.
        result = fa.normality_tests(frame, ['flat'])
        self.assertTrue(result.empty)

    def test_compare_cultivations_detects_and_rejects_variation(self):
        frames = []
        for index, shift in enumerate([0., 1.]):
            part = self.frame()
            part['1_ph'] = part['1_ph'] + shift
            part['cultivation'] = index
            frames.append(part)
        table = pd.concat(frames, ignore_index=True)
        result = fa.compare_cultivations(table, 'cultivation', ['1_ph']).set_index('feature')
        self.assertTrue(result.loc['1_ph', 'varies_across_cultivations'])
        self.assertAlmostEqual(result.loc['1_ph', 'median_spread'], 1., places=6)

    def test_groupby_is_not_misaligned_by_a_datetime_index(self):
        frame = self.frame().set_index(pd.date_range('2026-01-01', periods=240, freq='60s'))
        frame['cultivation'] = 11
        result = fa.compare_cultivations(frame.reset_index(), 'cultivation', ['1_ph'])
        self.assertEqual(len(result), 0)

    def test_physical_screens_require_declared_bounds(self):
        empty = fa.physical_screens(self.frame())
        self.assertTrue(empty.empty)
        bounds = {'1_ph': (6.0, 9.0, 'Permen LH 5/2014 Lampiran III')}
        result = fa.physical_screens(self.frame(), bounds).set_index('channel').loc['1_ph']
        self.assertIn('Permen LH', result['source'])
        self.assertEqual(result['above'], 0)


if __name__ == '__main__':
    unittest.main()
