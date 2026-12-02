"""Regression checks for temporal and treatment-response analysis."""

import unittest

import numpy as np
import pandas as pd

import temporal_analysis as ta


def autoregressive(order_one, order_two=0., size=3000, seed=5):
    """Stationary AR(2) drawn from its stationary distribution after a burn-in."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, size + 500)
    series = np.zeros(size + 500)
    for index in range(2, size + 500):
        series[index] = (order_one * series[index - 1]
                         - order_two * series[index - 2] + noise[index])
    return series[500:]


class TemporalAnalysisTests(unittest.TestCase):
    def test_acf_is_one_at_zero_and_decays(self):
        series = autoregressive(.7)
        result = ta.acf(series, 40)
        self.assertAlmostEqual(result[0], 1.)
        self.assertGreater(result[1], .5)
        self.assertGreater(result[1], result[20])

    def test_acf_matches_a_direct_correlation(self):
        rng = np.random.default_rng(1)
        series = rng.normal(0, 1, 400)
        result = ta.acf(series, 10)
        direct = np.corrcoef(series[:-3], series[3:])[0, 1]
        self.assertAlmostEqual(result[3], direct, delta=abs(direct) * .1)

    def test_pacf_recovers_ar1_coefficient(self):
        result = ta.pacf(autoregressive(.7), 6)
        self.assertAlmostEqual(result[1], .7, delta=.05)
        self.assertLess(abs(result[2]), .05)

    def test_pacf_recovers_ar2_coefficients(self):
        # Yule-Walker for x[t] = .5 x[t-1] - .3 x[t-2]: PACF(1) = phi1/(1 - phi2) = .385,
        # PACF(2) = phi2 = -.3. The first lag is not phi1 itself.
        result = ta.pacf(autoregressive(.5, .3), 6)
        self.assertAlmostEqual(result[1], .5 / 1.3, delta=.05)
        self.assertAlmostEqual(result[2], -.3, delta=.05)

    def test_pacf_of_white_noise_is_small(self):
        rng = np.random.default_rng(2)
        result = ta.pacf(rng.normal(0, 1, 3000), 8)
        self.assertLess(float(np.abs(result[1:]).max()), .08)

    def test_adf_rejects_white_noise_and_not_a_random_walk(self):
        rng = np.random.default_rng(0)
        noise = ta.adf(rng.normal(0, 1, 1200))
        walk = ta.adf(np.cumsum(rng.normal(0, 1, 1200)))
        self.assertLess(noise['statistic'], -2.86)
        self.assertGreater(walk['statistic'], -3.43)
        self.assertIn('does not prove', ta.adf.__doc__)

    def test_adf_reports_insufficient_data(self):
        result = ta.adf([1., 2., 3.], 1)
        self.assertEqual(result['decision'], 'insufficient data')

    def test_dominant_period_recovers_a_known_cycle(self):
        times = np.arange(0, 48 * 3600, 60)
        signal = np.sin(2 * np.pi * times / (6 * 3600))
        result = ta.dominant_period(signal, 60)
        self.assertAlmostEqual(result['period_hours'], 6., delta=.2)

    def test_lagged_cross_correlation_finds_the_planted_lag(self):
        rng = np.random.default_rng(4)
        driver = pd.Series(rng.normal(0, 1, 600))
        response = driver.shift(3)
        table, best = ta.lagged_cross_correlation(driver, response, 6)
        self.assertEqual(best['lag'], 3)
        self.assertAlmostEqual(best['correlation'], 1., delta=.05)

    def test_cross_correlation_is_not_labelled_causal(self):
        driver = pd.Series(np.arange(100.))
        ta.lagged_cross_correlation(driver, driver, 3)
        self.assertIn('not a demonstrated causal effect', ta.lagged_cross_correlation.__doc__)

    def test_block_stationarity_describes_shift_and_spread(self):
        rng = np.random.default_rng(6)
        stable = rng.normal(0, 1, 400)
        result = ta.block_stationarity(stable, pd.Series(range(400)))
        self.assertLess(abs(result['first_block_mean'] - result['last_block_mean']), .4)

    def test_rate_of_change_is_per_minute(self):
        series = pd.Series([0., 60., 180.])
        result = ta.rate_of_change(series, 60)
        self.assertAlmostEqual(result['max'], 120.)
        self.assertAlmostEqual(result['median'], 90.)

    def test_phase_summary_requires_a_phase_column(self):
        frame = pd.DataFrame({'1_ph': [8., 9.]})
        self.assertTrue(ta.phase_summary(frame, '1_ph', 'hari_ke', 60).empty)
        frame['hari_ke'] = [0, 0]
        self.assertEqual(len(ta.phase_summary(frame, '1_ph', 'hari_ke', 60)), 1)
        frame['hari_ke'] = [0, 1]
        self.assertTrue(ta.phase_summary(frame, '1_ph', 'hari_ke', 60).empty,
                        'a phase with one observation cannot report a level and a change')

    def test_temporal_shift_detects_a_planted_shift(self):
        rng = np.random.default_rng(7)
        first = pd.DataFrame({'1_ph': rng.normal(8, .1, 400)})
        second = pd.DataFrame({'1_ph': rng.normal(9, .1, 400)})
        result = ta.temporal_shift(first, second, ['1_ph'], 60).iloc[0]
        self.assertTrue(result['shift_detected_at_alpha'])
        self.assertAlmostEqual(result['median_shift'], 1., delta=.05)

    def test_acf_recommendation_is_labelled_unvalidated(self):
        series = autoregressive(.9, size=6000)
        result = ta.recommend_from_acf(series, 60)
        self.assertGreater(result['history_minutes'], 0)
        self.assertIn('not a validated', result['note'])

    def test_clean_handles_missing_values_without_shifting_lags(self):
        series = pd.Series([1., np.nan, 3., 4., 5., 6.])
        result = ta.acf(series, 2)
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(result[0], 1.)


if __name__ == '__main__':
    unittest.main()
