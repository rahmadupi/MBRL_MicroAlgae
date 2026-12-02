"""Regression checks for treatment-response analysis."""

import unittest

import numpy as np
import pandas as pd

import treatment_analysis as ta


class TreatmentAnalysisTests(unittest.TestCase):
    def test_constant_action_is_reported_as_no_variation(self):
        frame = pd.DataFrame({'Aerator_RU (L/s)': np.full(100, .0357),
                              'Lampu (PWM%)': np.r_[np.full(90, 90.), np.full(10, 95.)]})
        result = ta.treatment_evidence_summary(
            frame, ['Aerator_RU (L/s)', 'Lampu (PWM%)'], []).set_index('action')
        self.assertTrue(result.loc['Aerator_RU (L/s)', 'constant'])
        self.assertFalse(result.loc['Aerator_RU (L/s)', 'variation_available'])
        self.assertTrue(result.loc['Lampu (PWM%)', 'variation_available'])

    def test_single_fixed_dose_reports_contrast_not_a_gradient(self):
        rng = np.random.default_rng(1)
        driver = pd.Series(np.zeros(400))
        driver.iloc[[10, 50, 90, 130]] = .77
        response = pd.Series(rng.normal(9., .05, 400))
        response.iloc[[10, 50, 90, 130]] += .3
        result = ta.dose_response(driver, response, 'NaHCO3', '1_ph')
        self.assertEqual(result['form'], 'single fixed dose: no dose-response curve, contrast only')
        self.assertEqual(result['distinct_doses'], 1)
        self.assertGreater(result['mean_difference'], .1)
        self.assertNotIn('pearson', result, 'a correlation is undefined at one dose')

    def test_graduated_doses_report_correlation(self):
        rng = np.random.default_rng(2)
        driver = pd.Series(np.zeros(400))
        positions = np.arange(0, 360, 6)[:60]
        driver.iloc[positions] = np.r_[np.full(20, .5), np.full(20, 1.), np.full(20, 2.)]
        response = pd.Series(rng.normal(0, .01, 400)) + .5 * driver
        result = ta.dose_response(driver, response, 'NaHCO3', '1_ph')
        self.assertEqual(result['form'], 'gradient available')
        self.assertGreater(result['pearson'], .9)

    def test_insufficient_exposures_are_reported(self):
        driver = pd.Series(np.zeros(100))
        driver.iloc[5] = .7
        result = ta.dose_response(driver, pd.Series(np.arange(100.)), 'x', 'y')
        self.assertEqual(result['form'], 'insufficient exposures')

    def test_cofiring_actuators_are_not_declared_separable(self):
        first = pd.Series(np.zeros(200))
        second = pd.Series(np.zeros(200))
        second.iloc[[1, 2, 3, 4]] = .5
        first.iloc[[1, 2, 3, 4]] = .5
        result = ta.interaction_check(first, second, None, '1_ph')
        self.assertFalse(result['separable'])
        self.assertAlmostEqual(result['cofire_share'], 1.)
        self.assertIn('cannot separate', result['note'])

    def test_isolated_activations_allow_only_a_coarse_contrast(self):
        first = pd.Series(np.zeros(200))
        second = pd.Series(np.zeros(200))
        first.iloc[[10, 40, 70, 100]] = .5
        second.iloc[[20, 60, 80, 120]] = .5
        result = ta.interaction_check(first, second, None, '1_ph')
        self.assertEqual(result['cofire_count'], 0)
        self.assertTrue(result['separable'])

    def test_one_sided_actuator_is_not_separable(self):
        first = pd.Series(np.zeros(200))
        second = pd.Series(np.zeros(200))
        first.iloc[[10, 40, 70, 100]] = .5
        second.iloc[60] = .5
        result = ta.interaction_check(first, second, None, '1_ph')
        self.assertFalse(result['separable'])
        self.assertIn('almost never fires alone', result['note'])

    def test_response_delay_is_flagged_when_the_surface_is_flat(self):
        driver = pd.Series(np.zeros(600))
        driver.iloc[[50, 150, 250, 350]] = 1.
        smooth = pd.Series(np.linspace(0, 1, 600))
        result = ta.response_delay(driver, smooth, 30, 60)
        self.assertFalse(result['delay_identified'])
        self.assertIn('not identified', result['note'])

    def test_response_delay_finds_a_planted_lag(self):
        rng = np.random.default_rng(3)
        driver = pd.Series(np.zeros(800))
        driver.iloc[[100, 300, 500, 700]] = 1.
        response = pd.Series(rng.normal(0, .01, 800))
        response.iloc[[105, 305, 505, 705]] += 1.
        response = response.rolling(5, min_periods=1).mean()
        result = ta.response_delay(driver, response, 20, 60)
        self.assertLessEqual(result['best_lag_minutes'], 7 * 60)

    def test_response_delay_needs_enough_events(self):
        driver = pd.Series(np.zeros(300))
        driver.iloc[5] = 1.
        self.assertIn('too few', ta.response_delay(driver, pd.Series(np.arange(300.)), 10, 60)['note'])

    def test_response_forms_are_classified(self):
        driver = pd.Series(np.linspace(0, 10, 400))
        self.assertEqual(ta.nonlinearity_check(driver, driver, 'x')['form'], 'linear')
        self.assertEqual(ta.nonlinearity_check(driver, driver ** 2, 'x')['form'], 'curved')
        self.assertEqual(ta.nonlinearity_check(driver, driver.pow(.5), 'x')['form'], 'curved')
        self.assertEqual(ta.nonlinearity_check(driver, np.cos(driver), 'x')['form'],
                         'non-monotone')

    def test_form_is_not_presented_as_mechanism(self):
        driver = pd.Series(np.linspace(0, 10, 400))
        result = ta.nonlinearity_check(driver, driver ** 2, 'x')
        self.assertIn('no mechanism or causality', result['note'])

    def test_correlation_is_never_labelled_causal(self):
        driver = pd.Series(np.zeros(200))
        driver.iloc[::20] = 1.
        result = ta.dose_response(driver, pd.Series(np.arange(200.)), 'x', 'y')
        self.assertIn('not a causal treatment effect', result['note'])
        self.assertIn('were not randomised', ta.__doc__)


if __name__ == '__main__':
    unittest.main()
