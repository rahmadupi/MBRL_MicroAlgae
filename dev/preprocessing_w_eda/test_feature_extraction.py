"""Regression checks for physically-typed feature extraction, independent of source datasets."""

import unittest

import numpy as np
import pandas as pd

import feature_extraction as fx


class FeatureExtractionTests(unittest.TestCase):
    def frame(self, interval=5, minutes=60, pumps=True, lamp_levels=(0., 50., 100.)):
        periods = int(minutes * 60 / interval)
        times = pd.date_range('2026-01-01', periods=periods, freq=f'{interval}s')
        rng = np.random.default_rng(11)
        frame = pd.DataFrame({
            'timestamp': times,
            '1_ph': 7 + rng.normal(0, .01, periods),
            '1_do(mg/L)': 5 + rng.normal(0, .01, periods),
            '2_temp(C)': 30 + rng.normal(0, .01, periods),
            'biomassa_estimasi(g/L)': 1 + .5 * np.linspace(0, 1, periods),
            'Pump1_NaHCO3 (mL)': 0.,
            'Aerator_RU (L/s)': .0357,
            'Lampu (PWM%)': np.tile(np.array(lamp_levels), periods // len(lamp_levels)),
        })
        frame['Lampu (PWM%)'] = frame['Lampu (PWM%)'].iloc[:periods].to_numpy()
        if pumps and periods >= 3:
            frame.loc[[1, periods - 2], 'Pump1_NaHCO3 (mL)'] = [.77, 1.54]
        return frame

    def test_window_count_and_schema_are_stable(self):
        frame = self.frame(interval=60)
        expected = [n for channel, (_, _, cols) in fx.feature_specs().items()
                    if channel in frame.columns for n in cols]
        for interval in (5, 60):
            table = fx.extract_features(self.frame(interval=interval), interval, 60)
            self.assertEqual(len(table), 1)
            self.assertEqual(list(table.columns), expected)
            self.assertFalse(table.columns.duplicated().any())
            self.assertEqual(table.attrs['samples_per_window'], int(60 * 60 / interval))

    def test_families_are_not_interchangeable(self):
        names = {n for _, _, cols in fx.feature_specs().values() for n in cols}
        for pump in ('nahco3', 'molasses', 'inoculum'):
            self.assertIn(f'{pump}_total_dose', names)
            self.assertNotIn(f'{pump}_mean', names)
            self.assertNotIn(f'{pump}_std', names)
        for held in ('aerator', 'lamp'):
            self.assertIn(f'{held}_duty_cycle', names)
            self.assertNotIn(f'{held}_total_dose', names)
        self.assertIn('biomass_growth_rate_per_hour', names)
        self.assertNotIn('biomass_median', names)

    def test_pump_dose_is_summed_and_counted_not_averaged(self):
        frame = self.frame(interval=60)
        table = fx.extract_features(frame, 60, 60)
        row = table.iloc[0]
        self.assertAlmostEqual(row['nahco3_total_dose'], .77 + 1.54, places=10)
        self.assertEqual(row['nahco3_activation_count'], 2)
        self.assertAlmostEqual(row['nahco3_duty_cycle'], 2 / 60, places=10)
        self.assertAlmostEqual(row['nahco3_activation_minutes'], 2., places=10)
        self.assertAlmostEqual(row['nahco3_mean_dose_per_activation'], (.77 + 1.54) / 2, places=10)

    def test_consecutive_nonzero_rows_are_one_activation(self):
        frame = self.frame(interval=60)
        frame['Pump1_NaHCO3 (mL)'] = 0.
        frame.loc[[20, 21, 22], 'Pump1_NaHCO3 (mL)'] = .5
        table = fx.extract_features(frame, 60, 60)
        self.assertEqual(table.iloc[0]['nahco3_activation_count'], 1)
        self.assertAlmostEqual(table.iloc[0]['nahco3_activation_minutes'], 3.)

    def test_zero_dose_window_has_no_per_activation_mean(self):
        table = fx.extract_features(self.frame(interval=60, pumps=False), 60, 60)
        self.assertEqual(table.iloc[0]['nahco3_total_dose'], 0.)
        self.assertEqual(table.iloc[0]['nahco3_activation_count'], 0)
        self.assertTrue(np.isnan(table.iloc[0]['nahco3_mean_dose_per_activation']))

    def test_held_settings_report_duty_cycle_and_intensity(self):
        table = fx.extract_features(self.frame(interval=60), 60, 60)
        row = table.iloc[0]
        self.assertAlmostEqual(row['lamp_duty_cycle'], 2 / 3, places=10)
        self.assertAlmostEqual(row['lamp_mean_intensity'], 50., places=10)
        self.assertAlmostEqual(row['aerator_duty_cycle'], 1., places=10)
        self.assertAlmostEqual(row['aerator_mean_intensity'], .0357, places=10)

    def test_high_moments_are_gated_by_sample_count(self):
        minute_window = fx.extract_features(self.frame(interval=5), 5, 1)
        self.assertEqual(minute_window.attrs['samples_per_window'], 12)
        self.assertFalse(minute_window.attrs['high_moment_available'])
        for column in [c for c in minute_window.columns
                       if c.endswith(('_skewness', '_kurtosis'))]:
            self.assertTrue(minute_window[column].isna().all())
        wide = fx.extract_features(self.frame(interval=5), 5, 60)
        self.assertTrue(wide.attrs['high_moment_available'])
        self.assertTrue(wide['ph_skewness'].notna().all())
        self.assertTrue(wide['ph_kurtosis'].notna().all())

    def test_declared_interval_must_match_file_cadence(self):
        frame = self.frame(interval=5)
        with self.assertRaises(ValueError):
            fx.extract_features(frame, 60, 60)

    def test_no_complete_window_is_an_error_not_an_empty_table(self):
        frame = self.frame(interval=60, minutes=30)
        with self.assertRaises(ValueError):
            fx.extract_features(frame, 60, 60)

    def test_partial_windows_can_be_retained_explicitly(self):
        frame = self.frame(interval=60, minutes=90)
        strict = fx.extract_features(frame, 60, 60)
        loose = fx.extract_features(frame, 60, 60, drop_incomplete=False)
        self.assertEqual(len(strict), 1)
        self.assertEqual(len(loose), 2)

    def test_segments_are_never_crossed(self):
        frame = self.frame(interval=60, minutes=120)
        frame = pd.concat([frame.iloc[:60], frame.iloc[120:]], ignore_index=True)
        table = fx.extract_features(frame, 60, 60)
        self.assertEqual(len(table), 1)

    def test_derived_channels_are_reported(self):
        table = fx.extract_features(self.frame(interval=60), 60, 60)
        self.assertIn('biomassa_estimasi(g/L)', table.attrs['derived_channels'])
        provenance = fx.feature_provenance()
        self.assertTrue(provenance.loc[provenance.feature.eq('biomass_mean'),
                                       'derived_source'].all())
        self.assertFalse(provenance.loc[provenance.feature.eq('ph_mean'),
                                        'derived_source'].any())

    def test_slope_is_per_hour(self):
        periods = 60
        frame = self.frame(interval=60)
        frame['1_ph'] = np.arange(periods, dtype=float)
        table = fx.extract_features(frame, 60, 60)
        self.assertAlmostEqual(table.iloc[0]['ph_slope'], 60., places=6)
        self.assertAlmostEqual(table.iloc[0]['ph_delta'], 59., places=6)


if __name__ == '__main__':
    unittest.main()
