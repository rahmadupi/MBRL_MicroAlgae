"""Regression checks for per-cultivation figures and summary."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import feature_analysis as fa


class PerCultivationTests(unittest.TestCase):
    def table(self, cultivations=(11, 14), rows=400):
        rng = np.random.default_rng(5)
        frames = []
        for index, cultivation in enumerate(cultivations):
            frame = pd.DataFrame({
                '1_ph': 8 + index + rng.normal(0, .05, rows),
                '1_do(mg/L)': 4 + index + rng.normal(0, .05, rows),
                'cultivation': cultivation})
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    def test_one_figure_set_per_cultivation(self):
        table = self.table()
        with tempfile.TemporaryDirectory() as folder:
            written = fa.plot_per_cultivation(
                table, ['1_ph', '1_do(mg/L)'],
                {'figure_dir': folder, 'figure_dpi': 50}, max_features=2)
            files = sorted(p.name for p in Path(folder).glob('*.png'))
        self.assertEqual(len(written), 6)
        for cultivation in ('K11', 'K14'):
            for kind in ('feature_histograms', 'feature_qq', 'feature_skewness_direction'):
                self.assertIn(f'{cultivation}_{kind}.png', files)

    def test_figures_are_separated_not_pooled(self):
        table = self.table()
        with tempfile.TemporaryDirectory() as folder:
            fa.plot_per_cultivation(table, ['1_ph'],
                                    {'figure_dir': folder, 'figure_dpi': 50}, max_features=1)
            names = {p.name for p in Path(folder).glob('*.png')}
        self.assertIn('K11_feature_histograms.png', names)
        self.assertIn('K14_feature_histograms.png', names)
        self.assertNotIn('feature_histograms.png', names)

    def test_missing_group_column_is_a_noop(self):
        table = self.table().drop(columns=['cultivation'])
        self.assertEqual(fa.plot_per_cultivation(table, ['1_ph'], {'figure_dir': None}), {})

    def test_summary_reports_shape_per_cultivation(self):
        table = self.table()
        summary = fa.per_cultivation_summary(table, ['1_ph'])
        self.assertEqual(len(summary), 2)
        self.assertEqual(set(summary.cultivation), {'K11', 'K14'})
        # The two runs were built with a one-unit offset, so the means must differ.
        means = summary.set_index('cultivation')['mean']
        self.assertAlmostEqual(means['K14'] - means['K11'], 1., places=1)

    def test_summary_direction_matches_the_sign(self):
        frame = pd.DataFrame({'cultivation': [11] * 300,
                              'x': np.r_[np.linspace(0, 1, 250), np.linspace(1, 20, 50)]})
        summary = fa.per_cultivation_summary(frame, ['x'])
        self.assertEqual(summary.iloc[0].skew_direction, 'right')
        self.assertGreater(summary.iloc[0].skewness, 0)

    def test_original_channels_excludes_metadata_only(self):
        frame = pd.DataFrame({'timestamp': ['x'], 'kultivasi': [11], 'hari_ke': [0],
                              'n_data': [12], '1_ph': [8.], 'Pump1_NaHCO3 (mL)': [0.]})
        self.assertEqual(fa.original_channels(frame), ['1_ph', 'Pump1_NaHCO3 (mL)'])

    def test_all_channels_figure_includes_every_channel(self):
        channels = ['1_cod(mg/L)', '1_ph', '1_tds(ppm)', '2_co2(ppm)', 'Aerator_RU (L/s)',
                    'Lampu (PWM%)']
        frame = pd.DataFrame({c: np.arange(200, dtype=float) for c in channels})
        frame['cultivation'] = 11
        with tempfile.TemporaryDirectory() as folder:
            written = fa.plot_channels_per_cultivation(
                frame, {'figure_dir': folder, 'figure_dpi': 40}, max_columns=4)
            names = [p.name for p in Path(folder).glob('*.png')]
        self.assertEqual(len(written), 1)
        self.assertIn('K11_all_channels_histograms.png', names)

    def test_no_cap_when_max_features_is_none(self):
        frame = self.table().copy()
        for index in range(9):
            frame[f'extra_{index}'] = frame['1_ph'] + index
        columns = ['1_ph'] + [f'extra_{index}' for index in range(9)]
        with tempfile.TemporaryDirectory() as folder:
            fa.plot_per_cultivation(frame, columns, {'figure_dir': folder, 'figure_dpi': 40},
                                    max_features=None)
            names = {p.name for p in Path(folder).glob('*.png')}
        self.assertIn('K11_feature_histograms.png', names)
        self.assertIn('K14_feature_histograms.png', names)

    def test_channel_summary_covers_every_channel_and_run(self):
        channels = ['1_ph', '1_do(mg/L)']
        frames = []
        for cultivation in (11, 14):
            part = pd.DataFrame({c: np.random.default_rng(1).normal(10, 1, 50)
                                 for c in channels})
            part['cultivation'] = cultivation
            frames.append(part)
        summary = fa.channels_per_cultivation_summary(pd.concat(frames, ignore_index=True))
        self.assertEqual(len(summary), 4)
        self.assertEqual(set(summary.channel), set(channels))
        self.assertEqual(set(summary.cultivation), {'K11', 'K14'})

    def test_summary_names_cultivations_without_guessing(self):
        frame = pd.DataFrame({'cultivation': ['K11'] * 20, 'x': np.arange(20.)})
        summary = fa.per_cultivation_summary(frame, ['x'])
        self.assertEqual(summary.iloc[0].cultivation, 'K11')


if __name__ == '__main__':
    unittest.main()
