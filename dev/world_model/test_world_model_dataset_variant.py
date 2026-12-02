"""Regression checks for the original-versus-preprocessed dataset selector."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import world_models as wm


class DatasetVariantTests(unittest.TestCase):
    def config(self, **overrides):
        targets = list(wm.TARGETS) + ['1_tss(mg/L)']
        return {'targets': targets, 'features': list(wm.FEATURES),
                'actions': list(wm.ACTIONS), 'target_transform': 'level',
                'sampling_interval_seconds': 60, 'history_minutes': 60, 'progress_bars': False,
                'target_provenance': dict.fromkeys(targets, 'test'), **overrides}

    def test_default_is_original(self):
        self.assertEqual(wm.dataset_variant_settings({})['variant'], 'original')
        self.assertEqual(wm.dataset_variant_settings(None)['prefix'], '')

    def test_preprocessed_prefix_is_explicit(self):
        settings = wm.dataset_variant_settings({'dataset_variant': 'preprocessed'})
        self.assertEqual(settings['prefix'], 'preprocessed_')
        self.assertFalse(settings['read_only_schema'])

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            wm.dataset_variant_settings({'dataset_variant': 'processed'})

    def test_original_defers_to_load_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_minute(Path(folder), 11)
            frames, reports = wm.load_frames_variant(folder, [11], self.config())
        self.assertIn(11, frames)
        self.assertEqual(reports.iloc[0].file, 'K11_sensor_menit.csv')

    def test_preprocessed_missing_file_names_the_generator(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_minute(Path(folder), 11)
            with self.assertRaises(FileNotFoundError) as context:
                wm.load_frames_variant(folder, [11],
                                       self.config(dataset_variant='preprocessed'))
        self.assertIn('preprocess.py', str(context.exception))

    def test_preprocessed_appends_after_the_frozen_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_preprocessed(Path(folder), 11)
            frames, reports = wm.load_frames_variant(
                folder, [11], self.config(dataset_variant='preprocessed'))
        order = frames[11].attrs['feature_order']
        self.assertEqual(order[:len(wm.FEATURES)], wm.FEATURES)
        self.assertGreater(len(order), len(wm.FEATURES))
        self.assertEqual(frames[11].attrs['frozen_schema_positions'], len(wm.FEATURES))
        self.assertEqual(reports.iloc[0].dataset_variant, 'preprocessed')

    def test_declared_feature_is_reported_when_absent(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_preprocessed(Path(folder), 11)
            with self.assertRaises(ValueError):
                wm.load_frames_variant(
                    folder, [11],
                    self.config(dataset_variant='preprocessed',
                                preprocessed_features=['ph_mean', 'not_a_real_feature']))

    def test_five_second_interval_is_refused_for_preprocessed(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError) as context:
                wm.load_frames_variant(
                    folder, [11],
                    self.config(dataset_variant='preprocessed', sampling_interval_seconds=5))
        self.assertIn('minute grid', str(context.exception))

    def test_schema_accepts_appended_extras(self):
        wm.validate_schema(self.config(features=list(wm.FEATURES) + ['ph_mean', 'ph_iqr']))

    def test_schema_rejects_interleaved_extras(self):
        with self.assertRaises(ValueError):
            wm.validate_schema(self.config(features=['ph_mean'] + list(wm.FEATURES)))

    def test_schema_rejects_duplicate_extras(self):
        with self.assertRaises(ValueError):
            wm.validate_schema(self.config(features=list(wm.FEATURES) + ['ph_mean', 'ph_mean']))

    def test_schema_rejects_repeating_a_frozen_column(self):
        with self.assertRaises(ValueError):
            wm.validate_schema(self.config(features=list(wm.FEATURES) + [wm.FEATURES[0]]))

    def test_schema_still_requires_the_frozen_order(self):
        shuffled = list(wm.FEATURES)
        shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
        with self.assertRaises(ValueError):
            wm.validate_schema(self.config(features=shuffled))

    def test_recursive_rollout_drops_preprocessed_extras(self):
        config = self.config(dataset_variant='preprocessed',
                             neural={'tcn': {'rollout_steps': 15}})
        settings = wm.dataset_variant_settings(config)
        self.assertEqual(settings['requested'], 'preprocessed')
        self.assertEqual(settings['variant'], 'original')
        self.assertTrue(settings['extras_dropped_for_rollout'])
        self.assertIn('cannot refresh', settings['reason'])

    def test_one_step_objective_keeps_preprocessed_extras(self):
        config = self.config(dataset_variant='preprocessed',
                             neural={'tcn': {'rollout_steps': 1, 'rollout_curriculum': []}})
        settings = wm.dataset_variant_settings(config)
        self.assertEqual(settings['variant'], 'preprocessed')
        self.assertFalse(settings['extras_dropped_for_rollout'])

    def test_curriculum_reaching_multiple_steps_drops_extras(self):
        config = self.config(dataset_variant='preprocessed', neural={'tcn': {
            'rollout_steps': 3,
            'rollout_curriculum': [{'start_epoch': 1, 'steps': 1},
                                   {'start_epoch': 2, 'steps': 3}]}})
        self.assertTrue(wm.dataset_variant_settings(config)['extras_dropped_for_rollout'])

    def test_any_arm_with_rollout_triggers_the_drop(self):
        config = self.config(dataset_variant='preprocessed', neural={
            'tcn': {'rollout_steps': 1}, 'pg_ac_tcn': {'rollout_steps': 15}})
        self.assertTrue(wm.dataset_variant_settings(config)['extras_dropped_for_rollout'])

    def test_original_variant_is_never_marked_dropped(self):
        config = self.config(dataset_variant='original',
                             neural={'tcn': {'rollout_steps': 15}})
        settings = wm.dataset_variant_settings(config)
        self.assertEqual(settings['variant'], 'original')
        self.assertFalse(settings['extras_dropped_for_rollout'])

    def test_drop_falls_back_to_the_frozen_schema_width(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write_minute(Path(folder), 11)
            self.write_preprocessed(Path(folder), 11)
            config = self.config(dataset_variant='preprocessed', features=list(wm.FEATURES),
                                 neural={'tcn': {'rollout_steps': 15}})
            frames, reports = wm.load_frames_variant(folder, [11], config)
        frame = frames[11]
        self.assertNotIn('feature_order', frame.attrs)
        self.assertEqual(frame.attrs['dataset_variant'], 'original')
        self.assertTrue(frame.attrs['extras_dropped_for_rollout'])
        self.assertEqual(reports.iloc[0].requested_variant, 'preprocessed')
        json_columns = set(frame.columns)
        self.assertNotIn('ph_mean', json_columns)

    def write_minute(self, folder, cultivation):
        times = pd.date_range('2026-01-01', periods=240, freq='60s')
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({column: rng.normal(10, .5, len(times)) for column in wm.FEATURES})
        frame['timestamp'] = times
        frame['kultivasi'] = cultivation
        frame['hari_ke'] = np.arange(len(times)) // 1440
        frame['n_data'] = 12
        frame.to_csv(folder / f'K{cultivation:02d}_sensor_menit.csv', index=False)

    def write_preprocessed(self, folder, cultivation):
        self.write_minute(folder, cultivation)
        path = folder / f'K{cultivation:02d}_sensor_menit.csv'
        frame = pd.read_csv(path)
        frame['ph_mean'] = frame['1_ph'].rolling(5, min_periods=1).mean()
        frame['ph_iqr'] = 0.
        frame.to_csv(folder / f'preprocessed_K{cultivation:02d}_sensor_menit.csv', index=False)


if __name__ == '__main__':
    unittest.main()
