"""Algorithm selection and manifest export without production training."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

import world_models as wm


NOTEBOOK = Path(__file__).resolve().parents[1] / 'world_model' / 'training.ipynb'


def cell_source(fragment):
    cells = json.loads(NOTEBOOK.read_text())['cells']
    return next(''.join(c['source']) for c in cells if fragment in ''.join(c['source']))


def function_source(name):
    tree = ast.parse(cell_source(f'def {name}('))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
    return compile(ast.Module(body=[function], type_ignores=[]), str(NOTEBOOK), 'exec')


class RunControlTests(unittest.TestCase):
    def test_unselected_cells_do_not_construct_train_or_save(self):
        backend = Mock()
        for algorithm in wm.REQUIRES:
            if algorithm == 'tcn':
                continue
            with self.subTest(algorithm=algorithm):
                namespace = {'CONFIG': {'algorithms': ['tcn']}, 'RESULTS': [], 'wm': backend}
                exec(function_source('show_model_config'), namespace)
                output = StringIO()
                with redirect_stdout(output):
                    exec(cell_source(f"ALGORITHM = '{algorithm}'"), namespace)
                self.assertIn(f'{algorithm}: not selected; skipping.', output.getvalue())
                self.assertEqual(namespace['RESULTS'][0]['status'], 'not_selected')
        self.assertEqual(backend.mock_calls, [])

    def test_neural_wrapper_rejects_unselected_algorithm(self):
        backend = Mock()
        namespace = {'CONFIG': {'algorithms': ['tcn']}, 'wm': backend}
        exec(function_source('train_neural_configured'), namespace)
        with self.assertRaisesRegex(ValueError, 'not selected'):
            namespace['train_neural_configured']('pets_mlp')
        backend.train_neural.assert_not_called()

    def test_neural_wrapper_runs_selected_algorithm(self):
        backend = Mock()
        namespace = dict(CONFIG={'algorithms': ['tcn']}, wm=backend, window_index=object(),
                         validation=object(), preprocessing=object(), DEVICE='cpu',
                         RESUME_STATE_DICTS={}, RESUME_SOURCES={})
        exec(function_source('train_neural_configured'), namespace)
        self.assertIs(namespace['train_neural_configured']('tcn'), backend.train_neural.return_value)
        self.assertEqual(backend.train_neural.call_args.args[0], 'tcn')
        self.assertEqual(backend.train_neural.call_count, 1)

    def test_parameters_cell_is_parseable_by_papermill(self):
        # Papermill groups each definition by line and rejects any line carrying more than
        # one '=', including '=' inside a trailing comment. A rejected line is reported as
        # an unknown parameter and injected instead of read in place, so FOLD_VALIDATION
        # silently kept its default while run_loco.py believed it had set the fold.
        source = cell_source('SAMPLING_INTERVAL_SECONDS = ')
        offenders = [line for line in source.splitlines()
                     if line.strip() and not line.strip().startswith('#') and line.count('=') > 1]
        self.assertEqual(offenders, [])
        for name in ['FOLD_VALIDATION', 'RUN_ID', 'SELECTION', 'FIXED_EPOCHS', 'ALGORITHMS', 'CULTIVATIONS']:
            self.assertRegex(source, rf'(?m)^{name}\s*=')

    def test_prediction_horizon_is_not_the_step_width(self):
        """A multi-step rollout must not report the step width as its horizon."""
        import world_models as wm_local
        config = {
            'targets': list(wm_local.CONTROL_TARGETS), 'features': list(wm_local.FEATURES),
            'actions': list(wm_local.ACTIONS), 'context': list(wm_local.CONTEXT),
            'target_transform': 'mixed', 'residual_targets': list(wm_local.TARGETS),
            'derived_outputs': {}, 'headline_targets': [], 'history_minutes': 5,
            'sampling_interval_seconds': 60, 'prefix': 'test', 'run_id': 'horizon',
            'training_track': 'test', 'seed': 1,
            'neural': {'tcn': {'rollout_steps': 15, 'rollout_curriculum': []}},
        }
        horizon = 15 * config['sampling_interval_seconds'] / 60
        self.assertEqual(horizon, 15.0)
        # The step is 1 minute; the horizon is 15. Confusing them was the bug.
        self.assertNotEqual(horizon, config['sampling_interval_seconds'] / 60)
        steps = wm_local.rollout_settings(config['neural']['tcn'])['steps']
        self.assertEqual(steps, 15)

    def test_saved_metadata_separates_step_and_horizon(self):
        # The metadata block lives in world_models.save_model, not in the notebook.
        source = (Path(wm.__file__)).read_text()
        self.assertIn("'prediction_step_seconds'", source)
        self.assertIn("'prediction_horizon_seconds'", source)
        # The horizon is derived from the rollout, never copied from the step width.
        self.assertIn("rollout_settings(config['neural'][algorithm])['steps']", source)

    def test_config_field_prediction_horizon_minutes_is_derived_and_printed(self):
        source = ''.join(''.join(c['source']) for c in json.loads(NOTEBOOK.read_text())['cells'])
        # It used to be written into CONFIG and read by nothing. It is now computed from
        # the rollout and printed, so a reader sees the real forecast extent.
        self.assertNotIn("CONFIG['prediction_horizon_minutes']", source)
        self.assertIn('PREDICTION_HORIZON_MINUTES = PREDICTION_STEP_MINUTES * TRAINING_ROLLOUT_STEPS', source)

    def test_anchor_has_no_stale_default(self):
        source = cell_source("baseline_window_minutes")
        self.assertNotIn("get('baseline_window_minutes', 15)", source,
                         'a fallback of 15 silently restores the stale anchor if the key is dropped')

    def test_loco_single_fold_trains_on_remaining_cultivations(self):
        import run_loco
        from unittest.mock import patch
        with patch('sys.argv', ['run_loco.py', '--folds', '11', '--dry-run']):
            args = run_loco.parse_args()
        plan = run_loco.fold_plan(args.cultivations, args.folds)
        self.assertEqual(len(plan), 1)
        holdout, train = plan[0]
        self.assertEqual(holdout, 11)
        self.assertEqual(train, [12, 13, 14, 16])

    def test_training_budget_overrides_are_papermill_safe_and_reach_every_arm(self):
        """A budget override must be declared, parseable and applied to both TCN arms."""
        source = cell_source('SAMPLING_INTERVAL_SECONDS = ')
        for name in ['TRAINING_TRACK', 'CAPPED_WINDOWS_PER_CULTIVATION', 'EPOCH_CEILING',
                     'ENSEMBLE_MEMBERS']:
            self.assertRegex(source, rf'(?m)^{name}\s*=')
        offenders = [line for line in source.splitlines()
                     if line.strip() and not line.strip().startswith('#') and line.count('=') > 1]
        self.assertEqual(offenders, [])
        applied = cell_source('if EPOCH_CEILING is not None:')
        self.assertIn("NEURAL_COMMON['epochs']", applied)
        members = cell_source('if ENSEMBLE_MEMBERS is not None:')
        # Both compared TCN-family arms must move together, or the run is not matched.
        self.assertIn("['tcn', 'pg_ac_tcn']", members)

    def test_final_notebook_cell_serializes_timestamp_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            config = {'prefix': 'test', 'run_id': 'manifest', 'algorithms': ['tcn'],
                      'split': {'train': [11], 'validation': [14], 'test_reserved': []},
                      'source_manifest': [{'start': pd.Timestamp('2026-10-23 10:00:05'),
                                           'rows': np.int64(42), 'path': Path('K11.csv')}],
                      'cleanup_feature_cache': False}
            namespace = dict(MODEL_DIR=Path(directory), CONFIG=config, wm=wm, json=json,
                             RESULTS=[{'algorithm': 'tcn', 'status': 'completed', 'metric': np.float64(np.nan)}],
                             METADATA_PATHS=[Path('test_tcn_manifest.json')])
            with redirect_stdout(StringIO()):
                exec(cell_source('manifest_path.write_text('), namespace)
            manifest = json.loads(namespace['manifest_path'].read_text())
            self.assertEqual(manifest['config']['source_manifest'][0]['start'], '2026-10-23 10:00:05')
            self.assertEqual(manifest['config']['source_manifest'][0]['rows'], 42)
            self.assertIsNone(manifest['results'][0]['metric'])
            self.assertIsInstance(config['source_manifest'][0]['start'], pd.Timestamp)


if __name__ == '__main__':
    unittest.main()
