"""Notebook imports must refresh stale helpers and resolve this project's files."""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
SHARED = ROOT / 'dev' / 'world_model'
HELPERS = ('world_model_protocol', 'world_models', 'world_model_plots')


class NotebookImportTests(unittest.TestCase):
    def check_imports(self, cached_from_project):
        for name in ('training', 'evaluation'):
            with self.subTest(notebook=name):
                notebook = json.loads((ROOT / 'dev' / 'world_model' / f'{name}.ipynb').read_text())
                source = ''.join(next(c['source'] for c in notebook['cells']
                                      if c['cell_type'] == 'code' and 'def locate_root' in ''.join(c['source'])))
                tree = ast.parse(source)
                start = next(i for i, node in enumerate(tree.body)
                             if isinstance(node, ast.Assign) and any(
                                 isinstance(target, ast.Name) and target.id == 'PROJECT_ROOT'
                                 for target in node.targets))
                # Run the exact import bootstrap without unrelated plotting/package displays.
                stop = next(i for i, node in enumerate(tree.body[start:], start)
                            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                            and isinstance(node.value.func, ast.Name) and node.value.func.id == 'display')
                bootstrap = ast.Module(body=tree.body[start:stop], type_ignores=[])
                stale = {}
                for helper in HELPERS:
                    module = ModuleType(helper)
                    module.__file__ = str((SHARED if cached_from_project else Path('/tmp/other_project')) / f'{helper}.py')
                    stale[helper] = module
                namespace = {'Path': Path, 'sys': sys, 'locate_root': lambda: ROOT,
                             'importlib': __import__('importlib')}
                with patch.dict(sys.modules, stale), patch.object(sys, 'path', list(sys.path)):
                    with redirect_stdout(StringIO()):
                        exec(compile(bootstrap, str(ROOT / name), 'exec'), namespace)
                    wm, wp = namespace['wm'], namespace['wp']
                    self.assertEqual(Path(wm.__file__).resolve(), SHARED / 'world_models.py')
                    self.assertEqual(Path(wp.__file__).resolve(), SHARED / 'world_model_protocol.py')
                    self.assertIs(wm.wp, wp)
                    self.assertEqual(len(wm.CONTROL_TARGETS), 12)
                    self.assertEqual(wp.PRIORITIES, ['1_ph', '1_cod(mg/L)', '1_bod(mg/L)',
                                                     '1_do(mg/L)', '1_nh3(mg/L)'])
                    self.assertTrue(callable(wp.training_starts))
                    self.assertTrue(callable(wm.train_neural))
                    if name == 'evaluation':
                        plots = namespace['refresh_local_helper']('world_model_plots')
                        self.assertTrue(callable(plots.priority_comparison))
                    self.assertNotIn('wm.wp.', ''.join(''.join(cell['source']) for cell in notebook['cells']))

    def test_cached_older_local_helpers_are_refreshed(self):
        self.check_imports(cached_from_project=True)

    def test_cached_helpers_from_another_project_are_replaced(self):
        self.check_imports(cached_from_project=False)

    def test_metric_comparison_figures_render_from_existing_reports(self):
        try:
            import matplotlib
            matplotlib.use('Agg')
            import world_model_plots as plots
        except ImportError as error:
            self.skipTest(f'Plotting dependencies are unavailable: {error}')
        import numpy as np
        import pandas as pd
        import tempfile

        targets = ['1_ph', '1_do(mg/L)']
        rows = []
        for algorithm, scale in [('reference_baseline', 1.0), ('tcn', .8), ('ridge', .7)]:
            for target in targets:
                rows.append({'algorithm': algorithm, 'target': target,
                             'MAE': scale, 'RMSE': scale * 2,
                             'baseline_skill': 1 - scale, 'anchor_skill': 1 - scale * .9})
        rows.append({'algorithm': 'grey_box', 'target': '1_do(mg/L)',
                     'MAE': .4, 'RMSE': .9, 'baseline_skill': .2, 'anchor_skill': .25})
        points = pd.DataFrame(rows)
        np.testing.assert_allclose(plots.metric_values(points, 'MSE'), points.RMSE ** 2)

        recursive = pd.DataFrame([
            {'algorithm': algorithm, 'target': target, 'group': 'all_readings',
             'prediction_status': 'valid', 'horizon_minutes': horizon,
             'MAE': scale * horizon, 'RMSE': scale * horizon * 2}
            for algorithm, scale in [('reference_baseline', 1.0), ('tcn', .8)]
            for target in targets for horizon in (1., 5.)])
        uncertainty = pd.DataFrame([
            {'algorithm': 'tcn', 'target': target,
             'marginal_NLL_native_units': .5, 'mean_interval_width_native_units': 1.2}
            for target in targets])

        with tempfile.TemporaryDirectory() as directory:
            options = {'dpi': 35, 'show': False}
            for metric in ('MAE', 'RMSE', 'MSE'):
                plots.target_metric_comparison(points, targets, metric, 'synthetic test', directory, options)
                plots.recursive_target_metric_curves(recursive, targets, metric,
                                                     'synthetic test', directory, options)
            for metric in ('baseline_skill', 'anchor_skill'):
                plots.target_skill_heatmap(points, targets, metric, 'synthetic test', directory, options)
            for metric in ('marginal_NLL_native_units', 'mean_interval_width_native_units'):
                plots.target_metric_comparison(uncertainty, targets, metric,
                                               'synthetic test', directory, options)
            expected = [
                '10_target_mae_comparison.png', '10_target_rmse_comparison.png',
                '10_target_mse_comparison.png', '13_target_baseline_skill_heatmap.png',
                '13_target_anchor_skill_heatmap.png', '15_recursive_target_mae_curves.png',
                '15_recursive_target_rmse_curves.png', '15_recursive_target_mse_curves.png',
                '10_target_marginal_nll_comparison.png', '10_target_interval_width_comparison.png',
            ]
            self.assertTrue(all((Path(directory) / filename).is_file() for filename in expected))


if __name__ == '__main__':
    unittest.main()
