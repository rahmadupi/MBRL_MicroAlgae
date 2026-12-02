"""Physics-bound penalty units/gradients and the matched five-member PG-AC-TCN ensemble.

Two things are checked here that the rest of the suite does not cover:

1. The optional bound penalty, which is inactive in every reported configuration. The
   tests fix its contract so activating it later cannot silently compare native-unit
   bounds against standardized-delta outputs.
2. PG-AC-TCN's five-member construction, matched settings, checkpoint round trip,
   ensemble uncertainty and causal action/history alignment.
"""

import ast
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np

import world_models as wm
from test_world_model_protocol import example_frame
import test_world_model_rollout_training as rollout_fixtures

TARGET = wm.CONTROL_TARGETS[0]


def physics_preprocessing(targets=None, **extra):
    """Minimal fitted-preprocessing dict for the penalty in isolation."""
    targets = targets or [TARGET]
    features = list(wm.FEATURES)
    return {**{'features': features, 'targets': targets, 'residual_targets': targets,
               'target_transform': 'delta', 'derived_outputs': {},
               'input_mean': [0.] * len(features), 'input_scale': [1.] * len(features),
               'delta_mean': [0.] * len(targets), 'delta_scale': [10.] * len(targets),
               'training_level_std': [10.] * len(targets)}, **extra}


class PhysicsBoundPenaltyTests(unittest.TestCase):
    """The penalty is inactive by default and only acts on explicitly configured bounds."""

    def setUp(self):
        if wm.torch is None:
            self.skipTest('PyTorch unavailable')
        self.prep = physics_preprocessing()
        self.history = wm.torch.zeros(1, 4, len(wm.FEATURES))
        self.history[:, -1, self.prep['features'].index(TARGET)] = 50.

    def penalty(self, delta, limits, weight=1., targets=None):
        mean = wm.torch.tensor([[delta]], dtype=wm.torch.float32)
        return wm.physics_bound_penalty(mean, self.history, physics_preprocessing(targets),
                                        {'physics_loss_weight': weight, 'physics_bounds': {'%s' % TARGET: limits}})

    def test_unconfigured_penalty_is_exactly_zero_and_not_a_tensor_constant_to_be_summed(self):
        mean = wm.torch.zeros(3, len(wm.TARGETS))
        value = wm.physics_bound_penalty(mean, wm.torch.zeros(3, 4, len(wm.FEATURES)),
                                          physics_preprocessing(list(wm.TARGETS)),
                                          {'physics_loss_weight': 0., 'physics_bounds': {}})
        self.assertEqual(float(value), 0.)
        # A zero weight must also zero a configured bound.
        value = wm.physics_bound_penalty(mean, wm.torch.zeros(3, 4, len(wm.FEATURES)),
                                          physics_preprocessing(list(wm.TARGETS)),
                                          {'physics_loss_weight': 0., 'physics_bounds': {TARGET: {'minimum': 99.}}})
        self.assertEqual(float(value), 0.)

    def test_predictions_inside_a_bound_incur_no_penalty(self):
        # Anchor is 50; delta_scale 10, so this standardized delta predicts a level of 60.
        self.assertEqual(float(self.penalty(1., {'minimum': 55., 'maximum': 65.})), 0.)
        self.assertEqual(float(self.penalty(-1., {'minimum': 40., 'maximum': 45.})), 0.)

    def test_violations_incur_a_finite_positive_penalty_in_native_units(self):
        # Level 60 against a maximum of 55 violates by 5 native units; /training_level_std
        # 10 -> 0.5 standardized, squared -> 0.25. The bound is native, the penalty
        # standardized by the target's own level spread, exactly like the point term.
        self.assertAlmostEqual(float(self.penalty(1., {'maximum': 55.})), 0.25, places=6)
        self.assertAlmostEqual(float(self.penalty(1., {'minimum': 70.})), 1.0, places=6)

    def test_penalty_is_quadratic_in_the_violation(self):
        near = float(self.penalty(.1, {'maximum': 50.}))   # level 51 -> 1 unit
        far = float(self.penalty(.2, {'maximum': 50.}))    # level 52 -> 2 units
        self.assertAlmostEqual(far, 4 * near, places=6)

    def test_penalty_anchors_on_the_configured_trailing_mean_not_the_last_reading(self):
        """A bound must bound the quantity the loss predicts, at any anchor length."""
        prep = {**physics_preprocessing(), 'baseline_window_steps': 15}
        history = wm.torch.zeros(1, 15, len(wm.FEATURES))
        column = prep['features'].index(TARGET)
        history[0, :, column] = wm.torch.arange(15.)          # trailing mean 7, last 14
        self.assertAlmostEqual(float(wm.history_anchor(history, 15)[0, column]), 7., places=5)
        # A minimum of 100 must be violated by 93 (the real anchor), not by 86.
        penalty = wm.physics_bound_penalty(wm.torch.zeros(1, 1), history, prep,
                                           {'physics_loss_weight': 1.,
                                            'physics_bounds': {TARGET: {'minimum': 100.}}})
        self.assertAlmostEqual(float(penalty), (100. - 7.) ** 2 / 100., places=4)

    def test_unconfigured_targets_are_unaffected_by_a_configured_one(self):
        targets = [TARGET, wm.CONTROL_TARGETS[1]]
        prep = physics_preprocessing(targets)
        mean = wm.torch.tensor([[1., 5.]], dtype=wm.torch.float32)
        bare = wm.physics_bound_penalty(mean, self.history, prep, {'physics_loss_weight': 1.,
                                                                   'physics_bounds': {}})
        self.assertEqual(float(bare), 0.)
        only_first = wm.physics_bound_penalty(mean, self.history, prep, {
            'physics_loss_weight': 1., 'physics_bounds': {TARGET: {'maximum': 55.}}})
        # The second target's deliberately extreme delta is excluded from the mean.
        self.assertAlmostEqual(float(only_first), 0.25, places=6)

    def test_gradient_reaches_the_model_only_through_the_bound(self):
        class Delta(wm.nn.Module):
            def __init__(self):
                super().__init__()
                self.theta = wm.nn.Parameter(wm.torch.tensor(1.))

            def forward(self, sequence, extra):
                mean = self.theta.expand(len(sequence), 1)
                return mean, wm.torch.zeros_like(mean)

        model = Delta()
        mean, _ = model(self.history, wm.torch.zeros(1, 1))
        weight = 2.
        loss = weight * wm.physics_bound_penalty(mean, self.history, self.prep,
                                                 {'physics_loss_weight': 1.,
                                                  'physics_bounds': {TARGET: {'maximum': 55.}}})
        loss.backward()
        # d/dtheta 2 * ((theta*10 - 5)/10)^2 at theta=1 -> 2 * 2 * 0.5 * 1 = 2.
        self.assertAlmostEqual(model.theta.grad.item(), 2., places=5)
        self.assertAlmostEqual(float(loss.detach()), weight * 0.25, places=6)

    def test_malformed_or_unit_inconsistent_bounds_fail_clearly(self):
        prep = physics_preprocessing()
        cases = {
            'nonzero weight without bounds': {'physics_loss_weight': 1., 'physics_bounds': {}},
            'negative weight': {'physics_loss_weight': -.1, 'physics_bounds': {}},
            'non-finite weight': {'physics_loss_weight': np.nan, 'physics_bounds': {}},
            'boolean weight': {'physics_loss_weight': True, 'physics_bounds': {}},
            'bounds not a mapping': {'physics_loss_weight': 1., 'physics_bounds': [('1_ph', 7.)]},
            'undeclared target': {'physics_loss_weight': 1., 'physics_bounds': {'not_a_target': {'minimum': 1.}}},
            'empty limits': {'physics_loss_weight': 1., 'physics_bounds': {TARGET: {}}},
            'unknown key': {'physics_loss_weight': 1., 'physics_bounds': {TARGET: {'lowest': 1.}}},
            'non-finite limit': {'physics_loss_weight': 1., 'physics_bounds': {TARGET: {'minimum': np.inf}}},
            'boolean limit': {'physics_loss_weight': 1., 'physics_bounds': {TARGET: {'maximum': True}}},
            'inverted limits': {'physics_loss_weight': 1., 'physics_bounds': {TARGET: {'minimum': 9., 'maximum': 1.}}},
        }
        for label, settings in cases.items():
            with self.subTest(case=label):
                with self.assertRaises(ValueError):
                    wm.validate_physics_settings(settings, prep)
        # The shipped default validates and stays inactive.
        wm.validate_physics_settings({'physics_loss_weight': 0., 'physics_bounds': {}}, prep)


@unittest.skipIf(wm.torch is None, 'PyTorch unavailable')
class MatchedPGACTests(unittest.TestCase):
    """Five-member PG-AC-TCN must match TCN's budget and expose real disagreement."""

    def setUp(self):
        wm.torch.set_num_threads(1)

    def fixture(self, interval=5, members=2):
        config, frame, _, _, _ = rollout_fixtures.RolloutTrainingTests().fixture(interval)
        config['features'] = wm.FEATURES.copy()
        config['residual_targets'] = wm.TARGETS.copy()
        config['targets'] = wm.CONTROL_TARGETS.copy()
        neural = {'epochs': 1, 'patience': 1, 'batch_size': 8, 'learning_rate': .001,
                  'hidden_size': 4, 'dilations': [1, 2], 'head_dropout': 0.,
                  'loss': 'normalized_mse_plus_nll', 'nll_weight': .01,
                  'rollout_steps': 1, 'rollout_curriculum': [], 'rollout_checkpointing': False,
                  'members': members, 'head_layout': 'dedicated',
                  'physics_loss_weight': 0., 'physics_bounds': {},
                  'include_initial_checkpoint': True, 'initialization': 'reference'}
        config['neural'] = {name: dict(neural) for name in ['tcn', 'pg_ac_tcn']}
        index = wm.WindowIndex({11: frame}, config, 8)
        prep = wm.fit_preprocessing(index, {11: frame})
        raw, _ = wm.raw_windows({14: example_frame(64, interval, 14)}, config, 4)
        return config, frame, index, prep, wm.transform(raw, prep)

    def test_five_member_architecture_matches_tcn_shared_settings(self):
        config, _, _, _, _ = self.fixture(members=5)
        tcn, pgac = wm.make_architecture('tcn', config), wm.make_architecture('pg_ac_tcn', config)
        # Same data contract, width, members and heads; the distinct PG-AC-TCN components
        # are present as separate submodules rather than a copied TCN option.
        self.assertEqual(pgac['members'] if 'members' in pgac else 5, 5)
        self.assertEqual((pgac['hidden_size'], pgac['head_layout']), (tcn['hidden_size'], tcn['head_layout']))
        self.assertEqual((pgac['outputs'], pgac['input_channels']), (tcn['outputs'], tcn['input_channels']))
        self.assertEqual(pgac['uncertainty_mode'], tcn['uncertainty_mode'])
        self.assertEqual(pgac['uncertainty_mode'], 'ensemble_std')
        self.assertFalse(pgac['latest_sensor_to_head'])
        self.assertEqual((pgac['sensor_channels'], pgac['action_channels']), (16, 5))
        model = wm.DynamicsNetwork(pgac)
        for name in ['sensor_encoder', 'action_encoder', 'action_context', 'film']:
            self.assertTrue(hasattr(model, name), name)
        self.assertFalse(hasattr(model, 'encoder'))

    def test_training_configuration_validation_rejects_physics_without_bounds(self):
        # A single member is legal but exposes no ensemble disagreement, which is why the
        # comparison configuration raises it to five; here we assert that distinction and
        # that a nonzero physics weight without bounds still fails during training setup.
        config, _, index, prep, validation = self.fixture(members=1)
        self.assertIsNone(wm.resolved_uncertainty_mode('pg_ac_tcn', 1))
        self.assertEqual(wm.resolved_uncertainty_mode('pg_ac_tcn', 5), 'ensemble_std')
        config['neural']['pg_ac_tcn'].update(members=2, physics_loss_weight=.5)
        with self.assertRaisesRegex(ValueError, 'physics_bounds'):
            wm.train_neural('pg_ac_tcn', index, validation, prep, config, 'cpu')

    def test_five_member_training_ensemble_uncertainty_and_checkpoint_round_trip(self):
        config, _, index, prep, validation = self.fixture(members=5)
        fitted = wm.train_neural('pg_ac_tcn', index, validation, prep, config, 'cpu')
        self.assertEqual(len(fitted['models']), 5)
        self.assertEqual(fitted['uncertainty_mode'], 'ensemble_std')
        self.assertEqual(sorted(row['member'] for row in fitted['selected_checkpoints']), list(range(5)))
        # A one-epoch budget can only select the initialization (0) or that single epoch.
        self.assertTrue(all(row['selected_epoch'] <= 1 for row in fitted['selected_checkpoints']))
        self.assertTrue(all(row['epochs_run'] >= 1 for row in fitted['selected_checkpoints']))
        predicted, distribution = wm.predict(fitted, validation)
        self.assertEqual(predicted.shape, (len(validation['y']), len(wm.CONTROL_TARGETS)))
        self.assertTrue(np.isfinite(predicted).all())
        self.assertEqual(distribution['component_means'].shape[0], 5)
        # Ensemble disagreement is real dispersion, not a constant; it is not calibrated
        # confidence and is only asserted to be finite and finite-valued.
        self.assertEqual(distribution['model_uncertainty'].shape, predicted.shape)
        self.assertTrue(np.isfinite(distribution['model_uncertainty']).all())
        self.assertGreater(float(distribution['model_uncertainty'].mean()), 0.)
        self.assertEqual(distribution['uncertainty_mode'], 'ensemble_std')
        self.assertEqual(distribution['uncertainty_label'], 'ensemble mean dispersion (epistemic disagreement)')

        with tempfile.TemporaryDirectory() as directory:
            metrics, _ = wm.point_metrics(validation['raw']['truth'], predicted,
                                          validation['raw']['latest'], prep,
                                          last=validation['raw'].get('last'))
            path = wm.save_model(fitted, directory, config, prep, [], index, validation, metrics)
            metadata = json.loads(path.read_text())
            self.assertEqual(metadata['uncertainty_mode'], 'ensemble_std')
            self.assertEqual(metadata['prediction_horizon_seconds'], config['sampling_interval_seconds'])
            restored, _ = wm.load_model(path)
            self.assertEqual(len(restored['models']), 5)
            again, again_distribution = wm.predict(restored, validation)
            np.testing.assert_allclose(again, predicted)
            np.testing.assert_allclose(again_distribution['model_uncertainty'],
                                       distribution['model_uncertainty'])

    def test_action_and_history_inputs_stay_causal_with_no_future_sensor_values(self):
        config, frame, index, prep, _ = self.fixture(members=5)
        positions = wm.rollout_training_positions(index, 3)
        history, extras, truth = [value[None] for value in wm.LazyRolloutWindows(index, positions[:1], 3)[0]]
        sensor_channels, action_channels = 16, 5
        encoder_input, action_input = history[:, :, :sensor_channels], history[:, :, sensor_channels:]
        self.assertEqual(encoder_input.shape[-1], sensor_channels)
        self.assertEqual(action_input.shape[-1], action_channels)
        # Historical actions inside the encoder window are the logged ones at those rows.
        cultivation, end = index.entries[positions[0]]
        logged = index.stores[int(cultivation)]['values'][end - index.history:end, -action_channels:]
        np.testing.assert_allclose(action_input[0].numpy(), logged)
        # Future actions are only the separately supplied proposal, never part of history.
        np.testing.assert_allclose(extras[0, :, :action_channels].numpy(),
                                   index.stores[int(cultivation)]['values'][end:end + 3, -action_channels:])

        class Probe(wm.nn.Module):
            def __init__(self):
                super().__init__()
                # A large constant delta in standardized space makes the predicted row
                # distinguishable from any measured row, so the next assertion is about
                # provenance rather than about this fixture's tiny step size.
                self.offset = wm.nn.Parameter(wm.torch.full((len(wm.CONTROL_TARGETS),), 5.))
                self.calls = []

            def forward(self, sequence, extra):
                self.calls.append((sequence.detach().clone(), extra.detach().clone()))
                mean = self.offset.expand(len(sequence), -1)
                return mean, wm.torch.zeros_like(mean)

        model = Probe()
        spec = {**config['neural']['pg_ac_tcn'], 'rollout_steps': 3, 'rollout_curriculum': [],
                'rollout_checkpointing': False}
        wm.neural_rollout_loss(model, history, extras, truth, prep, spec)
        first, later = model.calls[0], model.calls[1]
        # Changing only the label cannot change any input the model sees.
        model.calls.clear()
        wm.neural_rollout_loss(model, history, extras, truth + 10000, prep, spec)
        for (seq, ext), (again_seq, again_ext) in zip([first, later], model.calls):
            wm.torch.testing.assert_close(seq, again_seq)
            wm.torch.testing.assert_close(ext, again_ext)
        # At step two the latest predicted target row must be the model's own prediction,
        # so no measured future target value can leak into the recursive feedback. Only
        # target columns are written back; the six context channels persist as observed.
        native = later[0][0, -1] * wm.torch.tensor(prep['input_scale']) + wm.torch.tensor(prep['input_mean'])
        backfilled = [name for name in prep['features'][:sensor_channels] if name in prep['targets']]
        predicted_targets = native[[prep['features'].index(name) for name in backfilled]]
        measured_next = truth[0, 0][[prep['targets'].index(name) for name in backfilled]]
        self.assertEqual(predicted_targets.shape, measured_next.shape)
        self.assertFalse(np.allclose(predicted_targets.numpy(), measured_next.numpy(), atol=1e-6))


class TrainingNotebookConfigurationTests(unittest.TestCase):
    """The shipped comparison config must stay matched and must not claim physics guidance."""

    def test_pgac_is_matched_to_tcn_and_the_penalty_stays_inactive(self):
        notebook = json.loads((Path(__file__).parent / 'training.ipynb').read_text())
        code_cells = [c for c in notebook['cells'] if c['cell_type'] == 'code']
        parameters_cell = next(c for c in code_cells if 'SAMPLING_INTERVAL_SECONDS =' in ''.join(c['source']))
        config_cell = next(c for c in code_cells if "'pg_ac_tcn':" in ''.join(c['source']))
        self.assertEqual(''.join(config_cell['source']).count("'pg_ac_tcn': {**NEURAL_COMMON"), 1)
        source = ''.join(config_cell['source'])
        tree = ast.parse(source)
        # Only the statements that define the settings: the rest of this cell is derived
        # validation and printing that needs a live kernel.
        nodes = [node for node in tree.body if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in (
                'LABEL_MODE', 'TRAINING_TRACK', 'SAMPLING_SEED', 'TARGET_PROVENANCE',
                'ROLLOUT_CURRICULUM', 'PHYSICS_RULE', 'PHYSICS_BOUNDS', 'NEURAL_COMMON', 'CONFIG')
            for t in node.targets)]
        nodes += [node for node in tree.body if isinstance(node, ast.If) and
                  any(key in ast.dump(node.test) for key in ('EPOCH_CEILING', 'ENSEMBLE_MEMBERS'))]
        # PHYSICS_BOUNDS is chosen by an if/else on PHYSICS_BOUNDS_JSON, not a plain assign.
        nodes += [node for node in tree.body if isinstance(node, ast.If) and
                  'PHYSICS_BOUNDS_JSON' in ast.dump(node.test)]
        # Keep source order: CONFIG reads PHYSICS_BOUNDS, so running it first would fail.
        nodes.sort(key=lambda node: (node.lineno, node.col_offset))
        assigned = {t.id for node in nodes if isinstance(node, ast.Assign)
                    for t in node.targets if isinstance(t, ast.Name)}
        self.assertTrue({'LABEL_MODE', 'PHYSICS_RULE', 'NEURAL_COMMON', 'CONFIG'} <= assigned)
        self.assertTrue(any('PHYSICS_BOUNDS_JSON' in ast.dump(n.test)
                            for n in nodes if isinstance(n, ast.If)))
        self.assertGreaterEqual(len(nodes), 7)
        namespace = {'Path': Path, 'np': np, 'datetime': __import__('datetime').datetime,
                     'timezone': __import__('datetime').timezone, 'json': json,
                     'fold_split': lambda cultivations, validation: {},
                     'wm': wm, 'wp': __import__('world_model_protocol')}
        with redirect_stdout(StringIO()):
            exec(compile(''.join(parameters_cell['source']), 'training.ipynb:parameters', 'exec'), namespace)
            exec(compile(ast.Module(body=nodes, type_ignores=[]), 'training.ipynb:CONFIG', 'exec'), namespace)
        neural = namespace['CONFIG']['neural']
        tcn, pgac = neural['tcn'], neural['pg_ac_tcn']
        self.assertEqual(pgac['members'], tcn['members'])
        self.assertEqual(pgac['members'], 5)
        self.assertEqual(pgac['hidden_size'], tcn['hidden_size'])
        self.assertEqual(pgac['head_layout'], tcn['head_layout'])
        for key in ['batch_size', 'learning_rate', 'optimizer', 'weight_decay', 'epochs', 'patience',
                    'lr_scheduler', 'head_dropout', 'gradient_clip_norm', 'loss', 'nll_weight',
                    'rollout_steps', 'initialization', 'selection']:
            self.assertEqual(pgac[key], tcn[key], key)
        # A direct latest-sensor connection is TCN-only; PG-AC-TCN must never claim it.
        self.assertNotIn('latest_sensor_to_head', pgac)
        # The physics arm is off in the shipped config so the architecture comparison is
        # unconfounded; the bound itself is checked in PermenLhPhBoundTests.
        self.assertEqual(pgac['physics_loss_weight'], 0.)
        self.assertEqual(pgac['physics_bounds'], {})


class PermenLhPhBoundTests(unittest.TestCase):
    """The one approved physics rule: the pH band from Permen LH 5/2014 Lampiran III."""

    LIMITS = {'minimum': 6., 'maximum': 9.}

    def setUp(self):
        if wm.torch is None:
            self.skipTest('PyTorch unavailable')
        self.prep = {**physics_preprocessing(['1_ph']), 'baseline_window_steps': 15}
        self.column = self.prep['features'].index('1_ph')

    def penalty(self, delta, anchor, weight=.01, limits=None):
        normalized = (anchor - self.prep['input_mean'][self.column]) / self.prep['input_scale'][self.column]
        history = wm.torch.zeros(1, 15, len(self.prep['features']))
        history[:, :, self.column] = normalized
        settings = {'physics_loss_weight': weight,
                    'physics_bounds': {'1_ph': limits or self.LIMITS} if weight > 0 else {}}
        return float(wm.physics_bound_penalty(wm.torch.tensor([[delta]]), history, self.prep, settings))

    def test_band_interior_and_edges_incur_no_penalty(self):
        # delta_scale is 10 in the fixture, so each unit of delta moves the level by 10 pH.
        for anchor, delta in [(7.5, 0.), (7.5, .14), (7.5, -.14), (6.01, 0.), (8.99, 0.)]:
            with self.subTest(anchor=anchor, delta=delta):
                self.assertEqual(self.penalty(delta, anchor), 0.)

    def test_violation_above_and_below_the_band_is_penalised_symmetrically(self):
        above = self.penalty(.2, 7.5)     # 7.5 + 2 = 9.5, 0.5 over the ceiling
        below = self.penalty(-.2, 7.5)    # 7.5 - 2 = 5.5, 0.5 under the floor
        self.assertGreater(above, 0.)
        self.assertAlmostEqual(above, below, places=6)
        # Quadratic in the violation: doubling the excess quadruples the penalty.
        # At 7.5 an extra .2 puts the level at 9.5 (excess 0.5); .25 puts it at 10.0 (excess 1.0).
        self.assertAlmostEqual(self.penalty(.25, 7.5), 4 * above, places=6)
        self.assertAlmostEqual(above, .5 ** 2 / 10. ** 2, places=6)

    def test_unchanged_when_the_weight_is_zero(self):
        self.assertEqual(self.penalty(.5, 7.5, weight=0.), 0.)

    def test_regulation_values_are_recorded_with_a_source(self):
        """The bound in the notebook must match Lampiran III, not a value inferred from data."""
        notebook = json.loads((Path(__file__).parent / 'training.ipynb').read_text())
        source = ''.join(next(c['source'] for c in notebook['cells']
                               if c['cell_type'] == 'code' and 'PHYSICS_RULE = {' in ''.join(c['source'])))
        namespace = {'json': json}
        tree = ast.parse(source)
        node = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'PHYSICS_RULE' for t in n.targets))
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'physics_rule', 'exec'), namespace)
        rule = namespace['PHYSICS_RULE']
        self.assertEqual((rule['minimum'], rule['maximum']), (6.0, 9.0))
        self.assertEqual(rule['target'], '1_ph')
        self.assertEqual(rule['units'], 'dimensionless')
        self.assertIn('LH No. 5 Tahun 2014', rule['source'])
        self.assertIn('5 Tahun 2014', rule['source'])
        self.assertIn('Lampiran III', rule['source'])
        self.assertTrue(rule['url'].startswith('https://'))
        # A weight of zero must leave the bounds empty, so the primary comparison is unconfounded.
        parameters = ''.join(next(c['source'] for c in notebook['cells']
                                  if c['cell_type'] == 'code' and 'PHYSICS_LOSS_WEIGHT' in ''.join(c['source'])))
        self.assertIn('PHYSICS_LOSS_WEIGHT = 0.', parameters)


    def test_papermill_weight_activates_the_bound_and_zero_leaves_it_empty(self):
        """The ablation must be switchable by the declared parameter, not by editing the body."""
        notebook = json.loads((Path(__file__).parent / 'training.ipynb').read_text())
        code = [''.join(c['source']) for c in notebook['cells'] if c['cell_type'] == 'code']
        parameters = next(v for v in code if 'SAMPLING_INTERVAL_SECONDS =' in v)
        config = next(v for v in code if "'pg_ac_tcn':" in v)

        def inject(source, overrides):
            lines = []
            for line in source.splitlines():
                match = re.match(r'^([A-Z][A-Z0-9_]*)\s*=', line)
                lines.append(f'{match.group(1)} = {overrides[match.group(1)]!r}'
                             if match and match.group(1) in overrides else line)
            return '\n'.join(lines)

        def applied(weight):
            namespace = {'Path': Path, 'np': np, 'json': json,
                         'datetime': __import__('datetime').datetime,
                         'timezone': __import__('datetime').timezone,
                         'display': lambda *a, **k: None, 'pd': __import__('pandas'),
                         'sys': __import__('sys'),
                         'text_tqdm': __import__('tqdm').tqdm, 'tqdm': __import__('tqdm').tqdm,
                         'refresh_local_helper': lambda n: __import__('importlib').import_module(n),
                         'wp': __import__('world_model_protocol'), 'wm': wm,
                         'wd': __import__('world_model_training_diagnostics'),
                         'PLOTTING_AVAILABLE': False, 'Image': None, 'Markdown': None,
                         'PROJECT_ROOT': Path(__file__).parents[2]}
            with redirect_stdout(StringIO()):
                exec(inject(parameters, {'PHYSICS_LOSS_WEIGHT': weight}), namespace)
                exec(config, namespace)
            return namespace['CONFIG']['neural']['pg_ac_tcn']

        off = applied(0.)
        self.assertEqual(off['physics_loss_weight'], 0.)
        self.assertEqual(off['physics_bounds'], {})
        on = applied(.01)
        self.assertEqual(on['physics_loss_weight'], .01)
        self.assertEqual(on['physics_bounds'], {'1_ph': {'minimum': 6., 'maximum': 9.}})
        # Only the weight changed; the architecture stays identical between the two arms.
        for key in ('members', 'hidden_size', 'head_layout', 'batch_size', 'learning_rate'):
            self.assertEqual(off[key], on[key], key)


if __name__ == '__main__':
    unittest.main()
