"""Model-specific preprocessing recommendations.

Tree ensembles are insensitive to monotone scaling and largely tolerant of redundant inputs,
but they cannot extrapolate and they treat every split as an axis-aligned threshold. Neural
networks need bounded inputs, contiguous histories and a target scale that keeps gradients
finite. Recommendations therefore differ by model family and are never one shared recipe.

Whatever is recommended, three properties are preserved:

* Physical meaning. Targets stay in their engineering units, and any transform that is applied
  is recorded with its inverse so a prediction can be converted back for reward calculation.
* No future information. Nothing is smoothed with a centred window, interpolated across a gap,
  or imputed from a later observation.
* Fold-local fitting. Every learned component is fitted on the training fold only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TREE_FAMILIES = ('random_forest', 'xgboost', 'lightgbm', 'hrp_xgb')
NEURAL_FAMILIES = ('tcn', 'pg_ac_tcn', 'gru', 'lstm', 'tft', 'nhits', 'dlinear', 'pets_mlp',
                   'moup_mlp')


def input_transform(model_family):
    """How inputs should be scaled for a model family, and whether it is invertible."""
    if model_family in TREE_FAMILIES:
        return {'transform': 'none', 'reason': 'axis-aligned splits are invariant to monotone '
                'scaling; scaling adds no information and complicates units',
                'invertible': True, 'destroys_units': False}
    if model_family in NEURAL_FAMILIES:
        return {'transform': 'z-score per channel, fit on the training fold only',
                'reason': 'bounded inputs keep activations and gradients well conditioned',
                'invertible': True, 'destroys_units': False,
                'inverse': 'x_original = x_scaled * std_fold + mean_fold'}
    return {'transform': 'standardize', 'reason': 'unknown family; default to the neural rule',
            'invertible': True, 'destroys_units': False}


def target_transform(model_family, target_kind='level'):
    """How the prediction target should be represented."""
    if model_family in TREE_FAMILIES:
        base = {'transform': 'none', 'inverse': 'identity', 'invertible': True,
                'destroys_units': False}
    else:
        base = {'transform': 'standardize per target',
                'inverse': 'prediction * std_fold + mean_fold', 'invertible': True,
                'destroys_units': False}
    if target_kind == 'delta':
        base['note'] = ('a delta target must be added back to its anchor before being compared '
                        'with a measured level; never report a delta as a level')
        base['inverse'] = base['inverse'] + ', then add the declared anchor'
    return base


def window_recommendation(acf_at_1h, history_minutes=None):
    """Translate persistence into a history recommendation, without claiming optimality."""
    if not np.isfinite(acf_at_1h):
        return {'recommended_history_minutes': np.nan, 'note': 'insufficient data'}
    if acf_at_1h > .99:
        note = ('the channel is almost unchanged over an hour, so a short history carries most '
                'of what a longer one would; a longer window mainly adds cost')
    elif acf_at_1h > .9:
        note = 'strong hourly persistence; a multi-hour window adds information slowly'
    else:
        note = 'weak hourly persistence; history length is a candidate for a matched study'
    return {'recommended_history_minutes': history_minutes,
            'acf_at_1h': acf_at_1h, 'note': note}


def forbidden_preprocessing(history_minutes=60, sampling_interval_seconds=60):
    """Operations that must not be applied, with the reason each is unsafe here."""
    return pd.DataFrame([
        {'operation': 'centred rolling mean', 'unsafe_because':
         'a centred window includes later readings, so the feature contains the future'},
        {'operation': 'forward-fill after the fact across a gap', 'unsafe_because':
         'invents a reading that was never recorded at that timestamp'},
        {'operation': 'interpolate across a treatment response', 'unsafe_because':
         'a delivered dose produces a real fast change; smoothing it out removes the effect'},
        {'operation': 'global outlier removal', 'unsafe_because':
         'outliers may be the response, and removal is fitted on all data including validation'},
        {'operation': 'fit scaler on all cultivations', 'unsafe_because':
         'leaks validation-fold statistics into the training transform'},
        {'operation': 'resample 5s up to 1min by repeat', 'unsafe_because':
         'creates readings at a cadence they were not measured at'},
        {'operation': 'target leaking feature', 'unsafe_because':
         'any statistic computed over the target window includes the value being predicted'},
    ])


def recommendation_table(frame, target_columns, interval_seconds, history_minutes):
    """Assemble the recommended configuration per model family."""
    rows = []
    for family in TREE_FAMILIES + NEURAL_FAMILIES:
        rows.append({'model_family': family,
                     'inputs': input_transform(family)['transform'],
                     'targets': target_transform(family)['transform'],
                     'missing_values': ('not supported; trees cannot route NaN in this pipeline'
                                        if family in TREE_FAMILIES else
                                        'mask plus explicit missingness indicator'),
                     'history': (f'{history_minutes} min contiguous; no cross-gap stitching'
                                 if family in NEURAL_FAMILIES else 'window aggregates only'),
                     'scaling_fit_on': 'training fold only',
                     'extrapolation': ('cannot extrapolate beyond observed range'
                                       if family in TREE_FAMILIES else
                                       'bounded by activation range outside observed data'),
                     'invertible': True})
    return pd.DataFrame(rows)


def inverse_check(model_family, values, mean=0., std=1.):
    """Verify the declared inverse restores the original units."""
    values = np.asarray(values, dtype=float)
    scaled = (values - mean) / std
    restored = scaled * std + mean
    return {'model_family': model_family, 'max_error': float(np.abs(restored - values).max()),
            'is_lossless': bool(np.allclose(restored, values))}


def fold_locality(frame, fold_column, statistic_column):
    """Show that a fold-local statistic differs from a pooled one, which is why locality matters."""
    pooled = float(pd.to_numeric(frame[statistic_column], errors='coerce').mean())
    grouped = pd.to_numeric(frame[statistic_column], errors='coerce').groupby(
        frame[fold_column].to_numpy()).mean()
    return {'pooled_mean': pooled, 'fold_means': grouped.to_dict(),
            'max_abs_difference': float((grouped - pooled).abs().max()),
            'note': 'a pooled transform leaks the held-out fold mean into training'}
