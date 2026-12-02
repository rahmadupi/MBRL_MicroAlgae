"""Treatment-response analysis.

Every function here describes logged association in one cultivation run. None of them
identifies a causal effect: the treatments were not randomised, doses co-fire, and an
unlogged variable can move both the actuator and the sensor. A high correlation is reported as
a candidate to test, never as evidence that changing the actuator would change the response.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MIN_ACTIVATIONS = 3


def dose_response(driver, response, driver_name, response_name):
    """Association between a delivered quantity and a response level.

    A pump that always delivers the same volume has no dose-response curve: only an
    exposed-versus-unexposed contrast is available. With a single nonzero dose a correlation
    coefficient is undefined, so the contrast in means is reported instead and the absence of a
    gradient is stated rather than hidden behind a NaN.
    """
    pair = pd.concat([driver, response], axis=1).dropna()
    pair.columns = ['driver', 'response']
    nonzero = pair.loc[pair.driver.ne(0)]
    distinct_doses = int(nonzero.driver.nunique())
    base = {'driver': driver_name, 'response': response_name,
            'exposures': int(len(nonzero)), 'unexposed': int(pair.driver.eq(0).sum()),
            'distinct_doses': distinct_doses,
            'note': 'logged association only; not a causal treatment effect'}
    if len(nonzero) < MIN_ACTIVATIONS:
        return {**base, 'form': 'insufficient exposures'}

    unexposed = pair.loc[pair.driver.eq(0), 'response']
    base['exposed_mean'] = float(nonzero.response.mean())
    base['unexposed_mean'] = float(unexposed.mean()) if len(unexposed) else np.nan
    base['mean_difference'] = base['exposed_mean'] - base['unexposed_mean']

    if distinct_doses < 2:
        base['form'] = 'single fixed dose: no dose-response curve, contrast only'
        return base

    from scipy.stats import pearsonr, spearmanr
    linear = pearsonr(nonzero.driver, nonzero.response)
    monotone = spearmanr(nonzero.driver, nonzero.response)
    return {**base, 'form': 'gradient available',
            'pearson': float(linear.statistic), 'pearson_p': float(linear.pvalue),
            'spearman': float(monotone.statistic), 'spearman_p': float(monotone.pvalue),
            'linear_minus_monotone': abs(float(linear.statistic))
            - abs(float(monotone.statistic))}


def response_delay(driver, response, max_lag, interval_seconds, min_driver_events=MIN_ACTIVATIONS):
    """Best lag by absolute cross-correlation, with the share of lags near that maximum.

    A single peak is weak evidence. When the correlation is flat across many lags, as it is for
    a smooth sensor trace, the estimated delay is not identified and this says so.
    """
    driver, response = pd.Series(driver).astype(float), pd.Series(response).astype(float)
    masks = driver.ne(0)
    if int(masks.sum()) < min_driver_events:
        return {'best_lag_minutes': np.nan, 'note': 'too few driver events'}
    driver = driver.interpolate(limit_direction='both')
    response = response.interpolate(limit_direction='both')
    rows = []
    for lag in range(0, max_lag + 1):
        shifted = response.shift(-lag)
        pair = pd.concat([driver, shifted, masks], axis=1).dropna()
        pair.columns = ['driver', 'response', 'mask']
        if pair.response.nunique() < 2 or pair.driver.nunique() < 2:
            continue
        rows.append({'lag': lag, 'correlation': float(pair.driver.corr(pair.response))})
    table = pd.DataFrame(rows)
    if table.empty:
        return {'best_lag_minutes': np.nan, 'note': 'no usable lag'}
    peak = table.correlation.abs().max()
    near = float((table.correlation.abs() > .9 * peak).mean())
    best = table.loc[table.correlation.abs().idxmax()]
    return {'best_lag_minutes': float(best.lag * interval_seconds / 60.),
            'best_correlation': float(best.correlation),
            'share_of_lags_within_10pct_of_peak': near,
            'delay_identified': bool(near < .34),
            'note': ('flat correlation surface; delay is not identified'
                     if near >= .34 else 'single dominant lag'),
            'profile': table}


def nonlinearity_check(driver, response, driver_name):
    """Compare a linear fit with a binned response curve to describe response form."""
    pair = pd.concat([driver, response], axis=1).dropna()
    pair.columns = ['driver', 'response']
    if pair.driver.nunique() < 3:
        return {'driver': driver_name, 'form': 'insufficient distinct doses',
                'linear_r2': np.nan, 'binned_r2': np.nan}
    linear = np.polyfit(pair.driver, pair.response, 1)
    residual = pair.response - np.polyval(linear, pair.driver)
    linear_r2 = 1 - residual.var() / pair.response.var() if pair.response.var() else np.nan
    quantiles = pd.qcut(pair.driver, min(5, pair.driver.nunique()), duplicates='drop')
    binned = pair.groupby(quantiles.to_numpy(), observed=True).agg(
        driver=('driver', 'mean'), response=('response', 'mean'))
    if len(binned) < 3:
        return {'driver': driver_name, 'form': 'insufficient bins',
                'linear_r2': float(linear_r2), 'binned_r2': np.nan}
    shape = np.polyfit(binned.driver, binned.response, 2)
    curvature = float(shape[0])
    # Scale-free curvature: the quadratic term relative to the fitted range of the response.
    span = float(binned.response.max() - binned.response.min())
    driver_span = float(binned.driver.max() - binned.driver.min())
    relative = (abs(curvature) * driver_span ** 2 / span) if span > 0 else np.inf
    monotone = bool(binned.response.is_monotonic_increasing or
                    binned.response.is_monotonic_decreasing)
    form = 'linear' if monotone and relative < .1 else ('curved' if monotone else 'non-monotone')
    return {'driver': driver_name, 'form': form, 'linear_r2': float(linear_r2),
            'curvature': curvature, 'relative_curvature': relative, 'binned': binned,
            'note': 'form is descriptive; no mechanism or causality is established'}


def interaction_check(first, second, response, response_name):
    """Whether two actuators co-fire, and if so whether their effects can be separated."""
    both = first.ne(0) & second.ne(0)
    first_only = first.ne(0) & ~second.ne(0)
    second_only = second.ne(0) & ~first.ne(0)
    total = int(both.sum() + first_only.sum() + second_only.sum())
    if total == 0:
        return {'response': response_name, 'cofire_share': np.nan,
                'separable': False, 'note': 'no activations'}
    cofire = float(both.sum() / total)
    # Separation means each actuator also fires on its own often enough to be contrasted alone.
    separable = bool(cofire < .2 and first_only.sum() >= MIN_ACTIVATIONS
                     and second_only.sum() >= MIN_ACTIVATIONS)
    if separable:
        note = ('both actuators fire alone often enough for a coarse contrast, but co-firing'
                ' still confounds the shared events')
    elif cofire >= .2:
        note = 'actuators co-fire; this run cannot separate their individual effects'
    else:
        note = 'one actuator almost never fires alone; no isolated contrast is available'
    return {'response': response_name, 'cofire_count': int(both.sum()),
            'first_only': int(first_only.sum()), 'second_only': int(second_only.sum()),
            'cofire_share': cofire, 'separable': separable, 'note': note}


def treatment_evidence_summary(frame, actions, targets):
    """Per-action coverage, constancy and co-firing, as a pre-condition for any inference."""
    rows = []
    for action in actions:
        if action not in frame:
            continue
        values = pd.to_numeric(frame[action], errors='coerce')
        active = values.ne(0)
        rows.append({'action': action, 'distinct_values': int(values.nunique()),
                     'activations': int(active.sum()),
                     'active_share': float(active.mean()),
                     'constant': bool(values.nunique() <= 1),
                     'variation_available': bool(values.nunique() >= 2 and active.sum() >= 3)})
    table = pd.DataFrame(rows)
    table.attrs['note'] = ('An action that is constant within a run provides no evidence about '
                           'the response to changing it.')
    return table
