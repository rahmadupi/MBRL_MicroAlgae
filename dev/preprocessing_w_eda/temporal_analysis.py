"""Temporal and treatment-response analysis for a dynamic cultivation process.

`statsmodels` is not installed, so ACF, PACF and the augmented Dickey-Fuller regression are
implemented here. They are described in terms of what they can establish: a significant
autocorrelation makes no causal claim, and a unit-root rejection does not make a series
forecastable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ADF_CRITICAL = {'1%': -3.43, '5%': -2.86, '10%': -2.57}
ADF_NOTE = 'asymptotic critical values, constant, no trend, large sample'


def _clean(values):
    values = pd.Series(values).astype(float)
    return values.interpolate(limit_direction='both').dropna()


def acf(values, nlags):
    """Sample autocorrelation, biased estimator, no partialling."""
    series = _clean(values)
    if len(series) < 3:
        return np.array([np.nan])
    centered = (series - series.mean()).to_numpy()
    denominator = float((centered ** 2).sum())
    if denominator == 0:
        return np.full(min(nlags, len(series) - 1) + 1, np.nan)
    nlags = int(min(nlags, len(series) - 1))
    return np.array([1.0] + [float((centered[:-lag] * centered[lag:]).sum() / denominator)
                             for lag in range(1, nlags + 1)])


def pacf(values, nlags):
    """Partial autocorrelation from the defining regression.

    PACF(k) is the coefficient on x[t-k] in an ordinary least-squares fit of x[t] on
    x[t-1]..x[t-k]. A single Gram matrix of the lagged design is formed once and reused for
    every order, so the cost is linear in the series length rather than one full refit per lag.
    """
    series = _clean(values).to_numpy()
    nlags = int(min(nlags, max(len(series) // 4, 1)))
    if len(series) < 12 or nlags < 1:
        return np.array([np.nan])
    rows = len(series) - nlags
    design = np.column_stack([series[nlags - j:len(series) - j] for j in range(1, nlags + 1)])
    response = series[nlags:]
    design = design - design.mean(axis=0)
    response = response - response.mean()
    # Standardize once so each fitted coefficient is already a partial autocorrelation.
    design /= np.sqrt((design ** 2).sum(axis=0))
    response /= np.sqrt((response ** 2).sum())
    gram = design.T @ design
    cross = design.T @ response
    partial = np.zeros(nlags + 1)
    partial[0] = 1.0
    try:
        # One factorization, then triangular solves per order.
        lower = np.linalg.cholesky(gram + 1e-10 * np.eye(nlags))
    except np.linalg.LinAlgError:
        partial[1:] = np.nan
        return partial
    from scipy.linalg import solve_triangular
    for order in range(1, nlags + 1):
        block = lower[:order, :order]
        try:
            intermediate = solve_triangular(block, cross[:order], lower=True)
            coefficients = solve_triangular(block.T, intermediate, lower=False)
        except np.linalg.LinAlgError:
            partial[order:] = np.nan
            break
        partial[order] = float(coefficients[-1])
    return partial


def adf(values, max_lag=1):
    """Augmented Dickey-Fuller t statistic on the lagged level term.

    A rejection means the unit-root null is unsupported at that level. It does not mean the
    series is forecastable, and a failure to reject does not prove a unit root.
    """
    series = _clean(values)
    if len(series) < max_lag + 12:
        return {'statistic': np.nan, 'decision': 'insufficient data', 'lags': max_lag}
    level = series.to_numpy()
    difference = np.diff(level)
    rows = len(difference) - max_lag
    if rows < 8:
        return {'statistic': np.nan, 'decision': 'insufficient data', 'lags': max_lag}
    response = difference[max_lag:]
    columns = [level[max_lag:-1]]
    columns += [difference[max_lag - lag:-lag] for lag in range(1, max_lag + 1)]
    columns.append(np.ones(rows))
    design = np.column_stack(columns)
    coefficients, _, rank, _ = np.linalg.lstsq(design, response, rcond=None)
    residuals = response - design @ coefficients
    degrees = rows - rank
    if degrees <= 0:
        return {'statistic': np.nan, 'decision': 'insufficient data', 'lags': max_lag}
    variance = float(residuals @ residuals) / degrees
    covariance = variance * np.linalg.pinv(design.T @ design)
    standard_error = float(np.sqrt(covariance[0, 0]))
    statistic = float(coefficients[0] / standard_error) if standard_error > 0 else np.nan
    verdict = 'reject unit root at 5%' if statistic < ADF_CRITICAL['5%'] else 'do not reject'
    return {'statistic': statistic, 'critical': ADF_CRITICAL, 'lags': max_lag,
            'decision': verdict, 'note': ADF_NOTE}


def block_stationarity(values, parsed, blocks=8):
    """Level and spread of equal-count blocks, as a direct stationarity description."""
    series = pd.Series(values).astype(float)
    positions = pd.Series(np.arange(len(series)))
    block_of = pd.qcut(positions, blocks, labels=False, duplicates='drop').to_numpy()
    grouped = series.groupby(block_of)
    means, deviations = grouped.mean(), grouped.std()
    drift = abs(means.iloc[-1] - means.iloc[0])
    spread = float(means.max() - means.min())
    return {'block_means': means.to_numpy(), 'block_stds': deviations.to_numpy(),
            'first_block_mean': float(means.iloc[0]), 'last_block_mean': float(means.iloc[-1]),
            'mean_drift': float(drift),
            'drift_share_of_span': float(drift / spread) if spread else np.nan,
            'std_ratio_last_to_first': (float(deviations.iloc[-1] / deviations.iloc[0])
                                        if deviations.iloc[0] else np.nan)}


def dominant_period(values, interval_seconds, min_period_hours=.5):
    """Strongest spectral peak above a minimum period, with the share of power it explains."""
    series = _clean(values)
    if len(series) < 64:
        return {'period_hours': np.nan, 'power_share': np.nan}
    centered = (series - series.mean()).to_numpy()
    window = np.hanning(len(centered))
    spectrum = np.abs(np.fft.rfft(centered * window)) ** 2
    frequencies = np.fft.rfftfreq(len(centered), d=interval_seconds)
    if frequencies.max() <= 0:
        return {'period_hours': np.nan, 'power_share': np.nan}
    periods = np.divide(1., frequencies, out=np.full_like(frequencies, np.inf),
                         where=frequencies > 0)
    usable = periods >= min_period_hours * 3600
    if not usable.any():
        return {'period_hours': np.nan, 'power_share': np.nan}
    peak = np.flatnonzero(usable)[np.argmax(spectrum[usable])]
    total = spectrum[1:].sum()
    return {'period_hours': float(periods[peak] / 3600.),
            'power_share': float(spectrum[peak] / total) if total else np.nan}


def lagged_cross_correlation(driver, response, max_lag):
    """Correlation of the driver with a response shifted forward, per lag.

    A peak at positive lag means the response moved after the driver. That is association in
    this logged sequence, not a demonstrated causal effect.
    """
    driver, response = _clean(driver), _clean(response)
    common = driver.index.intersection(response.index)
    driver, response = driver.loc[common], response.loc[common]
    rows = []
    for lag in range(-max_lag, max_lag + 1):
        shifted = response.shift(-lag).loc[common]
        pair = pd.concat([driver, shifted], axis=1).dropna()
        if len(pair) < 12 or pair.iloc[:, 0].nunique() < 2 or pair.iloc[:, 1].nunique() < 2:
            rows.append({'lag': lag, 'correlation': np.nan})
            continue
        rows.append({'lag': lag, 'correlation': float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))})
    table = pd.DataFrame(rows)
    finite = table.dropna(subset=['correlation'])
    best = finite.loc[finite.correlation.abs().idxmax()] if len(finite) else None
    return table, (None if best is None else
                   {'lag': int(best.lag), 'correlation': float(best.correlation)})


def rate_of_change(values, interval_seconds):
    """Absolute change per minute between consecutive observations."""
    series = _clean(values)
    difference = series.diff().abs() / (interval_seconds / 60.)
    return {'median': float(difference.median()), 'p95': float(difference.quantile(.95)),
            'max': float(difference.max())}


def phase_summary(frame, column, phase_column, interval_seconds):
    """Per-phase level and change, where a phase column exists."""
    if phase_column not in frame:
        return pd.DataFrame()
    rows = []
    values = pd.to_numeric(frame[column], errors='coerce')
    for phase, group in values.groupby(frame[phase_column].to_numpy()):
        clean = group.dropna()
        if len(clean) < 2:
            continue
        rows.append({'phase': phase, 'rows': len(clean), 'mean': clean.mean(),
                     'std': clean.std(), 'first': clean.iloc[0], 'last': clean.iloc[-1],
                     'change': clean.iloc[-1] - clean.iloc[0],
                     'change_per_hour': ((clean.iloc[-1] - clean.iloc[0])
                                         / (len(clean) * interval_seconds / 3600.))})
    return pd.DataFrame(rows)


def temporal_shift(first, second, columns, interval_seconds):
    """First-half versus second-half distribution shift per channel."""
    try:
        from scipy.stats import ks_2samp
    except ImportError:
        return pd.DataFrame()
    rows = []
    half = len(first) // 2
    for column in columns:
        if column not in first:
            continue
        a = pd.to_numeric(first[column], errors='coerce').dropna()
        b = pd.to_numeric(second[column], errors='coerce').dropna()
        if len(a) < 8 or len(b) < 8:
            continue
        result = ks_2samp(a, b)
        rows.append({'channel': column, 'first_median': a.median(),
                     'second_median': b.median(),
                     'median_shift': b.median() - a.median(),
                     'ks_statistic': float(result.statistic), 'p_value': float(result.pvalue),
                     'shift_detected_at_alpha': bool(result.pvalue < .05)})
    return pd.DataFrame(rows)


def recommend_from_acf(values, interval_seconds, threshold=.5):
    """Recommend history length and candidate lags from ACF decay and PACF peaks.

    The recommendation is where the autocorrelation has fallen below `threshold`: beyond that
    the channel carries little about its own past at this cadence. It is a description of the
    data, not a validated optimum, and only a matched run can test it.
    """
    correlations = acf(values, max(1, int(24 * 3600 / interval_seconds) // 12))
    partial = pacf(values, min(len(correlations) - 1, 120))
    if len(correlations) < 3 or not np.isfinite(correlations).all():
        return {'history_minutes': np.nan, 'candidate_lags': [], 'note': 'insufficient data'}
    below = np.flatnonzero(np.abs(correlations) < threshold)
    steps = int(below[0]) if len(below) else len(correlations) - 1
    candidate = [int(index) for index in np.flatnonzero(np.abs(partial) > 2 / np.sqrt(len(values)))
                 if index > 0]
    return {'history_minutes': steps * interval_seconds / 60.,
            'acf_at_1h': float(correlations[min(len(correlations) - 1,
                                               int(3600 / interval_seconds))]),
            'acf_at_24h': float(correlations[min(len(correlations) - 1,
                                                int(86400 / interval_seconds))]),
            'candidate_lags': candidate[:8],
            'candidate_lags_minutes': [lag * interval_seconds / 60. for lag in candidate[:8]],
            'note': (f'history is where |ACF| first falls below {threshold}; not a validated '
                     f'optimum. Candidate lags are PACF peaks above 2/sqrt(n).')}
