"""Physically-typed feature extraction for the cultivation tables.

A feature is only extracted when it is defined for that channel's physical role. Water-quality
and environmental channels are continuous readings and support distribution statistics;
biomass is a state variable and supports level/change/growth; dosing pumps report discrete
delivered volumes and support dose accounting but not a duty cycle over a held-on state;
aerator and lamp are held settings and support duty cycle and intensity.

Higher moments are gated by sample count. A one-minute window of five-second readings holds
12 observations, where SE(skewness) = sqrt(6/12) = 0.707 and the split-half correlation of
within-minute skewness measured on K11 is +0.010. The columns always exist so the schema is
stable, but they are NaN below `min_high_moment_samples`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_HOUR = 3600.

SHORT_NAMES = {
    '1_cod(mg/L)': 'cod', '1_toc(mg/L)': 'toc', '1_bod(mg/L)': 'bod',
    '1_turbidity(NTU)': 'turbidity', '1_do(mg/L)': 'do', '1_temp_air(C)': 'water_temp',
    '1_bga(cells/mL)': 'bga', '1_nh3(mg/L)': 'nh3', '1_ph': 'ph', '1_tds(ppm)': 'tds',
    '1_tss(mg/L)': 'tss', '1_irradiance(W/m2)': 'irradiance',
    '1_illuminance(Lux)': 'illuminance', '2_light(Lux)': 'light', '2_o2(ppm)': 'o2',
    '2_temp(C)': 'air_temp', '2_pressure(hPa)': 'pressure', '2_altitude(m)': 'altitude',
    '2_humidity(%)': 'humidity', '2_nh3_udara(ppm)': 'nh3_air', '2_co2(ppm)': 'co2',
    'Pump1_NaHCO3 (mL)': 'nahco3', 'Pump2_Molase (mL)': 'molasses',
    'Pump3_Microalgae (mL)': 'inoculum', 'Aerator_RU (L/s)': 'aerator',
    'Lampu (PWM%)': 'lamp', 'od680_estimasi(AU)': 'od680',
    'biomassa_estimasi(g/L)': 'biomass', 'berat_kering_estimasi(g)': 'dry_mass',
    'berat_basah_estimasi(g)': 'wet_mass',
}

WATER_QUALITY = ['1_cod(mg/L)', '1_toc(mg/L)', '1_bod(mg/L)', '1_turbidity(NTU)',
                 '1_do(mg/L)', '1_temp_air(C)', '1_bga(cells/mL)', '1_nh3(mg/L)',
                 '1_ph', '1_tds(ppm)', '1_tss(mg/L)']
ENVIRONMENTAL = ['1_irradiance(W/m2)', '1_illuminance(Lux)', '2_light(Lux)', '2_o2(ppm)',
                 '2_temp(C)', '2_pressure(hPa)', '2_altitude(m)', '2_humidity(%)',
                 '2_nh3_udara(ppm)', '2_co2(ppm)']
BIOMASS = ['biomassa_estimasi(g/L)', 'berat_kering_estimasi(g)', 'berat_basah_estimasi(g)',
           'od680_estimasi(AU)']
DOSE_PUMPS = ['Pump1_NaHCO3 (mL)', 'Pump2_Molase (mL)', 'Pump3_Microalgae (mL)']
HELD_ACTUATORS = {'Aerator_RU (L/s)': 'aerator', 'Lampu (PWM%)': 'lamp'}

# Interpolated or formula-derived columns: present in the table, but not independent readings.
DERIVED = {'biomassa_estimasi(g/L)', 'berat_kering_estimasi(g)', 'berat_basah_estimasi(g)',
           'od680_estimasi(AU)', '1_bod(mg/L)'}

WATER_STATS = ['mean', 'median', 'min', 'max', 'std', 'iqr', 'delta', 'slope',
               'skewness', 'kurtosis']
ENVIRONMENT_STATS = ['mean', 'min', 'max', 'std', 'slope']
BIOMASS_STATS = ['mean', 'last', 'delta', 'growth_rate_per_hour']
PUMPS_STATS = ['total_dose', 'activation_count', 'activation_minutes', 'duty_cycle',
               'mean_dose_per_activation']
HELD_STATS = ['duty_cycle', 'mean_intensity', 'active_minutes', 'activation_count']


def feature_specs():
    """Channel -> (family, short name, ordered feature names). No channel appears twice."""
    specs = {}
    for channel in WATER_QUALITY:
        specs[channel] = ('water_quality', SHORT_NAMES[channel],
                          [f'{SHORT_NAMES[channel]}_{s}' for s in WATER_STATS])
    for channel in ENVIRONMENTAL:
        specs[channel] = ('environmental', SHORT_NAMES[channel],
                          [f'{SHORT_NAMES[channel]}_{s}' for s in ENVIRONMENT_STATS])
    for channel in BIOMASS:
        specs[channel] = ('biomass', SHORT_NAMES[channel],
                          [f'{SHORT_NAMES[channel]}_{s}' for s in BIOMASS_STATS])
    for channel in DOSE_PUMPS:
        specs[channel] = ('dose_pump', SHORT_NAMES[channel],
                          [f'{SHORT_NAMES[channel]}_{s}' for s in PUMPS_STATS])
    for channel, short in HELD_ACTUATORS.items():
        specs[channel] = ('held_actuator', short,
                          [f'{short}_{s}' for s in HELD_STATS])
    names = [n for _, _, cols in specs.values() for n in cols]
    if len(names) != len(set(names)):
        raise ValueError('feature_specs produces duplicate column names')
    return specs


def _segment_ids(parsed, interval_seconds):
    gaps = parsed.diff().dt.total_seconds()
    return gaps.gt(interval_seconds * 1.5).cumsum()


def _slope(values, elapsed_hours, keys):
    center_t = elapsed_hours.groupby(keys).transform('mean')
    center_x = values.groupby(keys).transform('mean')
    numerator = ((elapsed_hours - center_t) * (values - center_x)).groupby(keys).sum()
    denominator = ((elapsed_hours - center_t) ** 2).groupby(keys).sum()
    return (numerator / denominator.replace(0, np.nan)).astype(float)


def _activation_runs(active, keys):
    previous = active.groupby(keys).shift(1, fill_value=False)
    return (active & ~previous.astype(bool)).groupby(keys).sum()


def extract_features(frame, interval_seconds, window_minutes=60,
                     min_high_moment_samples=60, drop_incomplete=True,
                     timestamp_column='timestamp'):
    """Windowed features, one row per complete window. Index is the window start."""
    specs = feature_specs()
    present = {c: s for c, s in specs.items() if c in frame.columns}
    if not present:
        raise ValueError('No configured feature channel is present in the table.')

    parsed = pd.to_datetime(frame[timestamp_column])
    order = np.argsort(parsed.to_numpy(), kind='stable')
    parsed = parsed.iloc[order]
    frame = frame.iloc[order]

    segment = _segment_ids(parsed, interval_seconds)
    window = parsed.dt.floor(f'{window_minutes}min')
    keys = pd.DataFrame({'segment': segment, 'window': window})
    group = [keys['segment'], keys['window']]

    observed = parsed.diff().dt.total_seconds().mode()
    observed = float(observed.iloc[0]) if len(observed) else np.nan
    if np.isfinite(observed) and not np.isclose(observed, interval_seconds):
        raise ValueError(f'Declared interval_seconds={interval_seconds} but the file cadence is '
                         f'{observed:g}s; window counts would be wrong and no window would be '
                         f'complete.')

    counts = frame[list(present)].notna().groupby(group).sum()
    expected = int(round(window_minutes * 60 / interval_seconds))
    complete = counts.eq(expected).all(axis=1)
    if drop_incomplete and not complete.any():
        raise ValueError(f'No complete {window_minutes}-minute window with {expected} samples '
                         f'per channel for every present channel.')
    if drop_incomplete:
        keep = complete
    else:
        keep = pd.Series(True, index=complete.index)

    elapsed = (parsed - window).dt.total_seconds() / SECONDS_PER_HOUR
    columns = {}

    for channel, (family, short, names) in present.items():
        values = pd.to_numeric(frame[channel], errors='coerce').astype(float)
        grouped = values.groupby(group)
        n = grouped.count()

        if family == 'water_quality':
            stats = grouped.agg(mean='mean', median='median', min='min', max='max',
                                std='std', skewness='skew', kurtosis='kurt')
            stats['iqr'] = grouped.quantile(.75) - grouped.quantile(.25)
            stats['delta'] = grouped.last() - grouped.first()
            stats['slope'] = _slope(values, elapsed, group)
            low = n.lt(min_high_moment_samples)
            stats.loc[low, ['skewness', 'kurtosis']] = np.nan
        elif family == 'environmental':
            stats = grouped.agg(mean='mean', min='min', max='max', std='std')
            stats['slope'] = _slope(values, elapsed, group)
        elif family == 'biomass':
            stats = pd.DataFrame({
                'mean': grouped.mean(), 'last': grouped.last(),
                'delta': grouped.last() - grouped.first()})
            first = grouped.first()
            valid = (first > 0) & (stats['last'] > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                rate = np.log(stats['last'] / first) / elapsed.groupby(group).max()
            stats['growth_rate_per_hour'] = rate.where(valid)
        elif family == 'dose_pump':
            active = values.fillna(0).gt(0)
            active_count = active.groupby(group).sum()
            stats = pd.DataFrame({
                'total_dose': grouped.sum(),
                'activation_count': _activation_runs(active, group),
                'activation_minutes': active_count * interval_seconds / 60.,
                'duty_cycle': active.groupby(group).mean()})
            stats['mean_dose_per_activation'] = (
                stats['total_dose'] / stats['activation_count'].replace(0, np.nan))
        elif family == 'held_actuator':
            active = values.fillna(0).gt(0)
            stats = pd.DataFrame({
                'duty_cycle': active.groupby(group).mean(),
                'mean_intensity': grouped.mean(),
                'active_minutes': active.groupby(group).sum() * interval_seconds / 60.,
                'activation_count': _activation_runs(active, group)})
        else:
            raise ValueError(f'Unknown family {family!r} for {channel!r}')

        for name in names:
            columns[name] = stats[name.replace(f'{short}_', '', 1)].astype(float)

    table = pd.DataFrame(columns).loc[keep.index[keep.to_numpy()]]
    table.index = pd.DatetimeIndex(table.index.get_level_values('window'), name='window_start')
    table.index.name = 'window_start'
    table.attrs['interval_seconds'] = interval_seconds
    table.attrs['window_minutes'] = window_minutes
    table.attrs['samples_per_window'] = expected
    table.attrs['min_high_moment_samples'] = min_high_moment_samples
    table.attrs['high_moment_available'] = expected >= min_high_moment_samples
    table.attrs['derived_channels'] = sorted(c for c in present if c in DERIVED)
    return table


def feature_provenance():
    """Per-feature family, source channel and whether the source is an independent reading."""
    rows = []
    for channel, (family, short, names) in feature_specs().items():
        for name in names:
            rows.append({'feature': name, 'channel': channel, 'family': family,
                         'derived_source': channel in DERIVED})
    return pd.DataFrame(rows)
