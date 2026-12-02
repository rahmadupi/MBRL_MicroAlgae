"""Assemble the EDA deliverables, including a 1-minute versus 1-hour comparison.

The hourly files are a coarser aggregate of the same cultivations. Comparing them is a
description of what each cadence retains, not a claim that one is better for prediction: only a
matched run can establish that, and the five-second source is where a 60-minute window
statistic actually comes from.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import feature_extraction as fx
import feature_analysis as fa
import temporal_analysis as ta

CADENCES = {'5s': ('5detik', 5), '1min': ('menit', 60), '1h': ('jam', 3600)}
LEVEL_SLOPE_TOLERANCE = .1


def cadence_comparison(dataset_dir, cultivations, columns, interval_seconds_of):
    """Level, spread, persistence and completeness at each available cadence."""
    dataset_dir = Path(dataset_dir)
    rows = []
    for label, (suffix, seconds) in CADENCES.items():
        for cultivation in cultivations:
            path = dataset_dir / f'K{cultivation:02d}_sensor_{suffix}.csv'
            if not path.is_file():
                continue
            frame = pd.read_csv(path)
            for column in columns:
                if column not in frame:
                    continue
                values = pd.to_numeric(frame[column], errors='coerce')
                lag = int(round(3600 / seconds))
                correlations = ta.acf(values, min(lag, max(len(values) - 1, 1)))
                rows.append({
                    'cadence': label, 'cultivation': cultivation, 'channel': column,
                    'rows': len(frame), 'mean': values.mean(), 'std': values.std(),
                    'p01': values.quantile(.01), 'p99': values.quantile(.99),
                    'acf_1h': (float(correlations[lag])
                               if lag < len(correlations) else np.nan),
                    'n_data_present': 'n_data' in frame,
                    'complete_bins': (int(pd.to_numeric(frame['n_data'], errors='coerce')
                                          .dropna().gt(0).sum()) if 'n_data' in frame else np.nan),
                    'interval_seconds': seconds})
    return pd.DataFrame(rows)


def cadence_summary(comparison):
    """Per-cadence aggregation, so the comparison can be read at a glance."""
    if comparison.empty:
        return pd.DataFrame()
    return comparison.groupby('cadence').agg(
        cultivations=('cultivation', 'nunique'), channels=('channel', 'nunique'),
        mean_rows=('rows', 'mean'), median_acf_1h=('acf_1h', 'median'),
        median_std=('std', 'median')).reset_index()


def level_agreement(dataset_dir, cultivations, columns, fine='menit', coarse='jam'):
    """Whether the coarser cadence preserves the finer one's level and variation."""
    dataset_dir = Path(dataset_dir)
    rows = []
    for cultivation in cultivations:
        fine_path = dataset_dir / f'K{cultivation:02d}_sensor_{fine}.csv'
        coarse_path = dataset_dir / f'K{cultivation:02d}_sensor_{coarse}.csv'
        if not (fine_path.is_file() and coarse_path.is_file()):
            continue
        fine_frame, coarse_frame = pd.read_csv(fine_path), pd.read_csv(coarse_path)
        fine_time = pd.to_datetime(fine_frame['timestamp'])
        coarse_time = pd.to_datetime(coarse_frame['timestamp'])
        for column in columns:
            if column not in fine_frame or column not in coarse_frame:
                continue
            fine_values = pd.to_numeric(fine_frame[column], errors='coerce')
            coarse_values = pd.to_numeric(coarse_frame[column], errors='coerce')
            aggregated = fine_values.groupby(fine_time.dt.floor('1h')).mean()
            paired = pd.concat([aggregated, coarse_values.set_axis(coarse_time)], axis=1).dropna()
            if paired.empty:
                continue
            difference = (paired.iloc[:, 0] - paired.iloc[:, 1]).abs()
            tolerance = .01 * max(abs(paired.iloc[:, 0].median()), 1e-12)
            rows.append({'cultivation': cultivation, 'channel': column, 'paired_rows': len(paired),
                         'mean_abs_difference': float(difference.mean()),
                         'within_1pct_of_level': float((difference <= tolerance).mean()),
                         'level_preserved': bool((difference <= tolerance).mean() > .9)})
    return pd.DataFrame(rows)


def deliverable_manifest(output_dir, tables, figures=None, notes=None):
    """Write every report table and a manifest describing what was produced."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, table in tables.items():
        if not isinstance(table, pd.DataFrame) or table.empty:
            continue
        path = output_dir / f'{name}.csv'
        table.to_csv(path, index=False)
        written.append({'deliverable': name, 'path': path.name, 'rows': len(table),
                        'columns': len(table.columns)})
    manifest = pd.DataFrame(written)
    manifest.attrs['notes'] = notes or []
    manifest.to_csv(output_dir / 'deliverable_manifest.csv', index=False)
    return manifest


DELIVERABLES = {
    'comprehensive_eda_report': 'data_quality_checks + feature_distributions + narrative above',
    'feature_distribution_report': 'feature_distributions',
    'feature_relationship_correlation_report': 'channel_correlations',
    'temporal_dynamics_report': 'temporal_autocorrelation + lagged_cross_correlation',
    'data_quality_report': 'data_quality_checks + outliers_and_spikes + aggregation_completeness',
    'statistical_feature_selection_report': 'feature_selection',
    'recommended_preprocessing_configuration': 'preprocessing_recommendations',
    'reproducible_preprocessing_pipeline': 'preprocess.py + preprocessed datasets',
    'processed_dataset_variants': 'preprocessed_K*_sensor_menit.csv',
    'one_minute_vs_one_hour_comparison': 'cadence_comparison + cadence_summary + level_agreement',
}


def correlation_table(frame, columns, method='spearman', max_columns=40):
    """Section 2.3 relationship report.

    Spearman by default because these series are monotone-but-not-linear and heavily tied. A
    correlation between two sensor channels is reported as a shared-movement description.
    """
    present = [c for c in columns if c in frame][:max_columns]
    if len(present) < 2:
        return pd.DataFrame()
    numeric = frame[present].apply(pd.to_numeric, errors='coerce')
    matrix = numeric.corr(method=method)
    rows = []
    for first_index, first in enumerate(matrix.index):
        for second in matrix.columns[first_index + 1:]:
            rows.append({'first': first, 'second': second,
                         'correlation': float(matrix.loc[first, second])})
    table = pd.DataFrame(rows)
    return table.reindex(table.correlation.abs().sort_values(ascending=False).index
                         ).reset_index(drop=True)


def feature_selection_table(distributions, comparison, correlation, min_unique=3):
    """Section 2.6 statistical feature selection report.

    A feature is retained only if it varies, is not constant, and is not a duplicate of another
    retained feature. Nothing is selected on its relationship with a held-out outcome.
    """
    rows = []
    redundant = set()
    for _, feature in distributions.iterrows():
        name = feature['feature']
        related = correlation[(correlation.first.eq(name)) | (correlation.second.eq(name))]
        related = related[~related.correlation.isna()]
        duplicates = {row['second'] if row['first'] == name else row['first']
                      for _, row in related.iterrows() if abs(float(row['correlation'])) > .999}
        strongest = float(related.correlation.abs().max()) if len(related) else np.nan
        varies = bool(comparison.loc[comparison.feature.eq(name), 'varies_across_cultivations']
                      .any()) if comparison is not None and not comparison.empty else np.nan
        reasons = []
        if feature['unique'] < min_unique:
            reasons.append(f'fewer than {min_unique} distinct values')
        if feature['std'] == 0:
            reasons.append('zero variance')
        if name in redundant:
            reasons.append('duplicate of an already retained feature (|rho| > 0.999)')
        elif duplicates:
            redundant.update(duplicates)
        rows.append({'feature': name, 'unique': int(feature['unique']),
                     'std': feature['std'], 'skewness': feature['skewness'],
                     'strongest_absolute_correlation': strongest,
                     'varies_across_cultivations': varies,
                     'verdict': 'drop' if reasons else 'retain',
                     'reasons': '; '.join(reasons)})
    return pd.DataFrame(rows)
