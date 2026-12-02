"""Data-quality (2.1) and distribution (2.2) analysis over original and extracted features.

Every check reports what it measured and what it cannot establish. A `NO SCREEN TRIGGER` is not
a clean-sensor certificate, and a significant normality test is not evidence of a defect: at
these sample counts almost any real biological series departs from normality.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INDEX_ONLY = ['timestamp', 'kultivasi', 'hari_ke']


def _numeric(frame):
    return frame.select_dtypes(include=np.number)


def quality_checks(frame, interval_seconds, timestamp_column='timestamp'):
    """Section 2.1 per-file checks. One row per check, with the value that was measured."""
    parsed = pd.to_datetime(frame[timestamp_column], errors='coerce')
    times = pd.DatetimeIndex(parsed.dropna().sort_values())
    gaps = pd.Series(times).diff().dt.total_seconds()
    numeric = _numeric(frame).drop(columns=[c for c in INDEX_ONLY if c in frame], errors='ignore')

    rows = []
    def add(check, value, unit, note=''):
        rows.append({'check': check, 'value': value, 'unit': unit, 'note': note})

    add('rows', len(frame), 'rows')
    add('missing_cells', int(frame.isna().sum().sum()), 'cells',
        'counted before any feature is added')
    add('columns_all_missing', int((frame.isna().all()).sum()), 'columns')
    add('duplicate_timestamps', int(parsed.duplicated().sum()), 'rows')
    add('duplicate_full_rows', int(frame.duplicated().sum()), 'rows')
    add('invalid_timestamps', int(parsed.isna().sum()), 'rows')
    add('timestamps_in_order', bool(parsed.dropna().is_monotonic_increasing), 'bool')
    if gaps.notna().any():
        add('modal_interval_seconds', float(gaps.mode().iloc[0]), 's')
        add('interval_mismatches', int(gaps.ne(interval_seconds).sum() - 1), 'rows',
            'excluding the first row, which has no predecessor')
    else:
        add('modal_interval_seconds', np.nan, 's')
        add('interval_mismatches', np.nan, 'rows')
    add('gaps_over_interval', int(gaps.gt(interval_seconds).sum()), 'rows',
        'discontinuities; never interpolate across them')
    add('longest_gap_seconds', float(gaps.max()) if gaps.notna().any() else np.nan, 's')

    # Constant and near-constant channels, measured on the recorded values only.
    for column in numeric.columns:
        values = numeric[column].dropna()
        if values.empty:
            continue
        unique = values.nunique()
        if unique <= 1:
            add(f'constant[{column}]', True, 'bool', 'single distinct value; no information')
        elif unique / len(values) < .01:
            add(f'near_constant[{column}]', round(float(unique / len(values)), 6), 'ratio',
                f'{unique} distinct values in {len(values)} rows')
    return pd.DataFrame(rows)


def physical_screens(frame, bounds=None):
    """Section 2.1 physically invalid values using declared bounds only.

    A channel is screened only when a bound is supplied. Bounds are never invented here: the
    caller passes the regulation or specification it is relying on.
    """
    rows = []
    for column, (low, high, source) in (bounds or {}).items():
        if column not in frame:
            rows.append({'channel': column, 'screen': 'absent', 'source': source,
                         'below': np.nan, 'above': np.nan, 'pct_out_of_band': np.nan})
            continue
        values = pd.to_numeric(frame[column], errors='coerce')
        below, above = int(values.lt(low).sum()), int(values.gt(high).sum())
        rows.append({'channel': column, 'screen': f'[{low}, {high}]', 'source': source,
                     'below': below, 'above': above,
                     'pct_out_of_band': 100 * (below + above) / max(len(values), 1)})
    return pd.DataFrame(rows)


def outlier_screen(frame, target_columns, scale=6., timestamp_column='timestamp'):
    """Section 2.1 robust outliers and sudden spikes.

    A spike needs an isolated departure: the value differs from both neighbours while those
    neighbours agree with the local median. Adjacent fast change is not separated from real
    response, so candidates are never removed here.
    """
    parsed = pd.to_datetime(frame[timestamp_column], errors='coerce')
    rows = []
    for column in target_columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce')
        change = values.diff()
        level_scale = float((values - values.median()).abs().median() / .67449)
        change_scale = float(change.abs().median() / .67449) if change.notna().any() else np.nan
        if not np.isfinite(level_scale) or level_scale <= 0:
            rows.append({'channel': column, 'level_scale': level_scale,
                         'change_scale': change_scale, 'outliers': 0,
                         'isolated_spikes': 0, 'pct_outliers': np.nan})
            continue
        deviation = (values - values.median()).abs()
        outliers = int(deviation.gt(scale * level_scale).sum())
        previous, following = values.shift(), values.shift(-1)
        if np.isfinite(change_scale) and change_scale > 0:
            isolated = ((values - previous).abs().gt(scale * change_scale)
                        & (values - following).abs().gt(scale * change_scale)
                        & (previous - following).abs().lt(scale * change_scale))
            spikes = int(isolated.sum())
        else:
            spikes = 0
        rows.append({'channel': column, 'level_scale': level_scale,
                     'change_scale': change_scale, 'outliers': outliers,
                     'isolated_spikes': spikes,
                     'pct_outliers': 100 * outliers / max(values.notna().sum(), 1)})
    return pd.DataFrame(rows)


def drift_screen(frame, target_columns, timestamp_column='timestamp', blocks=8):
    """Section 2.1 sensor drift as a monotone trend across equal-count blocks.

    Drift is reported as the difference between the first and last block median. A real
    cultivation response produces the same signature, so this cannot separate drift from
    biology; it only flags channels whose level moves systematically.
    """
    parsed = pd.to_datetime(frame[timestamp_column], errors='coerce')
    position = pd.Series(np.arange(len(frame)))
    blocks_of = pd.qcut(position, blocks, labels=False, duplicates='drop').to_numpy()
    rows = []
    for column in target_columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce')
        medians = values.groupby(blocks_of).median()
        if medians.notna().sum() < 3:
            continue
        first, last = medians.iloc[0], medians.iloc[-1]
        span = float(medians.max() - medians.min())
        rows.append({'channel': column, 'first_block_median': first, 'last_block_median': last,
                     'drift': last - first,
                     'drift_share_of_span': (abs(last - first) / span) if span else np.nan,
                     'monotone': bool(medians.is_monotonic_increasing or
                                      medians.is_monotonic_decreasing)})
    return pd.DataFrame(rows)


def aggregation_completeness(frame, interval_seconds):
    """Section 2.1 aggregation window completeness for minute bins."""
    if 'n_data' not in frame:
        return pd.DataFrame([{'check': 'n_data', 'value': 'absent', 'note':
                               'native files carry no n_data; completeness is not assessable'}])
    expected = 12 if interval_seconds == 60 else 1
    n_data = pd.to_numeric(frame['n_data'], errors='coerce')
    return pd.DataFrame([
        {'check': 'complete_bins', 'value': int(n_data.eq(expected).sum()),
         'note': f'n_data == {expected}'},
        {'check': 'partial_bins', 'value': int((n_data.gt(0) & n_data.lt(expected)).sum()),
         'note': 'bin exists but fewer source readings than expected'},
        {'check': 'empty_or_invalid_bins', 'value': int((n_data.isna() | n_data.le(0)).sum()),
         'note': 'n_data missing or non-positive'},
    ])


def distribution_summary(frame, columns):
    """Section 2.2 per-feature distribution shape in the feature's own units."""
    rows = []
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce').dropna()
        if values.empty:
            continue
        quantiles = values.quantile([.01, .05, .25, .5, .75, .95, .99])
        standard_error = np.sqrt(6 / len(values))
        skewness = float(values.skew())
        rows.append({
            'feature': column, 'n': len(values), 'mean': values.mean(), 'std': values.std(),
            'skewness': skewness, 'skew_direction': ('right' if skewness > 0 else
                                                     'left' if skewness < 0 else 'none'),
            'skew_exceeds_2se': bool(abs(skewness) > 2 * standard_error),
            'excess_kurtosis': float(values.kurt()),
            'p01': quantiles[.01], 'p05': quantiles[.05], 'p25': quantiles[.25],
            'p50': quantiles[.5], 'p75': quantiles[.75], 'p95': quantiles[.95],
            'p99': quantiles[.99], 'iqr': quantiles[.75] - quantiles[.25],
            'unique': int(values.nunique())})
    return pd.DataFrame(rows)


def normality_tests(frame, columns, max_samples=5000, alpha=.05):
    """Section 2.2 normality tests where statistically appropriate.

    With tens of thousands of correlated window statistics the test rejects for departures that
    carry no practical meaning. Results are therefore reported as deviations for description,
    and a rejection is explicitly not a data defect.
    """
    try:
        from scipy import stats as scipy_stats
    except ImportError:
        return pd.DataFrame([{'feature': 'unavailable', 'test': 'scipy missing'}])
    rows = []
    for column in columns:
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors='coerce').dropna()
        if len(values) < 8 or values.nunique() < 3:
            continue
        sample = values.to_numpy()
        note = 'full sample'
        if len(sample) > max_samples:
            sample = np.random.default_rng(42).choice(sample, max_samples, replace=False)
            note = f'subsampled to {max_samples} for cost'
        statistic, p_value = scipy_stats.normaltest(sample)
        rows.append({'feature': column, 'test': 'D Agostino K^2', 'n_used': len(sample),
                     'statistic': float(statistic), 'p_value': float(p_value),
                     'reject_normal_at_alpha': bool(p_value < alpha),
                     'note': note + '; rejection is expected for real series and is not a defect'})
    return pd.DataFrame(rows)


def compare_cultivations(table, group_column, columns):
    """Section 2.1/2.2 cross-cultivation comparison of the same feature."""
    rows = []
    for column in columns:
        if column not in table:
            continue
        grouped = pd.to_numeric(table[column], errors='coerce').groupby(
            table[group_column].to_numpy())
        medians = grouped.median().dropna()
        if len(medians) < 2:
            continue
        rows.append({'feature': column, 'cultivations': len(medians),
                     'median_min': medians.min(), 'median_max': medians.max(),
                     'median_spread': medians.max() - medians.min(),
                     'spread_over_abs_median': ((medians.max() - medians.min())
                                                / max(abs(medians).median(), np.finfo(float).tiny)),
                     'varies_across_cultivations': bool(medians.nunique() > 1)})
    return pd.DataFrame(rows)


def plot_feature_distributions(table, columns, config, group_column=None, max_features=12):
    """Section 2.2 histograms, a standalone Q-Q figure, and box plots by cultivation."""
    import matplotlib.pyplot as plt

    plotted = [c for c in columns if c in table][:max_features]
    if not plotted:
        return
    figure, axes = plt.subplots(len(plotted), 1, figsize=(9, 1.9 * len(plotted)), squeeze=False)
    for row, column in enumerate(plotted):
        values = pd.to_numeric(table[column], errors='coerce').dropna()
        if values.empty:
            continue
        ax = axes[row, 0]
        ax.hist(values, bins=60, color='#4C78A8', alpha=.85)
        skewness = float(values.skew())
        ax.set_title(f'{column}  n={len(values)}  skew={skewness:+.2f}  '
                     f'kurtosis={float(values.kurt()) - 3:+.2f}', fontsize=9)
        ax.tick_params(labelsize=7)
    figure.suptitle('Histograms per feature, in each feature own units', fontsize=12)
    _emit(figure, 'feature_histograms', config)

    if group_column and group_column in table:
        figure, axes = plt.subplots(1, len(plotted), figsize=(2.6 * len(plotted), 3.2),
                                    squeeze=False)
        for ax, column in zip(axes.flat, plotted):
            groups = [g.dropna().to_numpy()
                      for _, g in pd.to_numeric(table[column], errors='coerce').groupby(
                          table[group_column])]
            groups = [g for g in groups if len(g)]
            if groups:
                ax.boxplot(groups, showfliers=False, patch_artist=True,
                           boxprops={'facecolor': '#B7DCE9'}, medianprops={'color': '#222'})
                ax.set_title(column, fontsize=9)
                ax.tick_params(labelsize=7)
        figure.suptitle('Feature distribution by cultivation (each panel in its own units)',
                        fontsize=12)
        _emit(figure, 'feature_boxes_by_cultivation', config)


def plot_qq(table, columns, config, max_features=8, max_points=2000, seed=42):
    """Normal Q-Q per feature as its own figure, with the measured skew stated."""
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    plotted = [c for c in columns if c in table][:max_features]
    if not plotted:
        return
    columns_count = 4
    rows = (len(plotted) + columns_count - 1) // columns_count
    figure, axes = plt.subplots(rows, columns_count, figsize=(3.4 * columns_count, 2.9 * rows),
                                squeeze=False)
    rng = np.random.default_rng(seed)
    for ax, column in zip(axes.flat, plotted):
        values = pd.to_numeric(table[column], errors='coerce').dropna()
        if values.empty:
            ax.set_visible(False)
            continue
        sample = values.to_numpy()
        if len(sample) > max_points:
            sample = rng.choice(sample, max_points, replace=False)
        scipy_stats.probplot(sample, dist='norm', plot=ax)
        ax.set_title(f'{column}\nskew={float(values.skew()):+.2f}', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.set_xlabel('')
    for ax in list(axes.flat)[len(plotted):]:
        ax.set_visible(False)
    figure.suptitle('Normal Q-Q per feature. Departure from the red line is shape, not error.',
                    fontsize=11)
    _emit(figure, 'feature_qq', config)


def plot_skewness_direction(distributions, config, top=24):
    """Which way each feature leans, how far, and whether that exceeds its own standard error."""
    import matplotlib.pyplot as plt

    if distributions is None or distributions.empty:
        return
    table = distributions.dropna(subset=['skewness']).copy()
    if table.empty:
        return
    table['abs_skew'] = table.skewness.abs()
    table = table.nlargest(min(top, len(table)), 'abs_skew')
    table = table.sort_values('skewness')
    colours = ['#C44E52' if value > 0 else '#4C72B0' for value in table.skewness]
    figure, axes = plt.subplots(1, 2, figsize=(13, max(4., .28 * len(table))),
                                gridspec_kw={'width_ratios': [2.2, 1]})
    axes[0].barh(table.feature, table.skewness, color=colours)
    axes[0].axvline(0, color='#333', linewidth=.8)
    axes[0].set_title(f'Skewness direction and magnitude, |skew| top {len(table)}', fontsize=10)
    axes[0].tick_params(labelsize=7)

    counts = distributions.skew_direction.value_counts()
    axes[1].bar(counts.index.astype(str), counts.to_numpy(),
                color=['#C44E52' if str(v) == 'right' else '#4C72B0' for v in counts.index])
    axes[1].set_title('Direction counts across all features', fontsize=10)
    axes[1].tick_params(labelsize=8)
    for index, value in enumerate(counts.to_numpy()):
        axes[1].text(index, value, str(value), ha='center', va='bottom', fontsize=8)
    figure.suptitle('Skewness by feature. Red is right-leaning, blue is left-leaning.', fontsize=12)
    _emit(figure, 'feature_skewness_direction', config)


def plot_correlation_heatmap(correlation, config, max_features=30):
    """Heatmap of the strongest feature relationships retained in the report."""
    import matplotlib.pyplot as plt

    if correlation is None or correlation.empty:
        return
    top = correlation.reindex(correlation.correlation.abs()
                              .sort_values(ascending=False).index).head(max_features)
    names = list(dict.fromkeys(list(top['first']) + list(top['second'])))
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for _, row in top.iterrows():
        matrix.loc[row['first'], row['second']] = row.correlation
        matrix.loc[row['second'], row['first']] = row.correlation
    figure, ax = plt.subplots(figsize=(max(6., .38 * len(names)), max(5., .38 * len(names))))
    image = ax.imshow(matrix.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    figure.colorbar(image, ax=ax, fraction=.046, pad=.02)
    ax.set_title(f'Strongest {len(top)} feature relationships (Spearman)', fontsize=10)
    _emit(figure, 'feature_correlation_heatmap', config)


METADATA_COLUMNS = ['timestamp', 'kultivasi', 'hari_ke', 'n_data', 'status', 'cultivation',
                    'fold', 'split']


def original_channels(frame):
    """Every numeric column that is not index metadata, in file order.

    These are the channels as recorded, not statistics derived from them.
    """
    import pandas as _pd
    return [column for column in frame.columns
            if column not in METADATA_COLUMNS
            and _pd.api.types.is_numeric_dtype(frame[column])]


def plot_channels_per_cultivation(tables, config, group_column='cultivation', max_columns=4,
                                  letters_prefix='K'):
    """One figure per cultivation over ALL recorded channels, in each channel own units.

    The grid is sized to the channel count rather than capped, so no channel is omitted and no
    channel is silently substituted. Pooled distributions are avoided for the same reason: two
    runs on different scales merge into one misleading tail.
    """
    import matplotlib.pyplot as plt
    from math import ceil

    written = {}
    for label, group in tables.groupby(tables[group_column].to_numpy()):
        text = str(label)
        name = (f'{letters_prefix}{int(float(text)):02d}'
                if text.replace('.', '', 1).isdigit() else f'{letters_prefix}{text}')
        channels = original_channels(group)
        if not channels:
            continue
        rows = ceil(len(channels) / max_columns)
        figure, axes = plt.subplots(rows, max_columns,
                                    figsize=(3.2 * max_columns, 2.2 * rows), squeeze=False)
        for ax, column in zip(axes.flat, channels):
            values = pd.to_numeric(group[column], errors='coerce').dropna()
            if values.empty:
                ax.set_visible(False)
                continue
            ax.hist(values, bins=50, color='#4C78A8', alpha=.85)
            spread = float(values.max() - values.min())
            ax.set_title(f'{column}\nskew={float(values.skew()):+.2f}  '
                         f'range={spread:.4g}', fontsize=7)
            ax.tick_params(labelsize=5)
            ax.locator_params(axis='x', nbins=4)
        for ax in list(axes.flat)[len(channels):]:
            ax.set_visible(False)
        figure.suptitle(f'{name}: all {len(channels)} recorded channels, native units '
                        f'({len(group):,} rows)', fontsize=12)
        _emit(figure, f'{name}_all_channels_histograms', config)
        written[f'{name}_all_channels'] = f'{name}_all_channels_histograms.png'
    return written


def channels_per_cultivation_summary(tables, group_column='cultivation'):
    """Shape statistics for every recorded channel of every cultivation."""
    rows = []
    for label, group in tables.groupby(tables[group_column].to_numpy()):
        text = str(label)
        name = f'K{int(float(text)):02d}' if text.replace('.', '', 1).isdigit() else text
        for column in original_channels(group):
            values = pd.to_numeric(group[column], errors='coerce').dropna()
            if values.empty:
                continue
            skewness = float(values.skew())
            rows.append({'cultivation': name, 'channel': column, 'n': len(values),
                         'mean': values.mean(), 'std': values.std(),
                         'min': values.min(), 'p50': values.median(), 'max': values.max(),
                         'iqr': values.quantile(.75) - values.quantile(.25),
                         'skewness': skewness,
                         'skew_direction': ('right' if skewness > 0 else
                                            'left' if skewness < 0 else 'none'),
                         'excess_kurtosis': float(values.kurt()),
                         'unique': int(values.nunique())})
    return pd.DataFrame(rows)


def plot_per_cultivation(table, columns, config, group_column='cultivation', letters_prefix='K',
                         max_features=None, qq_max_points=2000, seed=42):
    """One histogram, Q-Q and skewness figure per cultivation, in that cultivation own units.

    Pooled distributions merge runs that occupy different regimes, so a single tail can be
    one cultivation rather than a property of the data. These figures keep each run separate.
    """
    import matplotlib.pyplot as plt
    from scipy import stats as scipy_stats

    if group_column not in table:
        return {}
    available = [c for c in columns if c in table]
    plotted = available if max_features is None else available[:max_features]
    if not plotted:
        return {}
    rng = np.random.default_rng(seed)
    written = {}
    for label, group in table.groupby(table[group_column].to_numpy()):
        text = str(label)
        name = (f'{letters_prefix}{int(float(text)):02d}'
                if text.replace('.', '', 1).isdigit() else f'{letters_prefix}{text}')

        # Histograms with the shape statistics in each title, sized to the channel count.
        per_row = 2 if len(plotted) > 1 else 1
        rows = (len(plotted) + per_row - 1) // per_row
        figure, axes = plt.subplots(rows, per_row, figsize=(3.2 * per_row, 2.1 * rows),
                                    squeeze=False)
        for ax, column in zip(axes.flat, plotted):
            values = pd.to_numeric(group[column], errors='coerce').dropna()
            if values.empty:
                ax.set_visible(False)
                continue
            ax.hist(values, bins=50, color='#4C78A8', alpha=.85)
            ax.set_title(f'{column}  n={len(values)}  skew={float(values.skew()):+.2f}  '
                         f'kurt={float(values.kurt()) - 3:+.2f}', fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in list(axes.flat)[len(plotted):]:
            ax.set_visible(False)
        figure.suptitle(f'{name}: histograms in native units ({len(group):,} rows)', fontsize=11)
        _emit(figure, f'{name}_feature_histograms', config)
        written[f'{name}_histograms'] = f'{name}_feature_histograms.png'

        # Normal Q-Q.
        figure, axes = plt.subplots(rows, per_row, figsize=(3.0 * per_row, 2.4 * rows),
                                    squeeze=False)
        for ax, column in zip(axes.flat, plotted):
            values = pd.to_numeric(group[column], errors='coerce').dropna()
            if len(values) < 8 or values.nunique() < 3:
                ax.set_visible(False)
                continue
            sample = values.to_numpy()
            if len(sample) > qq_max_points:
                sample = rng.choice(sample, qq_max_points, replace=False)
            scipy_stats.probplot(sample, dist='norm', plot=ax)
            ax.set_title(f'{column}  skew={float(values.skew()):+.2f}', fontsize=8)
            ax.tick_params(labelsize=6)
        for ax in list(axes.flat)[len(plotted):]:
            ax.set_visible(False)
        figure.suptitle(f'{name}: normal Q-Q. Departure from the line is shape, not error.',
                        fontsize=11)
        _emit(figure, f'{name}_feature_qq', config)
        written[f'{name}_qq'] = f'{name}_feature_qq.png'

        # Skewness direction for this cultivation only.
        summary = distribution_summary(group, plotted)
        if not summary.empty:
            ordered = summary.dropna(subset=['skewness']).sort_values('skewness')
            if not ordered.empty:
                colours = ['#C44E52' if v > 0 else '#4C72B0' for v in ordered.skewness]
                figure, ax = plt.subplots(figsize=(8, max(3., .34 * len(ordered))))
                ax.barh(ordered.feature, ordered.skewness, color=colours)
                ax.axvline(0, color='#333', linewidth=.8)
                ax.tick_params(labelsize=7)
                ax.set_title(f'{name}: skewness direction and magnitude '
                             f'(red right, blue left)', fontsize=10)
                _emit(figure, f'{name}_feature_skewness_direction', config)
                written[f'{name}_skewness'] = f'{name}_feature_skewness_direction.png'
    return written


def per_cultivation_summary(table, columns, group_column='cultivation'):
    """Tabular companion: shape statistics per cultivation, so the figures can be checked."""
    rows = []
    for label, group in table.groupby(table[group_column].to_numpy()):
        for column in [c for c in columns if c in group]:
            values = pd.to_numeric(group[column], errors='coerce').dropna()
            if values.empty:
                continue
            skewness = float(values.skew())
            rows.append({'cultivation': f'K{int(label):02d}' if str(label).isdigit() else str(label),
                         'feature': column, 'n': len(values), 'mean': values.mean(),
                         'std': values.std(), 'min': values.min(), 'max': values.max(),
                         'p50': values.median(), 'skewness': skewness,
                         'skew_direction': ('right' if skewness > 0 else
                                            'left' if skewness < 0 else 'none'),
                         'excess_kurtosis': float(values.kurt()), 'unique': int(values.nunique())})
    return pd.DataFrame(rows)


def _emit(figure, name, config):
    import matplotlib.pyplot as plt
    from io import BytesIO
    figure.tight_layout(rect=(0, .04, 1, .96))
    if config.get('figure_dir'):
        folder = Path(config['figure_dir'])
        folder.mkdir(parents=True, exist_ok=True)
        figure.savefig(folder / f'{name}.png', dpi=config.get('figure_dpi', 100),
                       bbox_inches='tight')
    plt.close(figure)
