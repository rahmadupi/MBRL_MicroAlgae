"""Build the preprocessed datasets: source-cadence statistics on the target grid.

For each cultivation, read the five-second source and the one-minute target, attach the windowed
statistics computed from the source onto the target grid, and write
`preprocessed_K<nn>_sensor_menit.csv` beside the originals. The originals are never modified.

Run from the project root:

    PYTHONPATH=dev/world_model:dev/preprocessing_w_eda python \
        dev/preprocessing_w_eda/preprocess.py \
        --source-interval 5 --target-interval 60 --window-minutes 60 --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import feature_extraction as fx

DEFAULT_ROOT = Path(__file__).resolve().parents[1]
RAW_MARKER = 'preprocessed_'
WINDOW_SLOTS = ('mean', 'median', 'min', 'max', 'std', 'iqr', 'delta', 'slope',
                'skewness', 'kurtosis', 'last', 'growth_rate_per_hour')


def _slot_values(series, slot, samples, interval_seconds, window_hours):
    """One trailing-window statistic, evaluated at every source timestamp."""
    rolling = series.rolling(samples, min_periods=samples)
    if slot == 'median':
        return rolling.median()
    if slot == 'iqr':
        return rolling.quantile(.75) - rolling.quantile(.25)
    if slot == 'delta':
        return series - series.shift(samples - 1)
    if slot == 'last':
        return rolling.apply(lambda part: part[-1], raw=True)
    if slot == 'growth_rate_per_hour':
        first = rolling.apply(lambda part: part[0], raw=True)
        last = rolling.apply(lambda part: part[-1], raw=True)
        valid = (first > 0) & (last > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            rate = np.log(last / first) / window_hours
        return rate.where(valid)
    if slot == 'skewness':
        return rolling.skew()
    if slot == 'kurtosis':
        return rolling.kurt()
    if slot == 'slope':
        index = pd.Series(np.arange(len(series)), index=series.index)
        mean_t = index.rolling(samples, min_periods=samples).mean()
        mean_x = rolling.mean()
        cov = ((index - mean_t) * (series - mean_x)).rolling(samples, min_periods=samples).mean()
        var = (index - mean_t).pow(2).rolling(samples, min_periods=samples).mean()
        hours = interval_seconds / fx.SECONDS_PER_HOUR
        return (cov / var.replace(0, np.nan)) / hours
    return getattr(rolling, slot)()


def build_preprocessed(source, target, source_interval_seconds, window_minutes=60,
                       timestamp_column='timestamp', min_high_moment_samples=60):
    """Source features on the target grid. Returns (frame, report).

    Every value at a target timestamp summarises the trailing window ending there, so a row
    describes the recent past and never a future reading.
    """
    samples = int(round(window_minutes * 60 / source_interval_seconds))
    high_moments = samples >= min_high_moment_samples

    source_parsed = pd.to_datetime(source[timestamp_column], errors='coerce')
    order = np.argsort(source_parsed.to_numpy(), kind='stable')
    source = source.iloc[order]
    source_parsed = source_parsed.iloc[order]

    target_parsed = pd.to_datetime(target[timestamp_column], errors='coerce')
    usable = target_parsed.notna()
    aligned = source.set_index(source_parsed).sort_index()

    observed = source_parsed.diff().dt.total_seconds().mode()
    observed = float(observed.iloc[0]) if len(observed) else np.nan
    if np.isfinite(observed) and not np.isclose(observed, source_interval_seconds):
        raise ValueError(f'Declared source_interval_seconds={source_interval_seconds} but the '
                         f'file cadence is {observed:g}s.')
    if len(source) < samples:
        raise ValueError(f'{len(source)} source readings cannot fill a {samples}-sample window.')

    specs = {channel: spec for channel, spec in fx.feature_specs().items()
             if channel in source.columns}
    features, report_rows = {}, []
    for channel, (family, short, names) in specs.items():
        values = pd.to_numeric(aligned[channel], errors='coerce').astype(float)
        row = {'channel': channel, 'family': family, 'source_samples': int(values.notna().sum()),
               'window_samples': samples, 'features_written': 0, 'features_skipped': []}
        for slot in WINDOW_SLOTS:
            name = f'{short}_{slot}'
            if name not in names:
                row['features_skipped'].append(f'{slot}: not defined for {family}')
                continue
            if slot in ('skewness', 'kurtosis') and not high_moments:
                row['features_skipped'].append(f'{slot}: {samples} < {min_high_moment_samples}')
                continue
            at_source = _slot_values(values, slot, samples, source_interval_seconds,
                                     window_minutes / 60.)
            series = pd.Series(at_source.to_numpy(), index=values.index)
            features[name] = series.reindex(target_parsed[usable], method='ffill',
                                            tolerance=pd.Timedelta(
                                                seconds=source_interval_seconds)).to_numpy()
            row['features_written'] += 1
        report_rows.append(row)

    for channel, (family, short, names) in specs.items():
        if family not in ('dose_pump', 'held_actuator'):
            continue
        values = pd.to_numeric(aligned[channel], errors='coerce').astype(float).fillna(0.)
        active = values.gt(0).astype(float)
        per_minute = pd.DataFrame({'total': values, 'active': active}).resample('1min').agg(
            {'total': 'sum', 'active': 'sum'})
        rolling = lambda column: per_minute[column].rolling(window_minutes,
                                                            min_periods=window_minutes)
        minute_steps = int(round(60 / source_interval_seconds))
        if family == 'dose_pump':
            computed = {
                f'{short}_total_dose': rolling('total').sum(),
                f'{short}_activation_minutes': rolling('active').sum() * source_interval_seconds / 60.,
                f'{short}_activation_count': rolling('active').apply(
                    lambda part: float(np.count_nonzero(part)), raw=True),
                f'{short}_duty_cycle': rolling('active').mean() / minute_steps,
            }
        else:
            computed = {
                f'{short}_duty_cycle': rolling('active').mean() / minute_steps,
                f'{short}_mean_intensity': rolling('total').mean() / minute_steps,
                f'{short}_active_minutes': rolling('active').sum() * source_interval_seconds / 60.,
                f'{short}_activation_count': rolling('active').apply(
                    lambda part: float(np.count_nonzero(part)), raw=True),
            }
        row = next(r for r in report_rows if r['channel'] == channel)
        for name, series in computed.items():
            if name not in names:
                continue
            features[name] = series.reindex(target_parsed[usable]).to_numpy()
            row['features_written'] += 1

    frame = pd.concat([target, pd.DataFrame(features, index=target.index)], axis=1)
    report = pd.DataFrame(report_rows)
    report.attrs.update({
        'source_interval_seconds': source_interval_seconds,
        'target_rows': int(len(target)), 'usable_target_rows': int(usable.sum()),
        'window_minutes': window_minutes, 'window_samples': samples,
        'high_moments_available': high_moments, 'features_written': len(features),
        'source_only_channels': sorted(set(fx.feature_specs()) - set(source.columns)),
        'target_columns_replaced': sorted(c for c in features if c in target.columns),
        'target_columns_added': sorted(c for c in features if c not in target.columns),
    })
    return frame, report


def write_preprocessed(dataset_dir, cultivations, source_interval, target_interval,
                       window_minutes, prefix=RAW_MARKER, overwrite=False,
                       min_high_moment_samples=60, output_dir=None):
    """One preprocessed file per cultivation. Originals are never modified."""
    dataset_dir = Path(dataset_dir)
    destination = Path(output_dir) if output_dir else dataset_dir
    destination.mkdir(parents=True, exist_ok=True)
    source_suffix = '5detik' if source_interval == 5 else 'menit'
    target_suffix = 'menit' if target_interval == 60 else f'{target_interval}detik'
    if source_interval == target_interval:
        raise ValueError('Source and target cadence are the same; there is nothing to aggregate.')

    written, manifests = [], []
    for cultivation in cultivations:
        source_path = dataset_dir / f'K{cultivation:02d}_sensor_{source_suffix}.csv'
        target_path = dataset_dir / f'K{cultivation:02d}_sensor_{target_suffix}.csv'
        for path in (source_path, target_path):
            if not path.is_file():
                raise FileNotFoundError(f'Missing {path.name}; no cadence is synthesized.')

        out_path = destination / f'{prefix}K{cultivation:02d}_sensor_{target_suffix}.csv'
        if out_path.is_file() and not overwrite:
            raise FileExistsError(f'{out_path.name} exists; pass --overwrite to regenerate.')
        source = pd.read_csv(source_path)
        target = pd.read_csv(target_path)
        frame, report = build_preprocessed(
            source, target, source_interval, window_minutes,
            min_high_moment_samples=min_high_moment_samples)
        frame.to_csv(out_path, index=False)

        attrs = report.attrs
        manifests.append({
            'cultivation': cultivation, 'output': out_path.name,
            'source': source_path.name, 'target': target_path.name,
            'source_interval_seconds': source_interval,
            'target_interval_seconds': target_interval,
            'window_minutes': window_minutes, 'window_samples': attrs['window_samples'],
            'rows': int(len(frame)), 'columns': int(frame.shape[1]),
            'features_written': attrs['features_written'],
            'high_moments_available': attrs['high_moments_available'],
            'target_columns_replaced': attrs['target_columns_replaced'],
            'target_columns_added_count': len(attrs['target_columns_added']),
            'source_only_channels': attrs['source_only_channels'],
            'channels': report.to_dict('records'),
        })
        written.append(out_path)
        print(f'wrote {out_path.name}: {frame.shape[0]} rows x {frame.shape[1]} columns '
              f'({attrs["features_written"]} features from {attrs["window_samples"]}-sample windows)')
    return written, manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-dir', default=str(DEFAULT_ROOT / 'dataset'))
    parser.add_argument('--cultivations', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--source-interval', type=int, default=5,
                        help='Cadence of the statistics source (seconds).')
    parser.add_argument('--target-interval', type=int, default=60,
                        help='Cadence of the output grid (seconds).')
    parser.add_argument('--window-minutes', type=int, default=60,
                        help='Trailing window each statistic summarises.')
    parser.add_argument('--min-high-moment-samples', type=int, default=60)
    parser.add_argument('--output-dir', default=None,
                        help='Defaults to the dataset folder, beside the originals.')
    parser.add_argument('--prefix', default=RAW_MARKER)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--manifest', default=None,
                        help='Where to write the JSON manifest. Defaults beside the outputs.')
    args = parser.parse_args(argv)

    written, manifests = write_preprocessed(
        args.dataset_dir, args.cultivations, args.source_interval, args.target_interval,
        args.window_minutes, prefix=args.prefix, overwrite=args.overwrite,
        min_high_moment_samples=args.min_high_moment_samples, output_dir=args.output_dir)

    destination = Path(args.output_dir) if args.output_dir else Path(args.dataset_dir)
    manifest_path = Path(args.manifest) if args.manifest else destination / (
        f'{args.prefix}manifest_{args.target_interval}s.json')
    manifest_path.write_text(json.dumps({
        'generated': pd.Timestamp.now().isoformat(timespec='seconds'),
        'source_interval_seconds': args.source_interval,
        'target_interval_seconds': args.target_interval,
        'window_minutes': args.window_minutes,
        'min_high_moment_samples': args.min_high_moment_samples,
        'note': 'Statistical features are computed from the source cadence and attached to the '
                'target grid. Raw columns are copied unchanged. Original files are not modified.',
        'files': manifests}, indent=2), encoding='utf-8')
    print(f'{len(written)} files written; manifest {manifest_path}')


if __name__ == '__main__':
    main()
