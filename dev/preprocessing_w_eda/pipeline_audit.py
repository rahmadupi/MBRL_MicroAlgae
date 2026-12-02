"""Audit the world-model pipeline against the declared preprocessing constraints.

This is an executable audit, not a narrative: each check inspects real code or real data and
reports a verdict. A `FAIL` here means a result could be silently invalidated, so the failures
matter more than the passes.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = ('world_models.py', 'world_model_protocol.py', 'world_model_training_diagnostics.py')
PIPELINE_NOTEBOOK = 'training.ipynb'


def _source(directory, name):
    path = Path(directory) / name
    return path.read_text(encoding='utf-8') if path.is_file() else ''


def check_centred_windows(world_model_dir):
    """A centred rolling window contains later readings, so it leaks the future."""
    hits = []
    for name in SOURCES:
        text = _source(world_model_dir, name)
        for number, line in enumerate(text.splitlines(), 1):
            if 'center=True' in line and 'rolling' in line:
                hits.append(f'{name}:{number}')
    return {'check': 'no centred rolling windows', 'verdict': 'PASS' if not hits else 'FAIL',
            'detail': 'none found' if not hits else f'centred windows at {hits}'}


def check_forward_fill(world_model_dir):
    """Forward-filling invents a reading that was never recorded; back-filling leaks the future."""
    hits = []
    for name in SOURCES:
        text = _source(world_model_dir, name)
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ('ffill', 'bfill', 'backfill'):
                    hits.append(f'{name}:{node.lineno} {node.func.attr}')
                if node.func.attr == 'interpolate':
                    # torch interpolation for architecture resampling is not data imputation
                    if not str(ast.unparse(node.func.value)).startswith('torch.nn.functional'):
                        hits.append(f'{name}:{node.lineno} interpolate')
                if node.func.attr == 'fillna':
                    for keyword in node.keywords:
                        if keyword.arg == 'method':
                            hits.append(f'{name}:{node.lineno} fillna(method=...)')
    return {'check': 'no forward/back fill or frame interpolation',
            'verdict': 'PASS' if not hits else 'FAIL',
            'detail': 'none found' if not hits else f'found {hits}'}


def check_fold_local_fit(world_model_dir):
    """Learned transforms must be fitted on the training split only."""
    notebook = Path(world_model_dir) / PIPELINE_NOTEBOOK
    if not notebook.is_file():
        return {'check': 'preprocessing fitted on the training split only',
                'verdict': 'SKIP', 'detail': 'training notebook not found'}
    import json
    cells = json.loads(notebook.read_text())
    code = '\n'.join(''.join(c['source']) for c in cells['cells'] if c['cell_type'] == 'code')
    fit_lines = [line.strip() for line in code.splitlines() if 'fit_preprocessing(' in line]
    indices = [line.strip() for line in code.splitlines() if 'WindowIndex(' in line]
    good = bool(fit_lines) and all('train_frames' in line for line in fit_lines)
    indexed_on_train = bool(indices) and all('train_frames' in line for line in indices)
    return {'check': 'preprocessing fitted on the training split only',
            'verdict': 'PASS' if good and indexed_on_train else 'FAIL',
            'detail': '; '.join(fit_lines[:2] + indices[:1]) or 'no call found'}


def check_no_global_outlier_removal(world_model_dir):
    """Removing outliers fitted on all data can delete a genuine treatment response."""
    suspicious = []
    for name in SOURCES:
        text = _source(world_model_dir, name)
        for number, line in enumerate(text.splitlines(), 1):
            lowered = line.lower()
            if 'outlier' in lowered and ('drop' in lowered or 'remove' in lowered):
                suspicious.append(f'{name}:{number}')
    return {'check': 'no global outlier removal', 'verdict': 'PASS' if not suspicious else 'FAIL',
            'detail': 'none found' if not suspicious else f'at {suspicious}'}


def check_anchor_is_trailing(world_model):
    """The delta anchor must use only the recorded past."""
    import inspect
    source = inspect.getsource(world_model.history_anchor)
    trailing = 'sequence[..., -1, :]' in source or '-steps:' in source
    return {'check': 'delta anchor uses only trailing history',
            'verdict': 'PASS' if trailing else 'FAIL',
            'detail': source.splitlines()[1].strip() if len(source.splitlines()) > 1 else ''}


def check_preprocessed_alignment(preprocessed_dir, dataset_dir, cultivation=11):
    """Extracted features must not contain the target value itself."""
    path = Path(preprocessed_dir) / f'preprocessed_K{cultivation:02d}_sensor_menit.csv'
    if not path.is_file():
        return {'check': 'preprocessed features are past-only', 'verdict': 'SKIP',
                'detail': 'no preprocessed file'}
    frame = pd.read_csv(path, usecols=lambda c: c in ('timestamp', '1_ph', 'ph_mean', 'ph_last'))
    if 'ph_mean' not in frame:
        return {'check': 'preprocessed features are past-only', 'verdict': 'SKIP',
                'detail': 'ph_mean absent'}
    # A feature ending exactly at the same timestamp as its target would be contemporaneous.
    contemporaneous = float(np.corrcoef(frame['1_ph'].iloc[60:], frame['ph_mean'].iloc[60:])[0, 1])
    lagged = float(np.corrcoef(frame['1_ph'].iloc[60:], frame['ph_mean'].shift(1).iloc[60:])[0, 1])
    verdict = 'PASS' if contemporaneous < .9999 else 'FAIL'
    return {'check': 'preprocessed features are not the target itself',
            'verdict': verdict,
            'detail': f'corr(target, ph_mean)={contemporaneous:.6f}; '
                      f'with ph_mean lagged one minute={lagged:.6f}'}


def check_units_round_trip(world_model):
    """A prediction must be convertible back to engineering units."""
    needs = 'delta_mean' in world_model.__dict__ or hasattr(world_model, 'baseline_values')
    has_inverse = hasattr(world_model, 'baseline_values') and hasattr(world_model, 'target_baseline')
    return {'check': 'predictions convertible back to engineering units',
            'verdict': 'PASS' if has_inverse else 'FAIL',
            'detail': 'baseline_values/target_baseline present' if has_inverse
                      else 'no inverse path found'}


def run_audit(world_model_dir, preprocessed_dir=None, dataset_dir=None):
    import importlib
    import sys
    sys.path.insert(0, str(world_model_dir))
    world_model = importlib.import_module('world_models')
    rows = [
        check_centred_windows(world_model_dir),
        check_forward_fill(world_model_dir),
        check_fold_local_fit(world_model_dir),
        check_no_global_outlier_removal(world_model_dir),
        check_anchor_is_trailing(world_model),
        check_units_round_trip(world_model),
    ]
    if preprocessed_dir:
        rows.append(check_preprocessed_alignment(preprocessed_dir, dataset_dir))
    table = pd.DataFrame(rows)
    counts = table.verdict.value_counts().to_dict()
    table.attrs['summary'] = counts
    return table
