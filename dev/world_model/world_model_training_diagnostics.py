"""Selected-checkpoint diagnostics; never used in the optimizer or selection score."""

import numpy as np
import pandas as pd


def validity_rows(predicted, targets, cohort, step, interval):
    rows = []
    for j, name in enumerate(targets):
        values = predicted[:, j]
        finite = np.isfinite(values)
        nonnegative = name not in ['1_ph', '1_temp_air(C)', '2_temp(C)']
        negative = finite & (values < 0) if nonnegative else np.zeros(len(values), bool)
        ph_bad = finite & ((values < 0) | (values > 14)) if name == '1_ph' else np.zeros(len(values), bool)
        rows.append({'cohort': cohort, 'target': name, 'rollout_step': step,
                     'horizon_seconds': step * interval, 'predictions': len(values),
                     'nonfinite': int((~finite).sum()), 'negative': int(negative.sum()),
                     'ph_outside_0_14': int(ph_bad.sum()),
                     'minimum_prediction': float(values[finite].min()) if finite.any() else np.nan,
                     'maximum_negative_magnitude': float(-values[negative].min()) if negative.any() else 0.,
                     'mean_negative_magnitude': float(-values[negative].mean()) if negative.any() else 0.})
    return rows


def event_response_diagnostics(wm, fitted, frames, config):
    options = config.get('response_diagnostics', {})
    if not options.get('enabled', False):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    interval = wm.time_settings(config)['sampling_interval_seconds']
    history_steps = wm.time_settings(config)['history_steps']
    horizons = options.get('horizons_minutes', [1, 5, 15])
    steps = sorted(set(wm.duration_steps(h, interval) for h in horizons))
    if not steps or min(steps) < 1:
        raise ValueError('Response horizons must be positive.')
    per_action = options.get('events_per_action', 2)
    background = options.get('no_event_starts', 4)
    fraction = options.get('response_fraction', .1)
    tolerance = options.get('direction_tolerance', 1e-8)
    if per_action < 1 or background < 1 or not 0 < fraction <= 1 or tolerance < 0:
        raise ValueError('Invalid event-response diagnostic limits/thresholds.')
    targets = wm.target_order(fitted['preprocessing'])
    features = wm.feature_order(fitted['preprocessing'])
    maximum = max(steps)
    rng = np.random.default_rng(config.get('sampling_seed', config['seed']))
    origins, coverage, stores = [], [], {}
    for k, frame in sorted(frames.items()):
        valid = wm.observed_rows(frame, interval, features) & np.isfinite(frame[targets].to_numpy()).all(axis=1)
        lengths = wm.continuous_run_lengths(valid, frame.timestamp, interval)
        eligible = np.flatnonzero(lengths >= history_steps + maximum) - maximum + 1
        groups = wm.wp.treatment_groups(frame, eligible, wm.ACTIONS, interval)
        changes = np.zeros(len(frame), bool)
        for action in wm.ACTIONS[:3]:
            changes |= frame[action].to_numpy() > 0
        for action in wm.ACTIONS[3:]:
            values = frame[action].to_numpy()
            changes[1:] |= values[1:] != values[:-1]
        cumulative = np.r_[0, changes.cumsum()]
        no_event = eligible[(cumulative[eligible + maximum] - cumulative[eligible]) == 0]
        groups = {**groups, 'no_event': no_event}
        for group, candidates in groups.items():
            count = background if group == 'no_event' else per_action
            chosen = np.sort(rng.choice(candidates, min(len(candidates), count), replace=False))
            origins.extend((k, int(i), group) for i in chosen)
            coverage.append({'cultivation': k, 'group': group, 'eligible_origins': len(candidates),
                             'selected_origins': len(chosen),
                             'status': 'available' if len(candidates) else 'unavailable; no complete eligible segment',
                             'definition': ('no positive dose or aeration/lamp change during forecast'
                                            if group == 'no_event' else 'logged dose/change at first predicted reading')})
        stores[k] = {'features': frame[features].to_numpy(np.float32),
                     'targets': frame[targets].to_numpy(np.float32),
                     'clock': wm.clock_features(frame.timestamp, frame.timestamp.iloc[0]),
                     'timestamp': frame.timestamp}
    if not origins:
        return pd.DataFrame(), pd.DataFrame(coverage), pd.DataFrame()
    histories = np.stack([stores[k]['features'][i-history_steps:i] for k, i, _ in origins])
    initial = np.stack([stores[k]['targets'][i-1] for k, i, _ in origins])
    observed = np.stack([stores[k]['targets'][i:i+maximum] for k, i, _ in origins])
    forecasts, validity = [], []
    for step in wm.progress(range(maximum), enabled=config.get('progress_bars', False),
                            desc='Selected-checkpoint event response', unit='step'):
        extras = np.stack([np.r_[stores[k]['features'][i+step, -len(wm.ACTIONS):],
                                  stores[k]['clock'][i+step]] for k, i, _ in origins])
        latest = np.full((len(origins), len(targets)), np.nan, np.float32)
        anchor_values = wm.history_anchor(histories, wm.baseline_window_steps(fitted['preprocessing']))
        for j, name in enumerate(targets):
            if name in features:
                # The model was trained against the trailing-mean anchor; feeding the raw
                # last reading here would score a different estimator than the artifact.
                latest[:, j] = anchor_values[:, features.index(name)]
        raw = {'sequence': histories, 'extra': extras, 'latest': latest,
               'truth': observed[:, step],
               'sampling_interval_seconds': interval,
               'observation_operator': wm.time_settings(config)['observation_operator']}
        predicted, _ = wm.predict(fitted, wm.transform(raw, fitted['preprocessing']))
        forecasts.append(predicted)
        for group in sorted(set(group for _, _, group in origins)):
            mask = np.array([g == group for _, _, g in origins])
            validity.extend(validity_rows(predicted[mask], targets, group, step+1, interval))
        next_row = histories[:, -1].copy()
        for j, name in enumerate(targets):
            if name in features:
                next_row[:, features.index(name)] = predicted[:, j]
        next_row[:, -len(wm.ACTIONS):] = extras[:, :len(wm.ACTIONS)]
        histories = np.concatenate([histories[:, 1:], next_row[:, None]], axis=1)
    forecasts = np.stack(forecasts, axis=1)
    rows = []
    for n, (k, origin, group) in enumerate(origins):
        for h in steps:
            for j, name in enumerate(targets):
                truth, prediction = observed[n, :h, j], forecasts[n, :h, j]
                actual_delta, forecast_delta = truth - initial[n, j], prediction - initial[n, j]
                amplitude = float(np.max(np.abs(actual_delta)))
                threshold = fraction * amplitude
                actual_cross = np.flatnonzero(np.abs(actual_delta) >= threshold) if amplitude > tolerance else []
                predicted_cross = (np.flatnonzero(np.abs(forecast_delta) >= threshold)
                                   if amplitude > tolerance else [])
                finite = np.isfinite(prediction).all()
                rows.append({'cultivation': k, 'origin_index': origin,
                             'timestamp': stores[k]['timestamp'].iloc[origin].isoformat(),
                             'group': group, 'target': name, 'horizon_minutes': h*interval/60,
                             'initial_observed_value': float(initial[n, j]),
                             'actual_change': float(actual_delta[-1]),
                             'predicted_change': float(forecast_delta[-1]),
                             'direction_correct': bool(np.sign(actual_delta[-1]) == np.sign(forecast_delta[-1]))
                                                  if finite and abs(actual_delta[-1]) > tolerance else None,
                             'actual_response_amplitude': amplitude,
                             'predicted_response_amplitude': float(np.max(np.abs(forecast_delta))) if finite else np.nan,
                             'response_threshold': threshold,
                             'actual_response_delay_seconds': float((actual_cross[0]+1)*interval) if len(actual_cross) else np.nan,
                             'predicted_response_delay_seconds': float((predicted_cross[0]+1)*interval) if len(predicted_cross) else np.nan,
                             'endpoint_absolute_error': float(abs(prediction[-1]-truth[-1])),
                             'trajectory_RMSE': float(np.sqrt(np.mean((prediction-truth)**2))),
                             'persistence_trajectory_RMSE': float(np.sqrt(np.mean(actual_delta**2))),
                             'prediction_status': 'valid' if finite else 'invalid_nonfinite',
                             'interpretation': 'conditional logged-action association; not a causal treatment effect'})
    return pd.DataFrame(rows), pd.DataFrame(coverage), pd.DataFrame(validity)


def action_response_gate(response, coverage, config):
    """Check required per-action response diagnostics without overcounting targets.

    This is a screening diagnostic, not causal validation or full RL authorization.
    Direction agreement near 0.5 is weak evidence for a directional response.

    The gate averages target-level direction results within each unique forecast origin
    before averaging origins. The no-event cohort is reported as context, not used as a
    pass criterion.
    """
    options = config.get('action_response_gate', {})
    minimum_origins = int(options.get('min_origins_per_action', 10))
    required_actions = options.get('required_actions', config.get('actions'))
    if required_actions is None:
        required_actions = ([] if response is None or not len(response) else
                            sorted(set(response.group) - {'no_event'}))
    elif isinstance(required_actions, str):
        required_actions = [required_actions]
    required_actions = list(dict.fromkeys(required_actions))
    if not options.get('enabled', True):
        return {'action_response_screen_pass': None, 'rl_eligible': False,
                'rl_eligibility_status': 'not_assessed', 'gate_status': 'disabled',
                'gate_scope': 'response screening only; not causal validation or RL approval',
                'required_actions': required_actions, 'per_action': []}
    if response is None or not len(response):
        return {'action_response_screen_pass': False, 'rl_eligible': False,
                'rl_eligibility_status': 'not_assessed', 'gate_status': 'no_response_diagnostics',
                'gate_scope': 'response screening only; not causal validation or RL approval',
                'reason': 'response diagnostics produced no rows',
                'min_direction_agreement': options.get('min_direction_agreement', .60),
                'min_events_per_action': options.get('min_events_per_action', 10),
                'min_origins_per_action': minimum_origins,
                'required_actions': required_actions,
                'failed_required_actions': required_actions,
                'per_action': [{'action': action, 'status': 'unavailable', 'events': 0,
                                'origins': 0, 'cultivations': 0,
                                'direction_agreement': None}
                               for action in required_actions]}
    minimum_agreement = float(options.get('min_direction_agreement', .60))
    minimum_events = int(options.get('min_events_per_action', 10))
    horizon = options.get('horizon_minutes')
    if horizon is not None:
        response = response[response.horizon_minutes == float(horizon)]
    # Coverage carries a row per group even when nothing eligible exists, so membership
    # alone would mark an unavailable action as gradeable.
    available = (set(coverage.loc[coverage.status.astype(str).str.startswith('available'), 'group'])
                 if coverage is not None and len(coverage) else set())
    action_groups = list(dict.fromkeys(required_actions +
                                       sorted(set(response.group) - {'no_event'})))
    per_action, reasons = [], []
    for group in action_groups:
        rows = response[response.group == group]
        decided = rows[rows.direction_correct.notna()]
        keys = decided[['cultivation', 'origin_index']].drop_duplicates()
        origins = int(len(keys))
        cultivations = int(keys.cultivation.nunique()) if origins else 0
        origin_agreement = decided.groupby(['cultivation', 'origin_index']).direction_correct.mean()
        agreement = float(origin_agreement.mean()) if len(origin_agreement) else float('nan')
        if group not in available:
            per_action.append({'action': group, 'status': 'unavailable',
                               'events': 0, 'origins': 0, 'cultivations': 0,
                               'direction_agreement': None})
            if group in required_actions:
                reasons.append(f'{group}: no eligible event in the validation cohort')
            continue
        status = 'available'
        if origins < minimum_origins:
            status = 'insufficient_origins'
            if group in required_actions:
                reasons.append(f'{group}: {origins} independent origins < {minimum_origins}')
        elif origins < minimum_events:
            status = 'insufficient_events'
            if group in required_actions:
                reasons.append(f'{group}: {origins} decided origins < {minimum_events}')
        elif not np.isfinite(agreement) or agreement < minimum_agreement:
            status = 'weak_response'
            if group in required_actions:
                reasons.append(f'{group}: direction agreement {agreement:.2f} < {minimum_agreement:.2f}')
        per_action.append({'action': group, 'status': status,
                           'events': origins, 'origins': origins,
                           'cultivations': cultivations,
                           'direction_agreement': None if not np.isfinite(agreement) else round(agreement, 4)})
    control = response[(response.group == 'no_event') & response.direction_correct.notna()]
    control_keys = control[['cultivation', 'origin_index']].drop_duplicates()
    control_by_origin = control.groupby(['cultivation', 'origin_index']).direction_correct.mean()
    control_agreement = float(control_by_origin.mean()) if len(control_by_origin) else float('nan')
    statuses = {row['action']: row['status'] for row in per_action}
    usable = [action for action in action_groups if statuses.get(action) == 'available']
    eligible = bool(required_actions) and all(statuses.get(action) == 'available'
                                               for action in required_actions)
    if not eligible and not reasons:
        reasons.append('one or more required actions did not pass the response screen')
    return {'action_response_screen_pass': eligible,
            'rl_eligible': False,
            'rl_eligibility_status': 'not_assessed',
            'gate_scope': 'response screening only; not causal validation or RL approval',
            'gate_status': 'pass' if eligible else 'fail',
            'reason': '; '.join(reasons) if reasons else 'all required actions passed the response screen',
            'min_direction_agreement': minimum_agreement,
            'min_events_per_action': minimum_events,
            'min_origins_per_action': minimum_origins,
            'control_direction_agreement': (None if not np.isfinite(control_agreement)
                                            else round(control_agreement, 4)),
            'control_origins': int(len(control_keys)),
            'required_actions': required_actions,
            'failed_required_actions': [action for action in required_actions
                                       if statuses.get(action) != 'available'],
            'usable_actions': usable,
            'per_action': per_action}


def loss_weight_review(wm, preprocessing):
    """Per-target effective point-loss weights, grouped by what each channel is.

    The weight is delta_scale/level_std. An output-only label has no input history and a
    much larger delta spread relative to its level spread than a measured sensor, so it
    earns a large weight; clipping to the declared bounds then flattens every measured
    channel to the floor. In the 60S run that put two output-only labels and one derived
    duplicate roughly four times above every measured channel, which is the mechanism
    behind a model that stays at its persistence initialization on the sensor channels.
    """
    weights = wm.point_loss_weights(preprocessing)
    targets = wm.target_order(preprocessing)
    history = wm.feature_order(preprocessing)
    derived = set((preprocessing.get('derived_outputs') or {}).keys())
    rows = []
    for name, weight in zip(targets, weights):
        kind = 'derived' if name in derived else ('measured' if name in history else 'output_only')
        rows.append({'target': name, 'kind': kind, 'weight': float(weight)})
    table = pd.DataFrame(rows)
    measured = table.loc[table.kind.eq('measured'), 'weight']
    median = float(measured.median()) if len(measured) else float('nan')
    table['relative_to_measured_median'] = table.weight / median if np.isfinite(median) and median > 0 else np.nan
    return table


def action_sensitivity(wm, fitted, raw, sigmas=3.):
    """How far the prediction moves when one action input is perturbed.

    This is the diagnostic the RL gate stands on: a policy explores actions, so a model
    whose output barely reacts to them cannot be used for control no matter how accurate
    its levels are. Reported in natural units and as a fraction of the typical prediction
    error, which is the scale that decides whether the action signal is usable.

    Inputs are already standardised by `wm.transform`, so the perturbation is expressed in
    those units: `sigmas` standard deviations of the action channel as the model sees it.
    """
    prepared = wm.transform(raw, fitted['preprocessing'])
    baseline, _ = wm.predict(fitted, prepared)
    error = float(np.median(np.abs(baseline - raw['truth'])))
    actions = wm.ACTIONS
    rows = []
    for index, name in enumerate(actions):
        perturbed = {key: (value.copy() if isinstance(value, np.ndarray) else value)
                     for key, value in prepared.items()}
        perturbed['extra'][:, index] += float(sigmas)
        moved, _ = wm.predict(fitted, perturbed)
        shift = float(np.median(np.abs(moved - baseline)))
        rows.append({'action': name, 'sigmas_perturbed': float(sigmas),
                     'median_shift_native': shift,
                     'median_abs_error_native': error,
                     'shift_fraction_of_error': (shift / error) if error > 0 else np.nan,
                     'shift_native_per_sigma': shift / float(sigmas)})
    return pd.DataFrame(rows)


def action_coverage_limitations(coverage):
    """Record per-action gradeable-event counts so dataset limits travel with the artifact."""
    if coverage is None or not len(coverage):
        return []
    rows = []
    for _, row in coverage.iterrows():
        eligible = row.get('eligible_origins')
        rows.append({'action': row.get('group'),
                     'eligible_origins': None if eligible is None else int(eligible),
                     'selected_origins': None if row.get('selected_origins') is None else int(row['selected_origins']),
                     'status': row.get('status'),
                     'gradeable': bool(eligible) if eligible is not None else False})
    return rows
