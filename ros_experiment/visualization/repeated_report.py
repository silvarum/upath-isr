"""Aggregate independent navigation repeats without overweighting long runs."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

QUANTILES = (25, 50, 75, 90, 95, 99)


def sample_statistics(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Timing sample must be nonempty, finite, nonnegative and one-dimensional')
    return {'count': len(values), 'mean_ms': float(values.mean()),
            'std_ms': float(values.std(ddof=1)) if len(values) > 1 else None,
            'min_ms': float(values.min()), 'max_ms': float(values.max()),
            **{f'p{q}_ms': float(np.percentile(values, q, method='linear')) for q in QUANTILES},
            'over_budget_count': int((values > 100).sum()),
            'over_budget_fraction': float((values > 100).mean())}


def aggregate_runs(runs):
    per_run = [sample_statistics(run) for run in runs]
    if not per_run:
        raise ValueError('At least one run is required')
    arrays = [np.asarray(run, dtype=float) for run in runs]
    values = np.concatenate(arrays)
    weights = np.concatenate([np.full(len(run), 1. / (len(runs)*len(run))) for run in arrays])
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    cdf = np.cumsum(weights[order])
    balanced = {
        'run_count': len(runs), 'count': len(values),
        'mean_ms': float(np.mean([s['mean_ms'] for s in per_run])),
        'min_ms': float(values.min()), 'max_ms': float(values.max()),
        **{f'p{q}_ms': float(sorted_values[min(len(values)-1,
            np.searchsorted(cdf, q/100.-1e-12, side='left'))]) for q in QUANTILES},
        'over_budget_count': sum(s['over_budget_count'] for s in per_run),
        'over_budget_fraction': float(np.mean([s['over_budget_fraction'] for s in per_run]))}
    metric_names = ('count', 'mean_ms', 'min_ms', *[f'p{q}_ms' for q in QUANTILES],
                    'max_ms', 'over_budget_count', 'over_budget_fraction')
    variation = {}
    for key in metric_names:
        metric = [s[key] for s in per_run]
        variation[key] = {'mean': float(np.mean(metric)),
                          'sample_sd': float(np.std(metric, ddof=1)) if len(metric) > 1 else None,
                          'min': min(metric), 'max': max(metric)}
    return {'equal_run_weight': balanced, 'pooled_calls': sample_statistics(values),
            'per_run': per_run, 'variation_between_runs': variation}


def worker_restart_indices(metrics, log):
    """Identify timed synchronous worker restarts using diagnostics and the ROS log."""
    ready = {int(pid) for pid in re.findall(r'worker ready:.*?"model_pid"\s*:\s*(\d+)', log)}
    restarts = set()
    previous_pid = None
    for index, values in enumerate(metrics):
        pid = values.get('model_pid')
        if not isinstance(pid, int) or pid <= 0:
            continue
        unmeasured = values.get('plugin_unmeasured_time_ms', 0)
        if (previous_pid is not None and pid != previous_pid and pid in ready
                and unmeasured >= max(1000, 0.5 * values['plugin_total_time_ms'])):
            restarts.add(index)
        previous_pid = pid
    return restarts


def make_report(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    trials = [t for t in manifest['trials'] if t['status'] == 'complete']
    if len(trials) != manifest['repeats']:
        raise ValueError('All predeclared repeats must be complete before aggregation')
    out = manifest_path.parent
    device = manifest.get('device', 'cuda:0')
    expected_mode = manifest.get('execution_mode', 'cuda_graph' if device == 'cuda:0' else 'torchscript_frozen')
    calls, scenarios, run_rows = [], {}, []
    for name in manifest['scenarios']:
        groups = {'all': [], 'without_worker_restarts': [], 'cache_hit': [], 'cache_miss': []}
        restart_calls = []
        navigation = []
        for trial in trials:
            directory = out/Path(trial['suite_directory'])/name
            result = json.loads((directory/'result.json').read_text())
            metrics = [d['values'] for d in result['diagnostics']
                       if d['state'] == 'upath' and 'plugin_total_time_ms' in d['values']]
            if not metrics or result['device'] != device:
                raise ValueError(f'{directory}: missing {device} timings')
            if not all(v.get('model_execution_mode') == expected_mode for v in metrics):
                raise ValueError(f'{directory}: unexpected inference mode')
            errors = sum(d['state'] == 'error' for d in result['diagnostics'])
            canceled = sum(d['state'] == 'canceled' for d in result['diagnostics'])
            navigation.append({'trial': trial['number'], 'status': result['status'],
                               'action_status': result['action_status'],
                               'error_code': result['error_code'], 'error_diagnostic_events': errors,
                               'canceled_diagnostic_events': canceled,
                               'ground_truth_error_m': result['ground_truth_error_m']})
            log = directory / 'simulation.log'
            restart_indices = worker_restart_indices(metrics, log.read_text(errors='replace')) if log.exists() else set()
            kept = [v for i, v in enumerate(metrics) if i not in restart_indices]
            if not kept:
                raise ValueError(f'{directory}: no timings remain after worker restart exclusion')
            groups['without_worker_restarts'].append([v['plugin_total_time_ms'] for v in kept])
            for group in ('all', 'cache_hit', 'cache_miss'):
                selected = [v['plugin_total_time_ms'] for v in metrics
                            if group == 'all' or bool(v.get('factor_cache_hit')) == (group == 'cache_hit')]
                if selected:
                    groups[group].append(selected)
            stats = sample_statistics([v['plugin_total_time_ms'] for v in metrics])
            run_rows.append({'trial': trial['number'], 'scenario': name,
                             'navigation_status': result['status'], **stats,
                             'cache_hits': sum(bool(v.get('factor_cache_hit')) for v in metrics),
                             'cache_misses': sum(not v.get('factor_cache_hit', False) for v in metrics),
                             'error_diagnostic_events': errors, 'canceled_diagnostic_events': canceled,
                             'directory': str(directory)})
            for index, v in enumerate(metrics, 1):
                restart = index - 1 in restart_indices
                if restart:
                    restart_calls.append({'trial': trial['number'], 'call_index': index,
                                          'latency_ms': v['plugin_total_time_ms'], 'model_pid': v['model_pid']})
                calls.append({'trial': trial['number'], 'scenario': name, 'call_index': index,
                              'worker_restart': restart, 'cache_hit': v.get('factor_cache_hit', False),
                              **{k: v.get(k) for k in ('plugin_total_time_ms', 'inference_time_ms',
                                   'model_forward_time_ms', 'core_search_call_time_ms',
                                   'worker_exchange_time_ms', 'plugin_unmeasured_time_ms', 'expansions',
                                   'model_pid')}})
        scenarios[name] = {'navigation': navigation,
                           'nav2_goals_reached': sum(r['action_status'] == 4 and r['error_code'] == 0 for r in navigation),
                           'worker_restart_calls': restart_calls,
                           'groups': {key: aggregate_runs(values) for key, values in groups.items() if values}}
    summary = {
        'repeats': manifest['repeats'], 'scenarios': scenarios,
        'device': device, 'execution_mode': expected_mode,
        'methodology': manifest['methodology'], 'manifest': str(manifest_path),
        'scope': 'UPath createPlan: costmap snapshot + model preparation/cache/inference + A* + ROS path',
        'excluded': ['initial model loading/warmup outside createPlan',
                     'diagnostics publication/logging after timing boundary', 'ROS action transport'],
        'initialization_timing': 'Synchronous worker restarts inside createPlan are included in timing',
        'counting': 'N counts completed timings. Error/cancellation events can accompany already-timed calls; '
                    'they are not added to N and cannot establish a complete count of all attempts.',
        'per_run_rows': run_rows}
    (out/'statistics.json').write_text(json.dumps(summary, indent=2))
    for filename, rows in (('calls.csv', calls), ('per_run.csv', run_rows)):
        with (out/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    aggregate_rows = []
    for name, data in scenarios.items():
        for group, aggregation in data['groups'].items():
            for method in ('equal_run_weight', 'pooled_calls'):
                aggregate_rows.append({'scenario': name, 'group': group, 'method': method,
                                       **aggregation[method]})
    keys = list(dict.fromkeys(k for row in aggregate_rows for k in row))
    with (out/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader(); writer.writerows(aggregate_rows)
    lines = [
        '# UPF navigation results',
        '',
        f"{manifest['repeats']} independent runs per scenario with {device} inference ({expected_mode}).",
        'Latency percentiles use the inverse of the average of the per-run empirical CDFs.',
        'The journal table uses the `without_worker_restarts` group. The raw sample and all navigation outcomes are retained.',
        '',
        '| Scenario | Calls | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | Nav2 goals | Excluded restarts |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, data in scenarios.items():
        stats = data['groups']['without_worker_restarts']['equal_run_weight']
        quantiles = ' | '.join(f"{stats[f'p{q}_ms']:.2f}" for q in (50, 95, 99))
        lines.append(
            f"| {name} | {stats['count']} | {quantiles} | {stats['max_ms']:.2f} | "
            f"{data['nav2_goals_reached']}/{manifest['repeats']} | {len(data['worker_restart_calls'])} |"
        )
    retained = [row for row in calls if not row['worker_restart']]
    misses = [row for row in retained if not row['cache_hit']]
    hit_share = 100 * (len(retained) - len(misses)) / len(retained)
    lines += ['', f"Prediction cache hit share after restart exclusion: {hit_share:.2f}%."]
    forward = [row['model_forward_time_ms'] for row in misses if row['model_forward_time_ms'] is not None]
    if forward:
        lines.append(f"Median fresh-prediction forward/planning times: {np.median(forward):.2f}/{np.median([row['plugin_total_time_ms'] for row in misses]):.2f} ms.")
    lines += ['', '[Raw calls](calls.csv), [per-run metrics](per_run.csv), [aggregate metrics](summary.csv), '
              '[complete statistics](statistics.json), and [run manifest](manifest.json).']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest', type=Path)
    make_report(parser.parse_args().manifest)
