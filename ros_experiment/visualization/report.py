"""Summarize measured planning calls from recorded missions."""
import json
from pathlib import Path
import sys

import numpy as np


def statistics(values):
    times = [v['plugin_total_time_ms'] for v in values]
    return {'count': len(times),
            **{f'p{q}_ms': float(np.percentile(times, q)) if times else None
               for q in (25, 50, 75, 90, 95, 99)},
            'min_ms': min(times) if times else None,
            'mean_ms': float(np.mean(times)) if times else None,
            'std_ms': float(np.std(times, ddof=1)) if len(times) > 1 else None,
            'max_ms': max(times) if times else None,
            'over_budget_count': sum(t > 100. for t in times)}


def write_summary(suite, scenarios):
    suite = Path(suite)
    all_values, maps = [], []
    devices = set()
    canceled = errors = 0
    for name in scenarios:
        result = json.loads((suite/name/'result.json').read_text())
        devices.add(result.get('device', 'cpu'))
        diagnostics = result['diagnostics']
        values = [d['values'] for d in diagnostics
                  if d['state'] == 'upath' and 'plugin_total_time_ms' in d['values']]
        timing = {**statistics(values),
                  'cache_hit': statistics([v for v in values if v.get('factor_cache_hit')]),
                  'cache_miss': statistics([v for v in values if not v.get('factor_cache_hit')])}
        canceled_count = sum(d['state'] == 'canceled' for d in diagnostics)
        error_count = sum(d['state'] == 'error' for d in diagnostics)
        canceled += canceled_count
        errors += error_count
        all_values.extend(values)
        maps.append({'scenario': name, 'navigation_status': result['status'],
                     **timing, 'canceled_calls': canceled_count, 'error_calls': error_count,
                     'distinct_model_obstacle_inputs': len({
                         v.get('model_input_obstacle_sha256') for v in values}),
                     'mapping_at_goal': result['mapping'],
                     'recording': json.loads((suite/name/'capture_done.json').read_text())})
    summary = {
        'budget_ms': 100.,
        'scope': 'UPath createPlan: snapshot + CF cache/inference + A* + ROS path',
        'excluded': ['model startup/warmup', 'diagnostics publication/logging',
                     'ROS action transport', 'canceled calls without a completed timing'],
        'measurement': 'Completed calls in these recorded runs; not a deadline guarantee',
        'configuration': {'model': 'original UPath 64x64, '+', '.join(sorted(devices)),
                          'devices': sorted(devices),
                          'execution_modes': sorted({v.get('model_execution_mode', 'unknown')
                                                     for v in all_values}),
                          'fallback_enabled': False, 'factor_cache_size': 16,
                          'cpu_warmup_steps': 5 if devices == {'cpu'} else 0,
                          'planner_reserved_cpu_count': 2,
                          'replanning_sim_hz': 5},
        **statistics(all_values),
        'cache_hit': statistics([v for v in all_values if v.get('factor_cache_hit')]),
        'cache_miss': statistics([v for v in all_values if not v.get('factor_cache_hit')]),
        'canceled_calls': canceled, 'error_calls': errors,
        'inference_error_count': sum(bool(v.get('inference_error')) for v in all_values),
        'heuristic_fallback_count': sum(v.get('heuristic_fallbacks', 0) for v in all_values),
        'maps': maps}
    (suite/'planning_summary.json').write_text(json.dumps(summary, indent=2))
    rows = ['| Карта | Завершённых вызовов | p95, мс | Максимум, мс | >100 мс |',
            '|---|---:|---:|---:|---:|']
    rows.extend(f"| {m['scenario']} | {m['count']} | {m['p95_ms']:.2f} | "
                f"{m['max_ms']:.2f} | {m['over_budget_count']} |" for m in maps)
    text = (f"UPath: {summary['count']} завершённых планирований; "
            f"p95 {summary['p95_ms']:.2f} мс, максимум {summary['max_ms']:.2f} мс; "
            f"превышений 100 мс: {summary['over_budget_count']}.\n\n" + '\n'.join(rows) +
            f"\n\nБез попадания в кеш: {summary['cache_miss']['count']} вызовов, "
            f"p95 {summary['cache_miss']['p95_ms']:.2f} мс, "
            f"максимум {summary['cache_miss']['max_ms']:.2f} мс.\n\n"
            "Замер включает снимок costmap, подготовку входа, кеш/инференс CF, "
            "A* и создание ROS-пути. Загрузка/прогрев модели, публикация диагностики "
            "и доставка ROS action не включены. "
            f"Отменённых вызовов без завершённого замера: {canceled}; ошибок: {errors}. "
            "Это наблюдаемые результаты этих заездов, а не гарантия дедлайна.\n\n"
            "Карта строится только из /scan и TF одометрии. Неизвестные клетки "
            "допускаются для поиска с дополнительной стоимостью. BT перепланирует "
            "с целевой частотой 5 Гц времени симуляции. CF кешируется по точному "
            "входу и цели; A* выполняется заново. Модель прогрета; процессы planner "
            "и worker используют два выделенных логических CPU. Устройство инференса: "+
            ', '.join(sorted(devices))+"; режим: "+
            ', '.join(summary['configuration']['execution_modes'])+"; fallback отключён.\n")
    (suite/'planning_summary.md').write_text(text)
    return summary


def write_navfn_summary(suite, scenarios):
    suite = Path(suite)
    maps, all_values = [], []
    for name in scenarios:
        result = json.loads((suite/name/'result.json').read_text())
        persisted = [json.loads(line) for line in
                     (suite/name/'navfn_calls.jsonl').read_text().splitlines()]
        if persisted != result['diagnostics']:
            raise RuntimeError(f'{name}: NavFn calls changed after mission snapshot')
        values = [d['values'] for d in persisted]
        if [v['sequence'] for v in values] != list(range(1, len(values)+1)):
            raise RuntimeError(f'{name}: incomplete NavFn timing sequence')
        all_values.extend(values)
        maps.append({'scenario': name, 'navigation_status': result['status'],
                     **result['planning_timing'],
                     'recording': json.loads((suite/name/'capture_done.json').read_text())})
    summary = {
        'planner': 'Installed nav2_navfn_planner::NavfnPlanner, use_astar=false',
        'timing_wrapper': 'navfn_timing::TimedNavfnPlanner',
        'scope': 'Installed NavFn createPlan: costmap snapshot + Dijkstra potentials + path extraction + ROS path',
        'clock': 'std::chrono::steady_clock (wall time)',
        'excluded': ['diagnostics publication', 'timing log I/O', 'ROS action transport',
                     'costmap update thread'],
        'budget_ms': 100., **statistics(all_values),
        'successful': statistics([v for v in all_values if v['outcome'] == 'success']),
        'failed': statistics([v for v in all_values if v['outcome'] == 'error']),
        'canceled': statistics([v for v in all_values if v['outcome'] == 'canceled']),
        'configuration': {'planner_reserved_cpu_count': 2, 'replanning_sim_hz': 5,
                          'use_astar': False, 'allow_unknown': True, 'tolerance_m': .5},
        'measurement': 'All completed calls, including failed and canceled calls; not a deadline guarantee',
        'maps': maps}
    (suite/'planning_summary.json').write_text(json.dumps(summary, indent=2))
    rows = ['| Карта | Навигация | Вызовы | p50, мс | p95, мс | max, мс | >100 мс | Ошибки |',
            '|---|---|---:|---:|---:|---:|---:|---:|']
    for m in maps:
        rows.append(f"| {m['scenario']} | {m['navigation_status']} | {m['count']} | "
                    f"{m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['max_ms']:.3f} | "
                    f"{m['over_budget_count']} | {m['failed']['count']} |")
    text = ("Штатный NavFn из ROS Jazzy, Дейкстра (`use_astar=false`). "
            "Обёртка только измеряет вызов базового `NavfnPlanner::createPlan`, "
            "возвращает исходный путь и пробрасывает исходные исключения. "
            "Карта, цели, контроллер и параметры NavFn сохранены.\n\n" + '\n'.join(rows) +
            f"\n\nВсего {summary['count']} вызовов; p95 {summary['p95_ms']:.3f} мс, "
            f"max {summary['max_ms']:.3f} мс, >100 мс: {summary['over_budget_count']}. "
            f"Ошибок: {summary['failed']['count']}; отмен: {summary['canceled']['count']}.\n\n"
            "Измеряется реальное время steady_clock: снимок costmap, построение "
            "потенциалов Дейкстрой, извлечение пути и создание ROS-пути. "
            "Публикация диагностики, запись таймингов, обновление costmap и ROS "
            "action transport исключены. Ошибочные вызовы включены в общий итог "
            "и выделены отдельно в JSON.\n")
    (suite/'planning_summary.md').write_text(text)
    return summary


if __name__ == '__main__':
    suite = Path(sys.argv[1])
    runs = json.loads((suite/'summary.json').read_text())['runs']
    writer = write_summary if runs[0]['planner'] == 'UPath' else write_navfn_summary
    writer(suite, [r['scenario'] for r in runs])
