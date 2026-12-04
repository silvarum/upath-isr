#!/usr/bin/env python3
"""Run fresh CPU or GPU UPath navigation repetitions, then aggregate."""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'visualization'))
from repeated_report import make_report


def write_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def command(args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def fingerprint():
    paths = [ROOT/p for p in (
        'visualization/prepare.py', 'visualization/mission.py', 'visualization/supervisor.py',
        'visualization/capture.py', 'visualization/report.py', 'visualization/lidar_mapping.py',
        'visualization/scan_map.py', 'visualization/upf.py', 'upath_inference/runtime.py',
        'visualization/tasks/selection.json', 'visualization/tasks/upf_city.npz',
        'visualization/tasks/upf_indoor.npz', 'baseline/nav2_params.yaml',
        'scripts/start_visualization.sh', 'scripts/stop_visualization.sh',
        'scripts/repeat_visualization.py', 'visualization/repeated_report.py',
        'ros_ws/install/upath_nav2_planner/lib/libupath_planner.so',
        'ros_ws/install/upath_nav2_planner/lib/upath_nav2_planner/model_worker.py')]
    paths.append(ROOT.parent/'UPath/weights/UPath_64x64')
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def validate_suite(suite, device='cuda:0'):
    expected_mode = 'cuda_graph' if device == 'cuda:0' else 'torchscript_frozen'
    validation = {}
    for name in ('upf_city', 'upf_indoor'):
        out = suite/name
        result = read_json(out/'result.json')
        recording = read_json(out/'capture_done.json')
        if result is None or recording is None:
            raise RuntimeError(f'{name}: incomplete result/recording')
        for filename in ('gazebo_ros.gif', 'gazebo_ros.mp4'):
            if not (out/filename).is_file() or (out/filename).stat().st_size < 1024:
                raise RuntimeError(f'{name}: missing {filename}')
        timings = [d['values'] for d in result['diagnostics']
                   if d['state'] == 'upath' and 'plugin_total_time_ms' in d['values']]
        if not timings or result['device'] != device:
            raise RuntimeError(f'{name}: missing {device} timings')
        if any(v.get('model_execution_mode') != expected_mode for v in timings):
            raise RuntimeError(f'{name}: incorrect execution mode')
        error_calls = sum(d['state'] in ('error', 'canceled') for d in result['diagnostics'])
        log_count = len(re.findall(r'UPath backend=cpp search_time_ms=.*plugin_total_time_ms=',
                                  (out/'simulation.log').read_text(errors='replace')))
        if not error_calls and not (len(timings) == log_count == result['plan_updates']):
            raise RuntimeError(f'{name}: diagnostics/path/log counts disagree')
        validation[name] = {'navigation_status': result['status'], 'calls': len(timings),
                            'log_count': log_count, 'path_updates': result['plan_updates'],
                            'error_or_canceled_calls': error_calls, 'inference_device': device,
                            'execution_mode': expected_mode, 'all_requested_execution_mode': True}
    write_json(suite/'repeat_validation.json', validation)
    return validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error('--repeats must be at least 2')
    name = 'upath-gazebo-visualization'
    existing = command(['docker', 'ps', '-a', '--format', '{{.Names}}']).splitlines()
    if name in existing:
        raise RuntimeError('A visualization container already exists; stop it before the batch')
    if not os.environ.get('DISPLAY'):
        raise RuntimeError('DISPLAY is required to retain the Gazebo/RViz recording workload')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    device_label = 'cpu' if args.device == 'cpu' else 'gpu'
    out = (args.output or ROOT/f'artifacts/benchmark/upath-{device_label}-{args.repeats}runs-{stamp}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out/'manifest.json'
    sources = fingerprint()
    manifest = {
        'status': 'running', 'repeats': args.repeats, 'scenarios': ['upf_city', 'upf_indoor'],
        'device': args.device,
        'execution_mode': 'cuda_graph' if args.device == 'cuda:0' else 'torchscript_frozen',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'hardware': ({'cpu': next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                                  if s.startswith('model name')), platform.processor()),
                      'available_logical_cpus': sorted(os.sched_getaffinity(0)),
                      'planner_worker_logical_cpus': sorted(os.sched_getaffinity(0))[-2:],
                      'neural_network_cpu_threads': 1, 'gpu_exposed_to_container': False}
                     if args.device == 'cpu' else command([
                         'nvidia-smi', '--query-gpu=name,memory.total,driver_version','--format=csv,noheader'])),
        'methodology': {
            'primary': 'Equal run weight: average empirical CDFs, take inverse at q; no long-run overweighting',
            'secondary': 'Pooled calls with NumPy linear percentiles',
            'between_run_variability': 'Mean and sample SD (ddof=1) of each per-run metric; not a pooled quantile',
            'max': 'Worst observed call over all repeats; never an average of maxima',
            'call_count': 'Sum of completed timed calls; per-run counts also reported',
            'independence': 'Fresh Docker/ROS/Gazebo world, lidar map, model and empty CF cache for each repeat',
            'same_map_seeds': {'upf_city': 6105, 'upf_indoor': 6106},
            'map_order': ['upf_city', 'upf_indoor'], 'cooldown_between_repeats_seconds': 10,
            'workload': 'Gazebo + RViz + paired capture; same FPS and simulation speed for all repeats',
            'CUDA_graph_warmup_steps_before_timing': 5 if args.device == 'cuda:0' else 0,
            'cpu_warmup_steps_before_timing': 5 if args.device == 'cpu' else 0,
            'trimmed_view_rule': 'Remove only diagnosed synchronous worker restarts: changed model PID, '
                'worker-ready event, unmeasured interval >=1000ms and >=50% of total latency. '
                'Keep ordinary slow CPU calls, including calls above 100ms.',
            'cache': 'Exact CF LRU cache size 16, normal operation, hit/miss statistics separated',
            'initial_planning_call_included': True, 'raw_sample_preserved': True,
            'navigation_failures': 'Retained in latency summaries; no selection by navigation success',
            'infrastructure_failures': 'Retained in manifest; abort batch rather than silently replacing a run'},
        'source_sha256': sources,
        'trials': [{'number': i, 'status': 'pending'} for i in range(1, args.repeats+1)]}
    write_json(manifest_path, manifest)
    print(f'Batch: {out}', flush=True)
    env = {**os.environ, 'VISUALIZATION_STAY_LIVE': 'false',
           'VISUALIZATION_SPEED': '2', 'VISUALIZATION_CAPTURE_FPS': '12',
           'VISUALIZATION_GIF_FPS': '20', 'PYTHONDONTWRITEBYTECODE': '1'}
    owns_container = False
    try:
        for trial in manifest['trials']:
            if fingerprint() != sources:
                raise RuntimeError('Source or binary changed during the experiment')
            print(f"Starting repeat {trial['number']}/{args.repeats}", flush=True)
            trial['status'] = 'running'
            trial['started_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
            write_json(manifest_path, manifest)
            owns_container = True
            output = command([str(ROOT/'scripts/start_visualization.sh'), 'upf', 'split', 'upath', args.device], env=env)
            (out/f"repeat_{trial['number']}_launch.log").write_text(output+'\n')
            suite = (ROOT/'artifacts/visualization/latest').resolve()
            trial['suite_directory'] = os.path.relpath(suite, out)
            trial['container_device_requests'] = json.loads(command([
                'docker', 'inspect', name, '--format', '{{json .HostConfig.DeviceRequests}}']))
            if args.device == 'cpu' and trial['container_device_requests']:
                raise RuntimeError('CPU-only run unexpectedly exposes a GPU')
            write_json(manifest_path, manifest)
            seen = set()
            deadline = time.monotonic()+2700
            while True:
                for scenario in manifest['scenarios']:
                    result = read_json(suite/scenario/'result.json')
                    if result and (scenario, 'result') not in seen:
                        s = result['planning_timing']
                        print(f"Repeat {trial['number']} {scenario}: {result['status']}; "
                              f"N={s['count']}, p95={s['p95_ms']:.3f}, max={s['max_ms']:.3f}, "
                              f">100ms={s['over_budget_count']}", flush=True)
                        seen.add((scenario, 'result'))
                    if (suite/scenario/'capture_done.json').exists() and (scenario, 'recording') not in seen:
                        print(f"Repeat {trial['number']} {scenario}: recording ready", flush=True)
                        seen.add((scenario, 'recording'))
                state = json.loads(command(['docker', 'inspect', name, '--format', '{{json .State}}']))
                if not state['Running']:
                    if state['ExitCode'] != 0:
                        raise RuntimeError(f"Visualization exited with code {state['ExitCode']}; see {suite}")
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Repeat {trial['number']}: batch deadline")
                time.sleep(2)
            trial['validation'] = validate_suite(suite, args.device)
            trial['status'] = 'complete'
            trial['completed_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
            write_json(manifest_path, manifest)
            command([str(ROOT/'scripts/stop_visualization.sh')])
            owns_container = False
            print(f"Completed repeat {trial['number']}/{args.repeats}", flush=True)
            if trial['number'] < args.repeats:
                time.sleep(10)
        make_report(manifest_path)
        manifest['status'] = 'complete'
        manifest['completed_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
        write_json(manifest_path, manifest)
        print(f"All repeats complete: {out/'report.md'}", flush=True)
    except BaseException as exc:
        manifest['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        write_json(manifest_path, manifest)
        raise
    finally:
        if owns_container:
            subprocess.run([str(ROOT/'scripts/stop_visualization.sh')], check=False)


if __name__ == '__main__':
    main()
