"""Run isolated map demos, record both views, retain the final map live."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from ament_index_python.packages import get_package_share_directory
from report import write_summary, write_navfn_summary

root = Path(os.environ['EXPERIMENT_DIR'])
suite = Path(os.environ['VISUALIZATION_DIR'])
children = []
stopping = False


def stop(*_):
    global stopping
    stopping = True


def cleanup():
    for process, stream in reversed(children):
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGINT)
    deadline = time.monotonic() + 20
    for process, stream in reversed(children):
        try:
            process.wait(timeout=max(.1, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        stream.close()
    children.clear()


def start(name, command, env, out):
    stream = (out / (name + '.log')).open('w')
    # Reserve two CPU cores for the planner/model worker, so software rendering
    # cannot consume its CPU quota or occupy every available core.
    available = sorted(os.sched_getaffinity(0))
    selected = available[-2:] if name == 'simulation' else available[:-2]
    if len(available) >= 4 and name != 'simulation':
        command = ['taskset', '-c', ','.join(map(str, selected)), *command]
    process = subprocess.Popen(command, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
    children.append((process, stream))
    return process, stream


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)
reports = []
try:
    scenarios = os.environ['VISUALIZATION_SCENARIOS'].split()
    for index, scenario in enumerate(scenarios):
        out = suite / scenario
        out.mkdir()
        env = {**os.environ, 'RUN_DIR': str(out), 'BASELINE_DIR': str(out),
               'GZ_PARTITION': suite.name + '-' + scenario,
               'ROS_DOMAIN_ID': str(int(os.environ['ROS_DOMAIN_ID']) + index),
               'GZ_SIM_RESOURCE_PATH': str(Path(get_package_share_directory('nav2_minimal_tb3_sim')).parent) + ':' +
                   str(Path(get_package_share_directory('nav2_minimal_tb3_sim')) / 'models'),
               'SIM_SEED': str(6101 + ['open', 'narrow', 'topology', 'baseline', 'upf_city', 'upf_indoor'].index(scenario))}
        subprocess.run(['python3', str(root / 'visualization/prepare.py'), scenario], env=env, check=True)
        start('simulation', ['ros2', 'launch', str(root / 'baseline/baseline.launch.py')], env, out)
        start('mapping', ['python3', str(root/'visualization/lidar_mapping.py')], env, out)
        gui_command = ['gz', 'sim', '-g', '--gui-config', str(out / 'gui.config')]
        gui = start('gui', gui_command, env, out)
        gui_retries = 0
        if env.get('VISUALIZATION_MODE', 'split') == 'split':
            start('rviz', ['ros2', 'run', 'rviz2', 'rviz2', '-d', str(out/'topdown.rviz'),
                           '--ros-args', '-p', 'use_sim_time:=true'], env, out)
        start('ground_truth', ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
                              '/model/turtlebot3_waffle/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
                              '--ros-args', '-r', '/model/turtlebot3_waffle/pose:=/visualization/ground_truth'], env, out)
        start('mission', ['python3', str(root / 'visualization/mission.py')], env, out)
        capture = start('capture', ['python3', str(root / 'visualization/capture.py')], env, out)
        (suite / 'current.json').write_text(json.dumps({'scenario': scenario, 'run_dir': str(out)}))
        deadline = time.monotonic() + 720
        while not stopping and not (out / 'result.json').exists():
            # The vendor GUI can crash in gz-transport getenv during startup.
            # Retry only the GUI, preserving physics, mission and all crash logs.
            if gui[0].poll() is not None and not (out / 'ready.json').exists() and gui_retries < 2:
                gui[1].close()
                children.remove(gui)
                gui_retries += 1
                time.sleep(1)
                gui = start(f'gui-retry-{gui_retries}', gui_command, env, out)
            if (out / 'failure.json').exists() or any(p.poll() is not None for p, _ in children):
                raise RuntimeError(f'{scenario} failed; inspect logs in {out}')
            if time.monotonic() > deadline:
                raise TimeoutError(scenario)
            time.sleep(.5)
        if stopping:
            break
        report = json.loads((out / 'result.json').read_text())
        reports.append({k: report[k] for k in ('scenario', 'planner', 'planner_plugin', 'status', 'ground_truth_error_m',
                                              'minimum_clearance_m', 'scan_messages', 'marker_updates')})
        (suite / 'summary.json').write_text(json.dumps({'runs': reports,
                                                     'live_scenario': scenario}, indent=2))
        capture_deadline = time.monotonic() + 600
        while not stopping and not (out/'capture_done.json').exists():
            if (out/'capture_failure.json').exists() or capture[0].poll() is not None:
                raise RuntimeError(f'{scenario}: recording failed; inspect capture.log')
            if time.monotonic() > capture_deadline:
                raise TimeoutError(f'{scenario}: recording completion')
            time.sleep(.5)
        if stopping:
            break
        if report['status'] != 'succeeded':
            if not scenario.startswith('upf_'):
                raise RuntimeError(f'{scenario}: validation failed; recording preserved')
            print(f'{scenario}: failed mission recorded; continuing dataset comparison.', flush=True)
        if report['planner'] == 'UPath':
            write_summary(suite, [r['scenario'] for r in reports])
        else:
            write_navfn_summary(suite, [r['scenario'] for r in reports])
        if index < len(scenarios)-1:
            cleanup()
        else:
            if env.get('VISUALIZATION_STAY_LIVE', 'true').lower() == 'false':
                print('All maps recorded; shutting down the batch run.', flush=True)
                break
            print(f'All maps completed; visualization stays live on {scenario}.', flush=True)
            while not stopping:
                ended = [{'process': Path(stream.name).stem, 'exit_code': p.returncode}
                         for p, stream in children if (p, stream) != capture and p.poll() is not None]
                if ended:
                    # Closing a live window after all recordings are complete
                    # must not mark those finished recordings as failed.
                    (suite/'live_exit.json').write_text(json.dumps({
                        'phase': 'after_recording', 'recordings_complete': True,
                        'scenario': scenario, 'processes': ended}, indent=2))
                    print('Recordings complete; a live process exited. Closing remaining views.', flush=True)
                    stopping = True
                    break
                time.sleep(.5)
except Exception as exc:
    (suite / 'failure.json').write_text(json.dumps({'error': str(exc)}))
    raise
finally:
    cleanup()
