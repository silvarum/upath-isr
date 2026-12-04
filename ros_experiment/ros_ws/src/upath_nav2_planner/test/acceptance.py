"""Real planner_server action/lifecycle acceptance; no controller or robot motion."""
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, DurabilityPolicy
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import OccupancyGrid
from nav2_msgs.action import ComputePathToPose, ComputePathThroughPoses
from lifecycle_msgs.srv import ChangeState
from diagnostic_msgs.msg import DiagnosticArray
from tf2_ros import StaticTransformBroadcaster
import yaml


def main():
    root = Path(os.environ['EXPERIMENT_DIR'])
    out = Path(os.environ.get('UPATH_PLUGIN_TEST_OUTPUT', root / 'artifacts/nav2_plugin'))
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((root / 'ros_ws/src/upath_nav2_planner/config/planner.yaml').read_text())
    params = config['planner_server']['ros__parameters']
    base = params['UPath'].copy()
    params['planner_plugins'] = ['UPath', 'UPathCpp', 'PureAStar', 'Fallback', 'Timeout', 'Strict', 'Large']
    params['UPathCpp'] = {**base, 'search_backend': 'cpp'}
    params['PureAStar'] = {**base, 'heuristic_mode': 'octile', 'model_path': '',
                           'enable_fallback': False}
    params['Fallback'] = {**base, 'model_path': '/missing/checkpoint'}
    params['Timeout'] = {**base, 'inference_timeout': 1e-9}
    params['Strict'] = {**base, 'inference_timeout': 1e-9, 'enable_fallback': False}
    params['Large'] = {**base, 'input_size': 128, 'device': os.environ.get('UPATH_PLUGIN_TEST_DEVICE', 'cuda:0'),
                       'model_path': str(Path(os.environ.get('UPATH_ROOT', str(root.parent / 'UPath'))) / 'weights/UPath_128x128')}
    # Footprint inflation is tested in the core suite; use exact occupancy here.
    config['global_costmap']['global_costmap']['ros__parameters']['plugins'] = ['static_layer']
    config_path = out / 'acceptance.yaml'
    config_path.write_text(yaml.safe_dump(config))
    rclpy.init()
    node = rclpy.create_node('upath_acceptance')
    diagnostics = []
    subscriptions = [node.create_subscription(DiagnosticArray, f'{name}/diagnostics',
        lambda msg: diagnostics.extend([{'name': s.name, 'state': s.message,
            'values': {v.key: json.loads(v.value) for v in s.values}} for s in msg.status]), 100)
        for name in params['planner_plugins']]
    publisher = node.create_publisher(OccupancyGrid, '/map', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    tf = StaticTransformBroadcaster(node)
    transform = TransformStamped()
    transform.header.frame_id = 'map'
    transform.child_frame_id = 'base_link'
    transform.transform.rotation.w = 1.
    tf.sendTransform(transform)
    report = {}

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)

    def wait(future, timeout=90):
        end = time.monotonic() + timeout
        while not future.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.02)
        assert future.done(), 'future timed out'
        return future.result()

    def pose(x, y):
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.w = 1.
        return p

    def map_publish(size=80, blocked=False):
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.info.resolution = 0.1
        msg.info.width = msg.info.height = size
        msg.info.origin.orientation.w = 1.
        data = [0] * (size * size)
        for y in range(size):
            if blocked or not size//2-5 <= y <= size//2+5:
                data[y*size+size//2] = 100
        msg.data = data
        publisher.publish(msg)
        spin(1.5)
        return data

    log = (out / 'planner_server.log').open('w')
    process = subprocess.Popen(['ros2', 'run', 'nav2_planner', 'planner_server', '--ros-args',
                                '--params-file', str(config_path)], stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
    lifecycle = node.create_client(ChangeState, '/planner_server/change_state')
    def transition(identifier):
        req = ChangeState.Request()
        req.transition.id = identifier
        assert wait(lifecycle.call_async(req), 180).success, f'lifecycle {identifier} failed'

    try:
        assert lifecycle.wait_for_service(timeout_sec=30)
        data = map_publish()
        transition(1)
        transition(3)
        spin(2)
        client = ActionClient(node, ComputePathToPose, '/compute_path_to_pose')
        assert client.wait_for_server(timeout_sec=30)
        def submit(planner='UPath', start=(1.05, 1.05), goal=(7.05, 7.05)):
            request = ComputePathToPose.Goal()
            request.start, request.goal = pose(*start), pose(*goal)
            request.use_start = True
            request.planner_id = planner
            handle = wait(client.send_goal_async(request))
            assert handle.accepted
            return handle

        def validate(result, start=(1.05, 1.05), goal=(7.05, 7.05)):
            assert result.status == 4, (result.status, result.result.error_code, result.result.error_msg)
            path = result.result.path
            assert path.header.frame_id == 'map' and len(path.poses) >= 2
            assert abs(path.poses[0].pose.position.x-start[0]) < 1e-6
            assert abs(path.poses[-1].pose.position.y-goal[1]) < 1e-6
            previous = None
            for p in path.poses:
                assert p.header == path.header
                x, y = p.pose.position.x, p.pose.position.y
                assert math.isfinite(x+y)
                cell = (int(x/0.1), int(y/0.1))
                assert 0 <= cell[0] < 80 and 0 <= cell[1] < 80
                assert data[cell[1]*80+cell[0]] == 0
                q = p.pose.orientation
                assert abs(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w-1) < 1e-6
                if previous:
                    assert max(abs(cell[0]-previous[0]),abs(cell[1]-previous[1])) <= 1
                    if cell[0] != previous[0] and cell[1] != previous[1]:
                        assert data[previous[1]*80+cell[0]] == 0
                        assert data[cell[1]*80+previous[0]] == 0
                previous = cell
            return len(path.poses)

        for name in ['UPath', 'UPathCpp', 'Large', 'PureAStar', 'Fallback', 'Timeout']:
            report[name] = {'path_points': validate(wait(submit(name).get_result_async()))}
            spin(.2)
            metric = [d for d in diagnostics if d['name'] == name and 'expansions' in d['values']][-1]
            report[name]['metrics'] = metric['values']
            expected = ('octile' if name == 'PureAStar' else
                        'octile_fallback' if name in ['Fallback', 'Timeout'] else 'upath')
            assert metric['state'] == expected
            if name == 'UPathCpp':
                assert metric['values']['planner_backend'] == 'cpp'
                assert metric['values']['worker_pid'] > 0
                assert metric['values']['model_pid'] > 0
                assert metric['values']['worker_core_search_time_ms'] == 0.0
                assert metric['values']['core_search_call_time_ms'] >= metric['values']['search_time_ms']
                assert metric['values']['measured_stage_sum_ms'] <= metric['values']['plugin_total_time_ms'] + 0.1
            if name == 'PureAStar':
                assert metric['values']['model_pid'] == -1
                assert metric['values']['worker_pid'] == -1
                assert metric['values']['planner_backend'] == 'cpp'
                assert metric['values']['inference_time_ms'] == 0.0
                timing_keys = ['snapshot_costmap_time_ms', 'request_prepare_time_ms',
                               'request_serialize_time_ms', 'worker_exchange_time_ms',
                               'response_parse_time_ms', 'ros_path_creation_time_ms',
                               'json_cleanup_time_ms',
                               'worker_json_parse_time_ms', 'worker_data_prep_time_ms',
                               'worker_core_search_time_ms', 'worker_postprocess_time_ms',
                               'worker_processing_time_ms', 'plugin_total_time_ms',
                               'measured_stage_sum_ms', 'plugin_unmeasured_time_ms',
                               'worker_exchange_residual_time_ms',
                               'diagnostics_prepare_time_ms', 'server_accounted_stage_sum_ms',
                               'previous_diagnostics_publish_time_ms',
                               'previous_metrics_log_time_ms']
                timing_keys += ['core_prepare_time_ms', 'core_search_call_time_ms',
                                'core_path_validation_time_ms']
                assert all(isinstance(metric['values'].get(key), (int, float)) and
                           metric['values'][key] >= 0 for key in timing_keys)
                assert metric['values']['measured_stage_sum_ms'] <= metric['values']['plugin_total_time_ms'] + 0.1
                assert metric['values']['server_accounted_stage_sum_ms'] >= metric['values']['measured_stage_sum_ms']
                assert metric['values']['worker_core_search_time_ms'] == 0.0
                assert metric['values']['core_search_call_time_ms'] >= \
                       metric['values']['search_time_ms']
        strict = wait(submit('Strict').get_result_async())
        assert strict.status == 6 and strict.result.error_code != 0
        report['disabled_fallback'] = {'status': strict.status, 'error_code': strict.result.error_code}
        outside = wait(submit(start=(-1., 1.)).get_result_async())
        assert outside.status == 6 and outside.result.error_code == ComputePathToPose.Result.START_OUTSIDE_MAP
        report['outside_map'] = outside.result.error_code
        report['same_cell'] = validate(wait(submit(start=(1.05,1.05), goal=(1.06,1.06)).get_result_async()), goal=(1.06,1.06))
        through = ActionClient(node, ComputePathThroughPoses, '/compute_path_through_poses')
        assert through.wait_for_server(timeout_sec=10)
        via = ComputePathThroughPoses.Goal()
        via.start = pose(1.05, 1.05); via.use_start = True; via.planner_id = 'UPath'
        via.goals = [pose(3.05,4.05), pose(7.05,7.05)]
        handle = wait(through.send_goal_async(via))
        answer = wait(handle.get_result_async())
        assert answer.status == 4
        assert any(abs(p.pose.position.x-3.05)<1e-6 and abs(p.pose.position.y-4.05)<1e-6 for p in answer.result.path.poses)
        report['viapoints'] = len(answer.result.path.poses)
        map_publish(1024, blocked=True)
        before = len(diagnostics)
        handle = submit('UPath', start=(1.05,1.05), goal=(100.05,100.05))
        end = time.monotonic()+10
        while not any(d['name']=='UPath' and d['state']=='planning' for d in diagnostics[before:]):
            spin(.02)
            assert time.monotonic()<end
        pids = [d for d in diagnostics[before:] if d['name']=='UPath' and d['state']=='planning'][-1]['values']
        worker = pids['worker_pid']
        spin(.15)
        started = time.monotonic()
        canceled = wait(handle.cancel_goal_async(), 5)
        assert canceled.goals_canceling
        result = wait(handle.get_result_async(), 5)
        elapsed = time.monotonic()-started
        assert result.status == 5 and elapsed < 2., (result.status, elapsed)
        assert not Path(f'/proc/{worker}').exists(), 'worker is still computing'
        spin(.1)
        assert not Path(f'/proc/{pids["model_pid"]}').exists(), 'model process remains'
        report['cancellation'] = {'seconds': elapsed, 'worker_pid': worker, 'worker_gone': True}
        data = map_publish()
        report['after_cancel'] = validate(wait(submit('UPath').get_result_async()))
        recent_processes = {d['values'][key] for d in diagnostics
                            for key in ['worker_pid', 'model_pid'] if d['values'].get(key, -1) > 0}
        transition(4)
        transition(2)
        cleanup_deadline = time.monotonic() + 2.0
        while time.monotonic() < cleanup_deadline and any(
                Path(f'/proc/{pid}').exists() for pid in recent_processes):
            spin(.05)
        live_workers = [p for p in Path('/proc').iterdir() if p.name.isdigit() and (p/'cmdline').exists()
                        and b'upath_nav2_planner/worker.py' in (p/'cmdline').read_bytes()]
        assert not live_workers, live_workers
        remaining_pids = [pid for pid in recent_processes if Path(f'/proc/{pid}').exists()]
        assert not remaining_pids, [
            (pid, Path(f'/proc/{pid}/status').read_text().splitlines()[:6],
             Path(f'/proc/{pid}/cmdline').read_bytes()) for pid in remaining_pids]
        report['cleanup'] = 'all worker and model processes released'
        report['passed'] = True
    finally:
        (out / 'acceptance.json').write_text(json.dumps(report, indent=2))
        (out / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
        os.killpg(process.pid, signal.SIGINT)
        try: process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL); process.wait()
        log.close()
        node.destroy_node(); rclpy.shutdown()
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
