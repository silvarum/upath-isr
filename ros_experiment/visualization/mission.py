"""Drive the selected planner and visualize scans, paths and ground truth."""
import json
import math
import os
from pathlib import Path
import time

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, DurabilityPolicy
from rclpy.time import Time
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as NavPath, OccupancyGrid
from visualization_msgs.msg import Marker as RosMarker, MarkerArray
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from sensor_msgs.msg import LaserScan
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer, TransformListener
from diagnostic_msgs.msg import DiagnosticArray
from std_msgs.msg import String
from lifecycle_msgs.srv import GetState, ChangeState
from rcl_interfaces.srv import GetParameters
from gz.transport13 import Node as GzNode
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.msgs10.boolean_pb2 import Boolean


def yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


def ribbon(points, width):
    triangles = []
    for a, b in zip(points, points[1:]):
        length = math.hypot(b[0]-a[0], b[1]-a[1])
        if length < 1e-6:
            continue
        dx, dy = -(b[1]-a[1])*width/(2*length), (b[0]-a[0])*width/(2*length)
        left_a, right_a = (a[0]+dx, a[1]+dy, a[2]), (a[0]-dx, a[1]-dy, a[2])
        left_b, right_b = (b[0]+dx, b[1]+dy, b[2]), (b[0]-dx, b[1]-dy, b[2])
        triangles.extend((left_a, right_a, left_b, left_b, right_a, right_b))
    return triangles


class Demo(Node):
    def __init__(self):
        super().__init__('upath_gazebo_visualization')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.out = Path(os.environ['RUN_DIR'])
        self.spec = json.loads((self.out / 'scenario.json').read_text())
        self.planner_id = self.spec['planner']
        self.planner_plugin = self.spec.get('planner_plugin',
            'upath_nav2_planner::UPathPlanner' if self.planner_id == 'UPath'
            else 'nav2_navfn_planner::NavfnPlanner')
        self.plan_updates = 0
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.gz = GzNode()
        self.scan = None
        self.truth = None
        self.path = None
        self.trail = []
        self.metrics = []
        self.ros_trail = []
        self.local_costmap_count = 0
        self.costmap_marker = None
        self.split_view = os.environ.get('VISUALIZATION_MODE', 'gazebo') == 'split'
        self.ros_markers = self.create_publisher(MarkerArray, '/visualization/ros_markers', 1)
        if self.split_view:
            self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self.on_costmap,
                QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.selector = self.create_publisher(String, '/planner_selector',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.scans = self.marker_successes = 0
        self.min_clearance = float('inf')
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(TFMessage, '/visualization/ground_truth', self.on_truth, 100)
        self.create_subscription(NavPath, '/plan', self.on_path, 10)
        self.create_subscription(DiagnosticArray, '/'+self.planner_id+'/diagnostics', self.on_metric, 100)
        self.create_timer(0.2, self.draw)

    def on_scan(self, msg):
        self.scan = msg
        self.scans += 1

    def on_path(self, msg):
        if msg.poses:
            self.path = msg
            self.plan_updates += 1

    def on_costmap(self, msg):
        from copy import deepcopy
        from geometry_msgs.msg import Point
        from std_msgs.msg import ColorRGBA
        self.local_costmap_count += 1
        # RViz's indexed map shader fails with this Mesa/OGRE combination.
        # Display the actual ROS costmap cells through its standard CUBE_LIST
        # renderer instead. Unknown and zero-cost cells remain transparent.
        marker = RosMarker()
        marker.header = msg.header
        marker.ns, marker.id = 'ros_observations', 5
        marker.type, marker.action = RosMarker.CUBE_LIST, RosMarker.ADD
        marker.pose = deepcopy(msg.info.origin)
        marker.pose.position.z += .018
        marker.scale.x = marker.scale.y = msg.info.resolution
        marker.scale.z = .015
        marker.color.a = .65
        for index, value in enumerate(msg.data):
            if value <= 0:
                continue
            marker.points.append(Point(
                x=(index % msg.info.width + .5)*msg.info.resolution,
                y=(index // msg.info.width + .5)*msg.info.resolution, z=0.))
            if value >= 99:
                color = ColorRGBA(r=1., g=.1, b=.4, a=.8)
            else:
                color = ColorRGBA(r=.15 + .7*value/100, g=.12,
                                  b=.7 + .3*value/100, a=.65)
            marker.colors.append(color)
        self.costmap_marker = marker

    def on_metric(self, msg):
        for status in msg.status:
            self.metrics.append({'state': status.message,
                                 'values': {v.key: json.loads(v.value) for v in status.values}})

    def on_truth(self, msg):
        for transform in msg.transforms:
            if transform.child_frame_id != 'turtlebot3_waffle':
                continue
            self.truth = transform.transform
            p = self.truth.translation
            if not self.trail or math.dist(self.trail[-1][:2], (p.x, p.y)) > 0.035:
                self.trail.append((p.x, p.y, 0.06))
            clearance = min(math.hypot(max(abs(p.x-x)-w/2, 0),
                                       max(abs(p.y-y)-h/2, 0)) - 0.25
                            for x, y, w, h in self.spec['rects'])
            self.min_clearance = min(self.min_clearance, clearance)

    def marker(self, number, kind, points, color, scale=None):
        marker = Marker(ns='upath_demo', id=number, action=Marker.ADD_MODIFY, type=kind)
        marker.pose.orientation.w = 1
        for xyz in points:
            p = marker.point.add()
            p.x, p.y, p.z = xyz
        if kind == Marker.SPHERE:
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z = points[0]
        for field in ('ambient', 'diffuse', 'emissive'):
            c = getattr(marker.material, field)
            c.r, c.g, c.b, c.a = color
        if scale:
            marker.scale.x, marker.scale.y, marker.scale.z = scale
        request = Marker_V()
        request.marker.add().CopyFrom(marker)
        success, reply = self.gz.request('/marker_array', request, Marker_V, Boolean, 100)
        self.marker_successes += int(success and reply.data)

    def draw(self):
        if self.truth is None or self.scan is None:
            return
        try:
            base = self.tf.lookup_transform('map', 'base_footprint', Time()).transform
            laser = self.tf.lookup_transform('base_footprint', self.scan.header.frame_id,
                                             Time()).transform
        except Exception:
            return
        if self.split_view:
            self.draw_ros(base)
        world = self.truth.translation
        heading = yaw(self.truth.rotation)
        angle = heading - yaw(base.rotation)
        ca, sa = math.cos(angle), math.sin(angle)

        def world_point(x, y, z):
            dx, dy = x - base.translation.x, y - base.translation.y
            return (world.x + ca*dx - sa*dy, world.y + sa*dx + ca*dy, z)

        if self.path:
            points = [world_point(p.pose.position.x, p.pose.position.y, .09)
                      for p in self.path.poses]
            self.marker(1, Marker.TRIANGLE_LIST, ribbon(points, .045), (.05, 1., .25, 1.))
        ch, sh = math.cos(heading), math.sin(heading)
        lx = world.x + ch*laser.translation.x - sh*laser.translation.y
        ly = world.y + sh*laser.translation.x + ch*laser.translation.y
        lz = world.z + laser.translation.z
        lines = []
        for i in range(0, len(self.scan.ranges), 6):
            distance = self.scan.ranges[i]
            if not math.isfinite(distance) or not self.scan.range_min <= distance <= self.scan.range_max:
                continue
            a = heading + yaw(laser.rotation) + self.scan.angle_min + i*self.scan.angle_increment
            # Hide the portion inside the robot housing so the mesh stays visible.
            near = min(.20, distance)
            lines.extend([(lx + near*math.cos(a), ly + near*math.sin(a), lz),
                          (lx + distance*math.cos(a), ly + distance*math.sin(a), lz)])
        self.marker(2, Marker.LINE_LIST, lines, (0., .65, 1., .4))
        if len(self.trail) > 1:
            self.marker(3, Marker.TRIANGLE_LIST, ribbon(self.trail, .035), (1., .45, .05, 1.))
        gx, gy, _ = self.spec['goal']
        self.marker(4, Marker.SPHERE, [world_point(gx, gy, .12)],
                    (1., .1, .45, 1.), (.24, .24, .24))

    def draw_ros(self, base):
        """Publish ROS-only overlays using scan timestamps and AMCL TF, never truth."""
        from geometry_msgs.msg import Point
        array = MarkerArray()

        def add(number, kind, frame, color, scale, points=()):
            marker = RosMarker()
            marker.header.frame_id = frame
            marker.header.stamp = (self.scan.header.stamp if frame == self.scan.header.frame_id
                                   else self.get_clock().now().to_msg())
            marker.ns, marker.id, marker.type = 'ros_observations', number, kind
            marker.action = RosMarker.ADD
            marker.pose.orientation.w = 1.
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
            marker.scale.x, marker.scale.y, marker.scale.z = scale
            marker.points = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in points]
            array.markers.append(marker)
            return marker

        hits = []
        rays = []
        for i, distance in enumerate(self.scan.ranges):
            if not math.isfinite(distance) or not self.scan.range_min <= distance <= self.scan.range_max:
                hits.append(None)
                continue
            angle = self.scan.angle_min + i*self.scan.angle_increment
            point = (distance*math.cos(angle), distance*math.sin(angle), .01)
            hits.append(point)
            if i % 6 == 0:
                near = min(.2, distance)
                rays.extend(((near*math.cos(angle), near*math.sin(angle), .01), point))
        triangles = []
        for a, b in zip(hits, hits[1:]):
            if a is not None and b is not None:
                triangles.extend(((0., 0., .01), a, b))
        add(0, RosMarker.TRIANGLE_LIST, self.scan.header.frame_id,
            (0., .65, .9, .09), (1., 1., 1.), triangles)
        add(1, RosMarker.LINE_LIST, self.scan.header.frame_id,
            (0., .65, 1., .3), (.012, 0., 0.), rays)
        p = base.translation
        if not self.ros_trail or math.dist(self.ros_trail[-1][:2], (p.x, p.y)) > .035:
            self.ros_trail.append((p.x, p.y, .06))
        if len(self.ros_trail) > 1:
            add(2, RosMarker.LINE_STRIP, 'map', (1., .5, .08, 1.), (.035, 0., 0.), self.ros_trail)
        if self.costmap_marker is not None:
            array.markers.append(self.costmap_marker)
        goal = add(3, RosMarker.SPHERE, 'map', (1., .1, .5, 1.), (.18, .18, .18))
        goal.pose.position.x, goal.pose.position.y = self.spec['goal'][:2]
        goal.pose.position.z = .12
        add(4, RosMarker.ARROW, 'base_footprint', (1., 1., 1., 1.), (.45, .075, .075))
        self.ros_markers.publish(array)
        state = {'sim_time_s': self.get_clock().now().nanoseconds/1e9,
                 'scan_messages': self.scans, 'local_costmap_messages': self.local_costmap_count,
                 'scan_time_s': self.scan.header.stamp.sec + self.scan.header.stamp.nanosec/1e9,
                 'robot_map_pose': [p.x, p.y, yaw(base.rotation)],
                 'path_poses': len(self.path.poses) if self.path else 0}
        temporary = self.out / 'ros_view_state.tmp.json'
        temporary.write_text(json.dumps(state))
        os.replace(temporary, self.out / 'ros_view_state.json')

    def wait(self, predicate, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=.05)
            if predicate():
                return
        raise TimeoutError(label)

    def future(self, future, timeout, label):
        self.wait(future.done, timeout, label)
        return future.result()

    def run(self):
        self.wait(lambda: self.scans > 3 and self.truth is not None, 120, 'scan/ground truth')
        names = ('controller_server', 'smoother_server',
                 'planner_server', 'route_server', 'behavior_server', 'bt_navigator',
                 'waypoint_follower', 'velocity_smoother', 'collision_monitor', 'docking_server')
        self.states = {}
        for name in names:
            client = self.create_client(GetState, f'/{name}/get_state')
            change = self.create_client(ChangeState, f'/{name}/change_state')
            if not client.wait_for_service(timeout_sec=120):
                raise TimeoutError(f'{name} lifecycle unavailable')
            for initial, transition in ((1, 1), (2, 3)):
                state = self.future(client.call_async(GetState.Request()), 30, name).current_state
                if state.id == initial:
                    request = ChangeState.Request()
                    request.transition.id = transition
                    if not self.future(change.call_async(request), 120, f'{name} transition').success:
                        raise RuntimeError(f'{name} lifecycle transition failed')
            state = self.future(client.call_async(GetState.Request()), 30, name).current_state
            if state.id != 3:
                raise RuntimeError(f'{name}: {state.label}')
            self.states[name] = state.label
            self.destroy_client(client)
            self.destroy_client(change)
        compute = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')
        nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        if not compute.wait_for_server(timeout_sec=120) or not nav.wait_for_server(timeout_sec=120):
            raise TimeoutError('Nav2 actions unavailable')
        parameters = self.create_client(GetParameters, '/planner_server/get_parameters')
        if not parameters.wait_for_service(timeout_sec=30):
            raise TimeoutError('planner parameters unavailable')
        values = self.future(parameters.call_async(GetParameters.Request(
            names=['planner_plugins', self.planner_id+'.plugin'])), 30, 'planner identity').values
        if values[0].string_array_value != [self.planner_id] or values[1].string_value != self.planner_plugin:
            raise RuntimeError('Loaded planner does not match the requested plugin')
        self.destroy_client(parameters)
        self.selector.publish(String(data=self.planner_id))
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        x, y, angle = self.spec['goal']
        goal.pose.position.x, goal.pose.position.y = x, y
        goal.pose.orientation.z, goal.pose.orientation.w = math.sin(angle/2), math.cos(angle/2)
        request = ComputePathToPose.Goal(goal=goal, planner_id=self.planner_id, use_start=False)
        handle = self.future(compute.send_goal_async(request), 30, 'plan acceptance')
        if not handle.accepted:
            raise RuntimeError(self.planner_id+' plan rejected')
        result = self.future(handle.get_result_async(), 60, self.planner_id+' planning')
        if result.status != 4 or len(result.result.path.poses) < 2:
            raise RuntimeError(f'{self.planner_id} planning failed: {result}')
        self.path = result.result.path
        self.wait(lambda: self.marker_successes > 10, 40, 'Gazebo marker service unavailable')
        if self.split_view:
            self.wait(lambda: self.ros_markers.get_subscription_count() > 0 and self.local_costmap_count > 0,
                      60, 'RViz observations unavailable')
        (self.out / 'ready.json').write_text(json.dumps({'scenario': self.spec['scenario'],
                                                      'path_poses': len(self.path.poses)}))
        if self.split_view:
            self.wait(lambda: (self.out / 'capture_ready.json').exists(), 60, 'paired recording unavailable')
        # Leave time to inspect and capture the initial plan and scans.
        # Give newly activated BT buffers two simulated seconds of odometry TF
        # history before driving; map->odom comes from the initial pose only.
        start = self.get_clock().now().nanoseconds
        self.wait(lambda: self.get_clock().now().nanoseconds - start > 2_000_000_000,
                  60, 'initial view and TF history')
        handle = self.future(nav.send_goal_async(NavigateToPose.Goal(pose=goal)), 20, 'navigation acceptance')
        if not handle.accepted:
            raise RuntimeError('Navigation rejected')
        start = time.monotonic()
        answer = self.future(handle.get_result_async(), 450, 'navigation result')
        if self.planner_id == 'UPath':
            self.wait(lambda: bool(self.metrics), 10, 'UPath diagnostics')
        else:
            # Use the synchronously flushed log, including the last failed call
            # even if its ROS diagnostic is delivered after the action result.
            self.metrics = [json.loads(line) for line in
                            (self.out/'navfn_calls.jsonl').read_text().splitlines()]
            if not self.metrics:
                raise RuntimeError('NavFn timing log is empty')
        error = math.hypot(self.truth.translation.x-x, self.truth.translation.y-y)
        report = dict(scenario=self.spec['scenario'], planner=self.planner_id,
                      planner_plugin=self.planner_plugin,
                      device=self.spec.get('inference_device', 'cpu'), plan_updates=self.plan_updates,
                      action_status=answer.status, error_code=answer.result.error_code,
                      ground_truth_error_m=error, minimum_clearance_m=self.min_clearance,
                      scan_messages=self.scans, marker_updates=self.marker_successes,
                      navigation_wall_seconds=time.monotonic()-start, diagnostics=self.metrics,
                      trajectory=self.trail, lifecycle=self.states)
        report['visualization_mode'] = 'split' if self.split_view else 'gazebo'
        report['ros_trajectory'] = self.ros_trail
        report['local_costmap_messages'] = self.local_costmap_count
        report['mapping'] = json.loads((self.out/'mapping_state.json').read_text())
        truth_tolerance = self.spec.get('ground_truth_position_tolerance_m', .4)
        report['ground_truth_position_tolerance_m'] = truth_tolerance
        planning = [m['values'] for m in self.metrics if m['state'] == 'upath'
                    and 'plugin_total_time_ms' in m['values']]
        import numpy as np
        timings = [m['plugin_total_time_ms'] for m in planning]
        report['planning_timing'] = None
        if self.planner_id == 'UPath':
            from report import statistics
            report['planning_timing'] = {
                'scope': 'UPath createPlan: snapshot + CF cache/inference + A* + ROS path',
                'budget_ms': 100., **statistics(planning),
                'cache_hits': sum(bool(m.get('factor_cache_hit')) for m in planning),
                'inference_runs': sum(not m.get('factor_cache_hit', False) for m in planning)}
            for label, hit in (('cache_hit', True), ('cache_miss', False)):
                group = [m for m in planning
                         if bool(m.get('factor_cache_hit', False)) == hit]
                report['planning_timing'][label] = statistics(group)
            (self.out/'planning_timing.json').write_text(json.dumps(report['planning_timing'], indent=2))
        else:
            from report import statistics
            all_calls = [m['values'] for m in self.metrics]
            report['planning_timing'] = {
                'scope': 'Installed NavFn createPlan: costmap snapshot + Dijkstra potentials + path extraction + ROS path',
                'clock': 'std::chrono::steady_clock (wall time)',
                'budget_ms': 100., **statistics(all_calls),
                'successful': statistics([v for v in all_calls if v['outcome'] == 'success']),
                'failed': statistics([v for v in all_calls if v['outcome'] == 'error']),
                'canceled': statistics([v for v in all_calls if v['outcome'] == 'canceled'])}
            (self.out/'planning_timing.json').write_text(json.dumps(report['planning_timing'], indent=2))
        succeeded = (answer.status == 4 and answer.result.error_code == 0 and error <= truth_tolerance
                     and self.min_clearance >= 0 and
                     self.plan_updates > 1 and
                     (self.planner_id != 'UPath' or any(m['state'] == 'upath' for m in self.metrics)))
        report['status'] = 'succeeded' if succeeded else 'failed'
        (self.out / 'result.json').write_text(json.dumps(report, indent=2))
        if not succeeded and not self.spec['scenario'].startswith('upf_'):
            raise RuntimeError('Navigation validation failed; see result.json')
        rclpy.spin(self)


if __name__ == '__main__':
    rclpy.init()
    node = Demo()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        (node.out / 'failure.json').write_text(json.dumps({'error': str(exc)}))
        raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
