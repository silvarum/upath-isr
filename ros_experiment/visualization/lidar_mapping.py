"""Publish an initially unknown map using /scan and odometry, without AMCL."""
import json
import math
import os
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped, Point
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from tf2_ros import Buffer, TransformListener, StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray
from scan_map import ScanMap


def yaw(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


class Mapping(Node):
    def __init__(self):
        super().__init__('lidar_mapping')
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.out = Path(os.environ['RUN_DIR'])
        # Known initial pose anchors odometry; neither obstacles nor world poses
        # are read. goal.json contains only the mission start/goal coordinates.
        self.start = json.loads((self.out/'goal.json').read_text())['start']
        geometry = self.out/'mapping_config.json'
        # This file contains only grid dimensions/origin, never obstacle data.
        self.map = ScanMap(**json.loads(geometry.read_text())) if geometry.exists() else ScanMap()
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.broadcaster = StaticTransformBroadcaster(self)
        self.anchored = False
        self.anchor = (0., 0., 0.)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(OccupancyGrid, '/map', qos)
        self.markers = self.create_publisher(MarkerArray, '/visualization/observed_map', qos)
        self.create_subscription(LaserScan, '/scan', self.scan, qos_profile_sensor_data)
        self.create_timer(1., self.visualize)
        self.events = (self.out/'mapping_events.jsonl').open('w', buffering=1)
        self.publish()  # Every cell is unknown before the first observation.

    def publish(self):
        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.width, msg.info.height = self.map.width, self.map.height
        msg.info.resolution = self.map.resolution
        msg.info.origin.position.x, msg.info.origin.position.y = self.map.origin
        msg.info.origin.orientation.w = 1.
        msg.data = self.map.data.tolist()
        self.publisher.publish(msg)

    def scan(self, scan):
        try:
            base = self.tf.lookup_transform('odom', 'base_footprint', Time()).transform
            laser = self.tf.lookup_transform('odom', scan.header.frame_id,
                        Time.from_msg(scan.header.stamp)).transform
        except Exception:
            return
        if not self.anchored:
            angle = self.start['yaw']-yaw(base.rotation)
            ca, sa = math.cos(angle), math.sin(angle)
            ox = self.start['x']-ca*base.translation.x+sa*base.translation.y
            oy = self.start['y']-sa*base.translation.x-ca*base.translation.y
            self.anchor = (ox, oy, angle)
            transform = TransformStamped()
            transform.header.frame_id, transform.child_frame_id = 'map', 'odom'
            transform.header.stamp = self.get_clock().now().to_msg()
            transform.transform.translation.x, transform.transform.translation.y = ox, oy
            transform.transform.rotation.z, transform.transform.rotation.w = math.sin(angle/2), math.cos(angle/2)
            self.broadcaster.sendTransform(transform)
            self.anchored = True
        ox, oy, angle = self.anchor
        ca, sa = math.cos(angle), math.sin(angle)
        p = laser.translation
        pose = (ox+ca*p.x-sa*p.y, oy+sa*p.x+ca*p.y, angle+yaw(laser.rotation))
        changed = self.map.integrate(scan.ranges, scan.angle_min, scan.angle_increment,
                                    scan.range_min, scan.range_max, pose)
        self.publish()
        status = {'sim_time_s': self.get_clock().now().nanoseconds/1e9,
                  'scan_time_s': scan.header.stamp.sec+scan.header.stamp.nanosec/1e9,
                  'revision': self.map.revision, 'integrated_scans': self.map.scans,
                  'changed_cells': changed, 'known_cells': int(self.map.seen.sum()),
                  'occupied_cells': int(np.count_nonzero(self.map.data == 100)),
                  'unknown_cells': int(np.count_nonzero(self.map.data == -1)),
                  'laser_map_pose': pose, 'sources': ['/scan', '/tf'],
                  'reference_map_loaded': False}
        self.events.write(json.dumps(status)+'\n')
        temporary = self.out/'mapping_state.tmp.json'
        temporary.write_text(json.dumps(status))
        os.replace(temporary, self.out/'mapping_state.json')

    def visualize(self):
        # POINTS render as squares in RViz's orthographic view and avoid the
        # indexed-map shader problem in Mesa. Only observed cells are displayed.
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns, marker.id, marker.type = 'observed_map', 0, Marker.POINTS
        marker.pose.orientation.w = 1.
        marker.scale.x = marker.scale.y = self.map.resolution
        marker.color.a = 1.
        for index in np.flatnonzero(self.map.seen):
            marker.points.append(Point(
                x=float(self.map.origin[0]+(index % self.map.width+.5)*self.map.resolution),
                y=float(self.map.origin[1]+(index // self.map.width+.5)*self.map.resolution), z=-.03))
            color = ColorRGBA(r=.7, g=.72, b=.78, a=1.) if self.map.data[index] == 100 \
                else ColorRGBA(r=.17, g=.23, b=.3, a=1.)
            marker.colors.append(color)
        self.markers.publish(MarkerArray(markers=[marker]))
        np.save(self.out/'observed_map.npy', self.map.data.reshape(self.map.height, self.map.width))


if __name__ == '__main__':
    rclpy.init()
    node = Mapping()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.events.close()
        node.destroy_node()
        rclpy.try_shutdown()
