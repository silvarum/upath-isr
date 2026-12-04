"""Prepare the existing fixtures for UPath or stock NavFn demonstrations."""
import json
import os
from pathlib import Path
import runpy
import sys
import shutil
import yaml
from ament_index_python.packages import get_package_share_directory

root = Path(os.environ['EXPERIMENT_DIR'])
out = Path(os.environ['RUN_DIR'])
scenario = sys.argv[1]
planner_id = os.environ.get('VISUALIZATION_PLANNER', 'UPath')
if planner_id not in ('UPath', 'GridBased'):
    raise ValueError('VISUALIZATION_PLANNER must be UPath or GridBased')
sys.argv = [str(root / 'e2e/prepare.py'), 'open' if scenario == 'baseline' or scenario.startswith('upf_') else scenario, planner_id]
runpy.run_path(str(root / 'e2e/prepare.py'), run_name='__main__')
if scenario == 'baseline':
    for filename in ('map.pgm', 'map.yaml', 'goal.json', 'world.sdf'):
        shutil.copyfile(root / 'baseline' / filename, out / filename)
    world_path = out / 'world.sdf'
    world_path.write_text(world_path.read_text().replace('<gravity>',
        '<plugin filename="gz-sim-scene-broadcaster-system" '
        'name="gz::sim::systems::SceneBroadcaster"/><gravity>'))
    spec_path = out / 'scenario.json'
    spec = json.loads(spec_path.read_text())
    spec.update(scenario='baseline', seed=6104,
                rects=[[-4, 0, .1, 8], [4, 0, .1, 8], [0, -4, 8, .1],
                       [0, 4, 8, .1], [.5, 0, 1, 1], [2, 1.7, .8, .6]])
    spec_path.write_text(json.dumps(spec, indent=2))
if scenario.startswith('upf_'):
    from upf import prepare_task
    prepare_task(root, out, scenario, planner_id)
spec = json.loads((out/'scenario.json').read_text())
span = spec.get('view_span_m', 8.)
params_path = out / 'nav2_params.yaml'
params = yaml.safe_load(params_path.read_text())
planner = params['planner_server']['ros__parameters']
selected = planner[planner_id]
selected['allow_unknown'] = True
if planner_id == 'UPath':
    device = os.environ.get('VISUALIZATION_DEVICE', 'cuda:0')
    selected.update(device=device, search_backend='cpp', enable_fallback=False,
                    use_cuda_graph=device.startswith('cuda:'),
                    python_executable=os.environ['UPATH_PYTHON'],
                    factor_cache_size=16, cpu_warmup_steps=5 if device == 'cpu' else 0,
                    cpu_execution_mode='torchscript' if device == 'cpu' else 'eager')
else:
    device = 'cpu'
    selected['plugin'] = 'navfn_timing::TimedNavfnPlanner'
spec['planner_plugin'] = selected['plugin']
spec['inference_device'] = device
(out/'scenario.json').write_text(json.dumps(spec, indent=2))
params['planner_server']['ros__parameters'] = {
    'planner_plugins': [planner_id], 'expected_planner_frequency': 10.0, planner_id: selected}
global_map = params['global_costmap']['global_costmap']['ros__parameters']
global_map.update(update_frequency=5., publish_frequency=5.,
                  plugins=['static_layer', 'inflation_layer'])
global_map['static_layer'].update(map_topic='/map', subscribe_to_updates=True,
                                map_subscribe_transient_local=True)
params.pop('amcl', None)
bt_source = Path(get_package_share_directory('nav2_bt_navigator')) / \
    'behavior_trees/navigate_to_pose_w_replanning_and_recovery.xml'
bt_path = out/'lidar_replanning.xml'
bt_xml = bt_source.read_text()
if 'hz="1.0"' not in bt_xml:
    raise RuntimeError(f'Unexpected replanning rate in {bt_source}')
bt_path.write_text(bt_xml.replace('hz="1.0"', 'hz="5.0"')
                   .replace('default_planner="GridBased"', f'default_planner="{planner_id}"'))
params['bt_navigator']['ros__parameters']['default_nav_to_pose_bt_xml'] = str(bt_path)
navigation_source = Path(get_package_share_directory('nav2_bringup'))/'launch/navigation_launch.py'
navigation = navigation_source.read_text()
available = sorted(os.sched_getaffinity(0))
if len(available) >= 4:
    prefix = 'taskset -c '+','.join(map(str, available[-2:]))
    navigation = navigation.replace("package='nav2_planner',",
        f"prefix=[{prefix!r}], package='nav2_planner',", 1)
(out/'navigation.launch.py').write_text(navigation)
params_path.write_text(yaml.safe_dump(params))

# The demo needs the lidar only; skip rendering the unused RGB-D camera.
import xml.etree.ElementTree as ET
ET.register_namespace('xacro', 'http://www.ros.org/wiki/xacro')
robot_path = out / 'robot.sdf.xacro'
robot = ET.fromstring(robot_path.read_text())
for link in robot.findall('.//link'):
    for sensor in list(link.findall('sensor')):
        if sensor.attrib.get('type') == 'depth_camera':
            link.remove(sensor)
robot_path.write_text(ET.tostring(robot, encoding='unicode'))
world_path = out / 'world.sdf'
world = ET.fromstring(world_path.read_text())
visual = world.find(".//model[@name='ground']/link/visual")
material = ET.SubElement(visual, 'material')
ET.SubElement(material, 'ambient').text = '0.25 0.30 0.35 1'
ET.SubElement(material, 'diffuse').text = '0.25 0.30 0.35 1'
world_path.write_text(ET.tostring(world, encoding='unicode'))

# Use the installed GUI configuration, with an overview of the entire 8 m map.
from ament_index_python.packages import get_package_share_directory
gui = (Path(get_package_share_directory('gz_sim_vendor')) /
       '../../opt/gz_sim_vendor/share/gz/gz-sim8/gui/gui.config').resolve()
text = gui.read_text().replace('show_again="true"', 'show_again="false"')
text = text.replace('<width>1000</width>', '<width>1024</width>')
text = text.replace('<height>845</height>', '<height>900</height>')
text = text.replace('<camera_pose>-6 0 6 0 0.5 0</camera_pose>',
                    f'<camera_pose>0 {-span} {span*1.25} 0 0.90 1.5708</camera_pose>')
text = text.replace('<background_color>0.8 0.8 0.8</background_color>',
                    '<background_color>0.12 0.16 0.20</background_color>')
gui_tree = ET.fromstring('<gui>' + text.replace('<?xml version="1.0"?>', '') + '</gui>')
keep = {'MinimalScene', 'GzSceneManager', 'InteractiveViewControl', 'CameraTracking',
        'MarkerManager', 'WorldControl', 'WorldStats', 'EntityContextMenuPlugin', 'SelectEntities'}
for plugin in list(gui_tree.findall('plugin')):
    if plugin.attrib['filename'] not in keep:
        gui_tree.remove(plugin)
text = '\n'.join(ET.tostring(child, encoding='unicode') for child in gui_tree)
(out / 'gui.config').write_text(text)

# Real RViz displays subscribed to ROS topics. The map known to Nav2 is optional;
# the default view shows the current lidar observations and local obstacle costs.
rviz_path = Path(get_package_share_directory('nav2_bringup')) / 'rviz/nav2_default_view.rviz'
rviz = yaml.safe_load(rviz_path.read_text())
manager = rviz['Visualization Manager']
stock = manager['Displays']
robot_display = next(d for d in stock if d.get('Class') == 'rviz_default_plugins/RobotModel')
robot_display.update(Enabled=True, Value=True)
robot_display['Description Topic']['Durability Policy'] = 'Transient Local'
scan_display = next(d for d in stock if d.get('Class') == 'rviz_default_plugins/LaserScan')
scan_display.update(Name='Lidar /scan', Color='0; 210; 255',
                    **{'Color Transformer': 'FlatColor', 'Use rainbow': False,
                       'Size (Pixels)': 3, 'Decay Time': 0})
known_map = next(d for d in stock if d.get('Class') == 'rviz_default_plugins/Map')
known_map.update(Name='Known map (optional)', Enabled=False, Value=False, Alpha=.25)
topic = lambda name, transient=False: {
    'Value': name, 'Depth': 1, 'History Policy': 'Keep Last',
    'Reliability Policy': 'Reliable',
    'Durability Policy': 'Transient Local' if transient else 'Volatile'}
costmap_display = {
    'Class': 'rviz_default_plugins/Map', 'Name': 'Local obstacles and inflation',
    'Enabled': False, 'Value': False, 'Alpha': .6, 'Color Scheme': 'costmap',
    'Draw Behind': True, 'Use Timestamp': False,
    'Topic': topic('/local_costmap/costmap', True),
    'Update Topic': topic('/local_costmap/costmap_updates')}
path_display = {
    'Class': 'rviz_default_plugins/Path', 'Name': planner_id+' plan',
    'Enabled': True, 'Value': True, 'Alpha': 1, 'Color': '30; 255; 90',
    'Line Style': 'Billboards', 'Line Width': .045, 'Pose Style': 'None',
    'Buffer Length': 1, 'Offset': {'X': 0, 'Y': 0, 'Z': .04},
    'Topic': topic('/plan')}
marker_display = {
    'Class': 'rviz_default_plugins/MarkerArray', 'Name': 'Observed area and trajectory',
    'Enabled': True, 'Value': True,
    'Topic': topic('/visualization/ros_markers')}
observed_map = {
    'Class': 'rviz_default_plugins/MarkerArray', 'Name': 'Map discovered from lidar',
    'Enabled': True, 'Value': True,
    'Topic': topic('/visualization/observed_map', True)}
manager['Displays'] = [known_map, observed_map, costmap_display, marker_display,
                       scan_display, path_display, robot_display]
manager['Global Options'].update(**{'Fixed Frame': 'map',
                                     'Background Color': '19; 27; 38', 'Frame Rate': 20})
manager['Views']['Current'].update(Angle=0, Scale=75*8/span, X=0, Y=0,
                                   **{'Target Frame': '<Fixed Frame>'})
rviz['Panels'] = []
rviz['Window Geometry'] = {'Width': 1024, 'Height': 900, 'X': 1150, 'Y': 50,
                           'Hide Left Dock': True, 'Hide Right Dock': True}
(out / 'topdown.rviz').write_text(yaml.safe_dump(rviz, sort_keys=False))
