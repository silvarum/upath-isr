"""Fixed deterministic fixtures, generated from the stage-2 world/map generator."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import yaml
from ament_index_python.packages import get_package_share_directory

root = Path(os.environ['EXPERIMENT_DIR'])
out = Path(os.environ['RUN_DIR'])
scenario, planner = sys.argv[1:3]
bounds = [(-4,0,.1,8),(4,0,.1,8),(0,-4,8,.1),(0,4,8,.1)]
specs = {
    'open': dict(seed=6101, rects=[], start=(-2.,-2.,math.pi/2), goal=(-2.,1.5,math.pi/2)),
    'narrow': dict(seed=6102, rects=[(0,0,6.9,.2)], start=(-2.,-2.,0.), goal=(-2.,2.,math.pi)),
    'topology': dict(seed=6103, rects=[(-.3,0,.2,4.8),(1.0,-2.3,2.6,.2),(1.0,2.3,2.6,.2)],
                     start=(-2.,-1.5,math.pi/2), goal=(1.2,0.,math.pi)),
}
# A 1.1 m central opening; TurtleBot's configured diameter is 0.44 m.
specs['narrow']['rects'] = [(-2.275,0,3.45,.2),(2.275,0,3.45,.2)]
spec = specs[scenario]
rects = bounds + spec['rects']
out.mkdir(parents=True, exist_ok=True)
def generate(directory, rectangles):
    directory.mkdir(exist_ok=True)
    os.environ['BASELINE_OUTPUT'] = str(directory)
    os.environ['BASELINE_RECTS'] = json.dumps(rectangles)
    runpy.run_path(str(root/'baseline/generate_world.py'))
generate(out, rects)
world = (out/'world.sdf').read_text().replace('<gravity>', '<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/><gravity>')
(out/'world.sdf').write_text(world)
robot=(Path(get_package_share_directory('nav2_minimal_tb3_sim'))/'urdf/gz_waffle.sdf.xacro').read_text()
robot=robot.replace('</model>', '<plugin filename="gz-sim-pose-publisher-system" name="gz::sim::systems::PosePublisher"><publish_link_pose>false</publish_link_pose><publish_model_pose>true</publish_model_pose><publish_nested_model_pose>false</publish_nested_model_pose><use_pose_vector_msg>true</use_pose_vector_msg><update_frequency>50</update_frequency></plugin></model>')
(out/'robot.sdf.xacro').write_text(robot)
dynamic = [-2., -.2, .7, .7]
generate(out/'changed', rects+[dynamic])
generate(out/'sealed', bounds+[(0,0,8,.3)])
goal = {k:dict(zip(('x','y','yaw'),spec[k])) for k in ('start','goal')}
goal.update(frame_id='map', position_tolerance_m=.30, yaw_tolerance_rad=.30)
(out/'goal.json').write_text(json.dumps(goal,indent=2))
spec.update(scenario=scenario,planner=planner,rects=rects,dynamic=dynamic,
            robot_collision_radius_m=.25)
(out/'scenario.json').write_text(json.dumps(spec,indent=2))
params=yaml.safe_load((root/'baseline/nav2_params.yaml').read_text())
params['amcl']['ros__parameters']['initial_pose']={**goal['start'],'z':0.}
params['amcl']['ros__parameters']['random_seed']=spec['seed']
params['controller_server']['ros__parameters']['FollowPath']['regenerate_noises']=False
plugin = yaml.safe_load((root/'ros_ws/src/upath_nav2_planner/config/planner.yaml').read_text())['planner_server']['ros__parameters']['UPath']
planner_params=params['planner_server']['ros__parameters']
planner_params['planner_plugins']=['GridBased','UPath']
planner_params['UPath']={**plugin, 'device':'cpu'}
planner_params['GridBased']['allow_unknown']=False
planner_params['expected_planner_frequency']=1.0
if scenario=='open' and planner=='UPath':
    (out/'corrupt.pt').write_bytes(b'corrupt-checkpoint-fixture-stage-6')
    for name, extra in {
        'Missing':{'model_path':str(out/'absent.pt')},
        'Corrupt':{'model_path':str(out/'corrupt.pt')},
        'Timeout':{'inference_timeout':1e-9},
        'Strict':{'inference_timeout':1e-9,'enable_fallback':False},
    }.items():
        planner_params['planner_plugins'].append(name)
        planner_params[name]={**plugin,**extra}
# Keep the stock BT and controller; choose the planner via the BT selector topic.
(out/'nav2_params.yaml').write_text(yaml.safe_dump(params))
qos=yaml.safe_load((root/'baseline/record_qos.yaml').read_text())
qos['/upath/path']=qos['/global_path'].copy()
qos['/standard/path']=qos['/global_path'].copy()
(out/'record_qos.yaml').write_text(yaml.safe_dump(qos))
