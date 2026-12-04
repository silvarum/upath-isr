from pathlib import Path
import os, json
p=Path(os.environ.get('BASELINE_OUTPUT', Path(__file__).resolve().parent))
rects=[(-4,0,.1,8),(4,0,.1,8),(0,-4,8,.1),(0,4,8,.1),(.5,0,1,1),(2,1.7,.8,.6)]
if 'BASELINE_RECTS' in os.environ:
 rects=json.loads(os.environ['BASELINE_RECTS'])
models=[]
for i,(x,y,sx,sy) in enumerate(rects):
 models.append(f'''<model name="obstacle_{i}"><static>true</static><pose>{x} {y} 0.5 0 0 0</pose><link name="body"><collision name="collision"><geometry><box><size>{sx} {sy} 1</size></box></geometry></collision><visual name="visual"><geometry><box><size>{sx} {sy} 1</size></box></geometry><material><diffuse>0.5 0.6 0.7 1</diffuse></material></visual></link></model>''')
world='''<?xml version="1.0"?><sdf version="1.9"><world name="baseline">
<physics name="physics" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor></physics>
<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
<gravity>0 0 -9.8</gravity>
<light type="directional" name="sun"><pose>0 0 10 0 0 0</pose><diffuse>0.8 0.8 0.8 1</diffuse><direction>-0.5 0.1 -0.9</direction></light>
<model name="ground"><static>true</static><link name="ground"><collision name="collision"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry></collision><visual name="visual"><geometry><plane><normal>0 0 1</normal><size>100 100</size></plane></geometry></visual></link></model>
'''+''.join(models)+'</world></sdf>'
(p/'world.sdf').write_text(world)
n=180; res=.05; origin=-4.5
pixels=bytearray()
for row in range(n):
 y=origin+(n-1-row+.5)*res
 for col in range(n):
  x=origin+(col+.5)*res
  blocked=abs(x)>=4 or abs(y)>=4 or any(abs(x-a)<=w/2 and abs(y-b)<=h/2 for a,b,w,h in rects)
  pixels.append(0 if blocked else 254)
(p/'map.pgm').write_bytes(f'P5\n{n} {n}\n255\n'.encode()+pixels)
(p/'map.yaml').write_text('image: map.pgm\nmode: trinary\nresolution: 0.05\norigin: [-4.5, -4.5, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')
