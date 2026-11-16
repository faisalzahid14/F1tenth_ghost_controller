"""Development-only ROS stubs: interface wiring, not ROS integration testing."""
import sys,types,time,math,tempfile,csv,shutil
from pathlib import Path
from types import SimpleNamespace as N
TESTDIR=Path(tempfile.mkdtemp(prefix='race_lab_wiring_'))
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
def module(name,**values):
 m=types.ModuleType(name);m.__dict__.update(values);sys.modules[name]=m;return m
class Message:
 def __init__(self):self.header=N(stamp=None,frame_id='');self.drive=N(steering_angle=0.,speed=0.)
class FakeNode:
 def __init__(self,name):self.params={'track':TRACK,'profile':PROFILE,'controller_mode':MODE,'telemetry_file':str(TESTDIR/(TRACK+'_'+PROFILE+'_'+MODE+'.csv'))};self.sent=[]
 def declare_parameter(self,k,v):self.params.setdefault(k,v)
 def get_parameter(self,k):return N(value=self.params[k])
 def get_logger(self):return N(info=lambda x:None,warning=lambda x:None)
 def get_clock(self):return N(now=lambda:N(to_msg=lambda:None))
 def create_publisher(self,*args):return N(publish=self.sent.append)
 def create_subscription(self,*args):return None
 def create_timer(self,*args):return None
module('rclpy');module('rclpy.node',Node=FakeNode);module('rclpy.qos',qos_profile_sensor_data=None)
GYM_SHARE=TESTDIR/'gym';(GYM_SHARE/'maps').mkdir(parents=True)
for track in ['levine_obs']:
 shutil.copyfile(root/('validation/'+track+'.png'),GYM_SHARE/('maps/'+track+'.png'))
module('ament_index_python');module('ament_index_python.packages',get_package_share_directory=lambda name:str(GYM_SHARE if name=='f1tenth_gym_ros' else root))
for pkg,msg in [('ackermann_msgs','AckermannDriveStamped'),('nav_msgs','Odometry'),('sensor_msgs','LaserScan')]:
 module(pkg);module(pkg+'.msg',**{msg:Message})
from faisal_obs_mpc.controller_node import CompetitionController
import numpy as np
import faisal_obs_mpc.controller_node as core
original_guard=core.route_lidar_speed_limit
braking_used=[]
def checked_guard(*args,**kwargs):
 braking_used.append(args[-1])
 assert args[-1]<=1.4, 'planned braking must not increase live LiDAR braking assumption'
 return original_guard(*args,**kwargs)
core.route_lidar_speed_limit=checked_guard
angles=np.linspace(-3*math.pi/4,3*math.pi/4,819)
for TRACK in ['levine_obs']:
 for PROFILE in ['race','baseline','conservative']:
  MODE='map'
  node=CompetitionController()
  assert node.supervisor.clearance is not None
  assert (node.envelope is not None)==(PROFILE=='race')
  station,_=node.route.project(np.array([-5.,-.2]));xy=node.route.at(station)
  tangent=node.route.at(station+.04)-node.route.at(station-.04);yaw=math.atan2(tangent[1],tangent[0])
  pose=N(position=N(x=float(xy[0]),y=float(xy[1])),orientation=N(x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2)))
  twist=N(linear=N(x=0.,y=0.),angular=N(z=0.))
  node.odom(N(pose=N(pose=pose),twist=N(twist=twist)))
  scan=N(ranges=np.minimum(25.,.7/np.maximum(np.abs(np.sin(angles)),1e-5)),angle_min=angles[0],angle_increment=angles[1]-angles[0],range_max=25.)
  node.scan(scan);node.control()
  assert node.sent[-1].drive.speed>0
  node.command_speed=1.;node.scan_time=time.monotonic()-1.;node.control()
  assert node.sent[-1].drive.speed==0.,'stale scan must override acceleration ramp'
  node.scan(scan);scan.ranges=np.full(len(scan.ranges),float('nan'));node.control()
  assert node.sent[-1].drive.speed==0.,'invalid scan must stop'
  node.close_telemetry()
  with (TESTDIR/(TRACK+'_'+PROFILE+'_'+MODE+'.csv')).open() as file:
   data=list(csv.DictReader(file))
  assert data and None not in data[0] and all(v is not None for v in data[0].values()) and data[0]['controller_mode']==MODE
  print(TRACK,PROFILE,'wiring/guards/telemetry PASS')
assert max(braking_used)==1.4 and min(braking_used)==.8
print('Independent conservative live-LiDAR braking PASS')
# Altered map bytes must prevent construction, before driving can begin.
with (GYM_SHARE/'maps/levine_obs.png').open('ab') as out:out.write(b'mismatch')
try:CompetitionController()
except ValueError:print('Mismatched map startup rejection PASS')
else:raise AssertionError('Mismatched map did not prevent startup')
