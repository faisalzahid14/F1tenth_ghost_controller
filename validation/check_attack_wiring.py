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
from faisal_obs_mpc.attack_node import AttackController
import numpy as np
TRACK='levine_obs';MODE='trajectory'
for PROFILE in ['stable','predictive','mpc']:
    node=AttackController()
    z=node.route.sample(1.);xy=node.route.at(1.);yaw=float(z[4]);r=.4;vx=2.;vy=.1
    pose=N(position=N(x=float(xy[0]),y=float(xy[1])),orientation=N(x=0.,y=0.,z=math.sin(yaw/2),w=math.cos(yaw/2)))
    twist=N(linear=N(x=vx,y=vy),angular=N(z=r))
    node.odom(N(pose=N(pose=pose),twist=N(twist=twist)))
    assert abs(node.state[3]-math.hypot(vx,vy-.17145*r))<1e-10
    angles=np.linspace(-3*math.pi/4,3*math.pi/4,819)
    scan=N(ranges=np.minimum(25.,.8/np.maximum(np.abs(np.sin(angles)),1e-5)),angle_min=angles[0],angle_increment=angles[1]-angles[0],range_max=25.)
    node.scan(scan);node.last_tick=time.monotonic()-.02;node.control()
    assert 0<=node.sent[-1].drive.speed<=12. and abs(node.sent[-1].drive.steering_angle)<=.4189
    node.scan_time=time.monotonic()-1.;node.control()
    assert node.sent[-1].drive.speed==0.,'stale scan must stop'
    node.scan(scan);node.last_tick=time.monotonic()-.02;node.control()
    assert node.sent[-1].drive.speed==0.,'stale-state stop must latch'
    node.fault=''
    node.scan(scan);node.last_tick=time.monotonic()-.06;node.control()
    assert node.sent[-1].drive.speed==0.,'missed deadline must stop'
    assert node.fault,'missed-deadline stop must latch after motion'
    node.fault=''
    node.last_tick=time.monotonic()-.02;scan.ranges=np.full(819,np.nan);node.scan(scan);node.control()
    assert node.sent[-1].drive.speed==0.,'invalid returns must stop'
    node.close_telemetry()
    with (TESTDIR/(TRACK+'_'+PROFILE+'_'+MODE+'.csv')).open() as f:
        rows=list(csv.DictReader(f));assert rows and all(None not in row and all(v is not None for v in row.values()) for row in rows)
    print(PROFILE,'adapter / velocity conversion / watchdog / deadlines / telemetry PASS')
with (GYM_SHARE/'maps/levine_obs.png').open('ab') as f:f.write(b'mismatch')
try:AttackController()
except ValueError:print('Changed map startup rejection PASS')
else:raise AssertionError('Changed map accepted')
