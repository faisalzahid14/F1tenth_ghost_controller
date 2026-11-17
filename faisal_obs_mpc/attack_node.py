"""ROS adapter for the exact native-validated trajectory policy. Levine_obs only."""
import csv,hashlib,importlib.util,json,math,os,sys,time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from .trajectory import Trajectory
from .attack_policy import AttackPolicy
from .attack_profiles import PROFILES
from .map_tracking import SteeringLookup,LR
from .clearance import KnownMapClearance

class AttackController(Node):
    def __init__(self):
        super().__init__('faisal_obs_mpc')
        self.declare_parameter('track','levine_obs')
        self.declare_parameter('profile','mpc')
        if self.get_parameter('track').value!='levine_obs':
            raise ValueError('This release supports levine_obs only')
        self.profile=str(self.get_parameter('profile').value)
        if self.profile not in PROFILES:raise ValueError('Choose mpc, stable or predictive; baseline is a separate executable')
        share=Path(get_package_share_directory('faisal_obs_mpc'))
        for relative,expected in json.loads((share/'data/attack_manifest.json').read_text()).items():
            if hashlib.sha256((share/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError('Changed optimized trajectory asset: '+relative)
        self.route=Trajectory(share/'data/attack_trajectory.npz')
        if not np.allclose(self.route.points,np.loadtxt(share/'routes/attack_route.csv',delimiter=','),atol=1e-8,rtol=0):
            raise ValueError('Trajectory and verified route disagree')
        field=KnownMapClearance(share/'data/attack_clearance.npz',share/'routes/attack_route.csv',
              Path(get_package_share_directory('f1tenth_gym_ros'))/'maps/levine_obs.png')
        self.policy=AttackPolicy(self.route,SteeringLookup(),clearance=field,**PROFILES[self.profile])
        self.fault='';self.has_commanded=False
        self.state=None;self.scan_msg=None;self.slip=0.;self.yaw_rate=0.
        self.odom_time=0.;self.scan_time=0.;self.last_tick=time.monotonic();self.last_log=0.
        self.pub=self.create_publisher(AckermannDriveStamped,'/drive',10)
        self.odom_sub=self.create_subscription(Odometry,'/ego_racecar/odom',self.odom,qos_profile_sensor_data)
        self.scan_sub=self.create_subscription(LaserScan,'/scan',self.scan,qos_profile_sensor_data)
        self.declare_parameter('telemetry_file','');self.telemetry=None
        log=str(self.get_parameter('telemetry_file').value)
        if log:
            try:
                path=Path(log).expanduser().absolute();path.parent.mkdir(parents=True,exist_ok=True)
                self.telemetry=path.open('x',newline='');self.writer=csv.writer(self.telemetry)
                self.writer.writerow(['wall_time','profile','x','y','yaw','rear_speed','yaw_rate','rear_slip','command_speed','steering','reference_cog_speed','route_error','station','lidar_limit','tracking_limit','active_limit','startup_capture','odom_age','scan_age','controller_dt','control_ms','heading_error','yaw_rate_error','slip_error','feedforward','feedback','state_valid','estimated_steering','delta_reference','steer_rate_reference','mpc_cost','mpc_model_margin','mpc_compute_ms'])
            except OSError as exc:self.get_logger().warning('Telemetry unavailable: '+str(exc))
        self.timer=self.create_timer(.02,self.control)
        self.get_logger().info('Levine_obs dynamic trajectory + scheduled LQR v1.7; profile='+self.profile+'. Waiting for odometry + LiDAR. Simulation-only calibration.')

    def odom(self,msg):
        p=msg.pose.pose.position;q=msg.pose.pose.orientation;t=msg.twist.twist
        values=[p.x,p.y,q.x,q.y,q.z,q.w,t.linear.x,t.linear.y,t.angular.z]
        norm=math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
        if not np.isfinite(values).all() or norm<.5 or t.linear.x<-.05:
            self.state=None;return
        x,y,z,w=q.x/norm,q.y/norm,q.z/norm,q.w/norm
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        # Bridge gives rear pose and CoG body twist. Match the native test state.
        vx=float(t.linear.x);vy=float(t.linear.y)-LR*float(t.angular.z)
        speed=math.hypot(vx,vy);self.yaw_rate=float(t.angular.z)
        self.slip=math.atan2(vy,vx) if speed>=.5 else 0.
        self.state=(float(p.x),float(p.y),yaw,speed);self.odom_time=time.monotonic()

    def scan(self,msg):self.scan_msg=msg;self.scan_time=time.monotonic()

    def publish(self,steer,speed):
        msg=AckermannDriveStamped();msg.header.stamp=self.get_clock().now().to_msg()
        msg.header.frame_id='ego_racecar/base_link'
        msg.drive.steering_angle=float(steer);msg.drive.speed=float(speed);self.pub.publish(msg)

    def control(self):
        now=time.monotonic();dt=now-self.last_tick;self.last_tick=now
        result=None;reason='waiting for fresh odometry + LiDAR';steer=self.policy.steer;speed=0.
        if self.fault:
            reason=self.fault
        elif self.state is not None and self.scan_msg is not None:
            if now-self.odom_time<.10 and now-self.scan_time<.10:
                try:
                    s=self.scan_msg
                    result=self.policy.step(self.state,self.slip,self.yaw_rate,s.ranges,s.angle_min,s.angle_increment,s.range_max,dt)
                    steer=result['steer'];speed=result['speed'];reason=result['reason']
                    self.has_commanded=self.has_commanded or speed>.1 or self.state[3]>.1
                except (ValueError,FloatingPointError,OverflowError) as exc:
                    reason='protective stop: '+str(exc)
                    if self.has_commanded:self.fault=reason
            else:
                reason='protective stop: odometry or LiDAR older than 100 ms'
                if self.has_commanded:self.fault=reason
        elif self.has_commanded:
            self.fault=reason='protective stop: invalid or missing state after motion'
        # Deliberately no second speed-setpoint ramp. Policy bounds requested
        # physical acceleration and inverts the native actuator's speed regulator.
        self.publish(steer,speed)
        if now-self.last_log>=2.:
            self.get_logger().info(f'{reason} | setpoint={speed:.2f} m/s steering={math.degrees(steer):.1f} deg')
            self.last_log=now
        if self.telemetry is not None:
            try:
                v=self.state or (0.,0.,0.,0.);r=result or {}
                self.writer.writerow([now,self.profile,*v,self.yaw_rate,self.slip,speed,steer,r.get('reference_speed',0.),r.get('error',0.),r.get('station',0.),r.get('scan_limit',0.),r.get('tracking_limit',0.),r.get('active','watchdog'),r.get('capture',True),now-self.odom_time,now-self.scan_time,dt,1000*(time.monotonic()-now),r.get('heading_error',0.),r.get('yaw_rate_error',0.),r.get('slip_error',0.),r.get('feedforward',0.),r.get('feedback',0.),self.state is not None,r.get('estimated_steering',0.),r.get('delta_reference',0.),r.get('steer_rate_reference',0.),r.get('mpc_cost',0.),r.get('mpc_model_margin',0.),r.get('mpc_compute_ms',0.)])
                if now-self.last_log<.05:self.telemetry.flush()
            except OSError:self.close_telemetry()

    def close_telemetry(self):
        if self.telemetry is not None:self.telemetry.close();self.telemetry=None

def main(args=None):
    # colcon can generate a /usr/bin/python3 console script even when the
    # simulator's Python dependencies live in its adjacent virtualenv.
    if importlib.util.find_spec('numba') is None:
        gym_share=Path(get_package_share_directory('f1tenth_gym_ros'))
        for parent in gym_share.parents:
            candidate=parent/'.venv/bin/python'
            if candidate.is_file():
                os.execv(str(candidate),[str(candidate),'-m','faisal_obs_mpc.attack_node',*sys.argv[1:]])
        raise RuntimeError('Numba is unavailable and the simulator virtual environment was not found')
    rclpy.init(args=args);node=None
    try:
        node=AttackController();rclpy.spin(node)
    except KeyboardInterrupt:pass
    finally:
        if node is not None:
            for _ in range(3):node.publish(0.,0.)
            node.close_telemetry();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__ == "__main__":
    main()
