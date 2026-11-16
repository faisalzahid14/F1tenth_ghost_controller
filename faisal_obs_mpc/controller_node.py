"""Competition Known obstacle-track controller; no hidden-track use."""
import csv
from datetime import datetime
import math
import os
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from ament_index_python.packages import get_package_share_directory
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from .tracking import ClosedRoute, route_lidar_speed_limit, CurvatureSpeedPlanner
from .controller_bank import command,MODES
from .clearance import KnownMapClearance
from .envelope import WidthEnvelope
from .pace import PaceSupervisor,effective_settings,blended_profile
from .map_tracking import SteeringLookup, map_guidance, LR, WHEELBASE, MAX_SPEED_CAP, tracking_speed_limit


class CompetitionController(Node):
    def __init__(self):
        super().__init__('faisal_obs_mpc')
        self.declare_parameter('track','levine_obs')
        self.track=str(self.get_parameter('track').value)
        if self.track!='levine_obs':
            raise ValueError('This controller is for levine_obs only')
        default_route = os.path.join(get_package_share_directory('faisal_obs_mpc'),
                                     'routes', self.track+'_route.csv')
        self.declare_parameter('route_file', default_route)
        self.declare_parameter('profile', 'race')
        self.profile = str(self.get_parameter('profile').value)
        from .profiles import PROFILES,profile_config
        if self.profile not in PROFILES:
            raise ValueError('Unknown profile; see profiles.py')
        config = profile_config(self.profile,self.track)
        self.supervisor=PaceSupervisor()
        self.adaptive_pace=bool(config.get('adaptive_pace',False))
        self.declare_parameter('max_speed', config['max_speed'])
        for key in ['lookahead','command_accel','braking_decel','prediction_time']:
            self.declare_parameter(key, config[key])
            setattr(self,key,float(self.get_parameter(key).value))
        self.governor_enabled = self.profile != 'reference'
        self.yaw_rate = 0.
        if not (.30 <= self.lookahead <= .55 and .1 <= self.command_accel <= config['command_accel']
                and .3 <= self.braking_decel <= config['braking_decel'] and 0 <= self.prediction_time <= .12):
            raise ValueError('Outside allowed tuning bounds')
        self.declare_parameter('controller_mode', config.get('controller_mode','map'))
        self.declare_parameter('tracking_gain',1.)
        self.declare_parameter('hybrid_weight',.25)
        self.tracking_gain=float(self.get_parameter('tracking_gain').value)
        self.hybrid_weight=float(self.get_parameter('hybrid_weight').value)
        if not .2 <= self.tracking_gain <= 2. or not 0 <= self.hybrid_weight <= 1.:
            raise ValueError('Unsupported controller gain or blend weight')
        self.mode = str(self.get_parameter('controller_mode').value)
        if self.mode != 'map':
            raise ValueError('Comparison steering laws are validation-only; released controller uses map')
        self.lookup = SteeringLookup()
        self.rear_slip = 0.
        self.declare_parameter('adaptive_speed', True)
        self.declare_parameter('lateral_accel', config['lateral_accel'])
        self.declare_parameter('wheelbase', .3302)
        self.declare_parameter('lidar_x', .275)
        self.max_speed = float(self.get_parameter('max_speed').value)
        self.adaptive_speed = bool(self.get_parameter('adaptive_speed').value)
        self.lateral_accel = float(self.get_parameter('lateral_accel').value)
        if not math.isfinite(self.lateral_accel) or not .1 <= self.lateral_accel <= config['lateral_accel']:
            raise ValueError('Lateral acceleration exceeds the selected profile envelope')
        if not self.adaptive_speed:
            self.max_speed = min(self.max_speed,.6)
            self.lateral_accel = .35
        self.wheelbase = float(self.get_parameter('wheelbase').value)
        self.lidar_x = float(self.get_parameter('lidar_x').value)
        if not (math.isfinite(self.max_speed) and 0 < self.max_speed <= min(5.,config['max_speed'])
                and math.isfinite(self.wheelbase) and self.wheelbase > 0
                and math.isfinite(self.lidar_x)):
            raise ValueError('Require 0 < max_speed <= 5, positive wheelbase, finite lidar_x')
        if abs(self.wheelbase-WHEELBASE) > 1e-5:
            raise ValueError('MAP calibration requires the pinned 0.3302 m wheelbase')
        self.route = ClosedRoute(np.loadtxt(self.get_parameter('route_file').value,
                                           delimiter=',', comments='#'))
        self.speed_planner = CurvatureSpeedPlanner(self.route,self.max_speed,self.lateral_accel,self.braking_decel)
        # Match the route and clearance field to the exact released map asset.
        # A mismatch prevents startup, rather than silently using a stale route.
        field_path=os.path.join(get_package_share_directory('faisal_obs_mpc'),'data',self.track+'_clearance.npz')
        installed_map=os.path.join(get_package_share_directory('f1tenth_gym_ros'),'maps',self.track+'.png')
        verified_field=KnownMapClearance(field_path,self.get_parameter('route_file').value,installed_map)
        self.supervisor.clearance=verified_field
        self.envelope=WidthEnvelope(self.route,verified_field,self.lateral_accel,min(config['narrow_ay'],self.lateral_accel),config['width_buffer']) if config['width_aware'] else None
        if self.envelope is not None:self.envelope.apply(self.speed_planner,self.braking_decel)
        self.safe_speed_planner=CurvatureSpeedPlanner(self.route,min(self.max_speed,3.5),min(self.lateral_accel,1.6),min(self.braking_decel,.8))
        self.acquiring = True
        self.state = None
        self.scan_msg = None
        self.odom_time = 0.
        self.scan_time = 0.
        self.command_speed = 0.
        self.command_steer = 0.
        self.last_tick = time.monotonic()
        self.last_log = 0.
        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.odom_sub = self.create_subscription(Odometry, '/ego_racecar/odom', self.odom,
                                                qos_profile_sensor_data)
        self.scan_sub = self.create_subscription(LaserScan, '/scan', self.scan,
                                                qos_profile_sensor_data)
        self.telemetry = None
        self.telemetry_last = 0.
        self.telemetry_flush = 0.
        default_log = os.path.expanduser('~/Downloads/faisal_race_logs/obs_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())+'.csv')
        self.declare_parameter('telemetry_file',default_log)
        log_path = str(self.get_parameter('telemetry_file').value)
        if log_path:
            try:
                log_path=os.path.abspath(os.path.expanduser(log_path))
                os.makedirs(os.path.dirname(log_path),exist_ok=True)
                self.telemetry=open(log_path,'x',newline='')
                self.writer=csv.writer(self.telemetry)
                self.writer.writerow(['wall_time','profile','controller_mode','x','y','yaw','measured_speed',
                    'command_speed','steering','route_error','progress','turn_limit',
                    'profile_limit','lidar_limit','tracking_limit','active_limit',
                    'odom_age','scan_age','control_ms','pace_factor','effective_lateral_accel','effective_braking','yaw_rate','rear_slip','controller_dt','clearance_margin','clearance_allowed','startup_capture'])
                self.get_logger().info('Telemetry: '+log_path)
            except OSError as exc:
                self.get_logger().warning('Telemetry disabled: '+str(exc))
                self.telemetry=None
        self.timer = self.create_timer(.02, self.control)
        self.get_logger().info(f'Levine_obs race v1.3 track={self.track} profile={self.profile} ({self.mode}) route loaded: {self.route.length:.2f} m; '
                               f'speed cap {self.max_speed:.2f} m/s; adaptive={self.adaptive_speed}; clearance_aware={self.supervisor.clearance is not None}. Waiting for odom + LiDAR.')

    def odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        norm = math.sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w)
        values = [p.x, p.y, q.x, q.y, q.z, q.w,
                  msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                  msg.twist.twist.angular.z]
        if not np.isfinite(values).all() or norm < .5:
            self.state = None
            return
        qx, qy, qz, qw = q.x/norm, q.y/norm, q.z/norm, q.w/norm
        yaw = math.atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
        # Pinned bridge publishes rear-axle pose but CoG body-frame velocity.
        # Move the velocity reference back by lr before L1 velocity guidance.
        vx = float(msg.twist.twist.linear.x)
        vy = float(msg.twist.twist.linear.y)-LR*float(msg.twist.twist.angular.z)
        speed = math.hypot(vx,vy)
        self.yaw_rate = float(msg.twist.twist.angular.z)
        self.rear_slip = math.atan2(vy,vx) if speed >= .5 else 0.
        if vx < -.05:
            self.state = None
            return
        self.state = (p.x, p.y, yaw, speed)
        self.odom_time = time.monotonic()

    def scan(self, msg):
        self.scan_msg = msg
        self.scan_time = time.monotonic()

    def close_telemetry(self):
        if self.telemetry is not None:
            try: self.telemetry.close()
            except OSError: pass
            self.telemetry=None

    def publish(self, steer, speed):
        msg = AckermannDriveStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'ego_racecar/base_link'
        msg.drive.steering_angle = float(steer)
        msg.drive.speed = float(speed)
        self.pub.publish(msg)

    def control(self):
        now = time.monotonic()
        dt = float(np.clip(now-self.last_tick, .001, .1))
        self.last_tick = now
        requested_steer, desired_speed, error = 0., 0., 0.
        reason = 'waiting for fresh odometry and LiDAR'
        progress=route_limit=scan_limit=profile_limit=tracking_limit=0.
        active='watchdog'
        pace=self.supervisor.factor if self.adaptive_pace else 1.
        settings=effective_settings(pace,self.max_speed,self.lateral_accel,self.command_accel,self.braking_decel)
        if (self.state is not None and self.scan_msg is not None
                and now-self.odom_time < .35 and now-self.scan_time < .35):
            try:
                pace=self.supervisor.update(self.route,self.state,dt,self.yaw_rate,self.rear_slip) if self.adaptive_pace else 1.
                settings=effective_settings(pace,self.max_speed,self.lateral_accel,self.command_accel,self.braking_decel)
                if self.envelope is not None:
                    actual_station,_=self.route.project(np.array(self.state[:2]))
                    settings['lateral_accel']=self.envelope.limit(actual_station,pace)
                requested_steer, route_limit, error, progress, reason = command(
                    self.mode,self.route,self.state,self.lookup,self.rear_slip,self.yaw_rate,
                    settings['lateral_accel'],self.lookahead,self.prediction_time,
                    self.tracking_gain,self.hybrid_weight)
                # Apply steering slew; LiDAR checks the planned route envelope.
                next_steer = self.command_steer + float(np.clip(
                    requested_steer-self.command_steer, -1.5*dt, 1.5*dt))
                msg = self.scan_msg
                scan_limit, scan_reason = route_lidar_speed_limit(
                    self.route, progress, self.state, msg.ranges, msg.angle_min,
                    msg.angle_increment, msg.range_max, self.lidar_x,min(settings['braking'],1.4))
                profile_limit = blended_profile(pace,self.speed_planner.limit(progress,self.state[3]),self.safe_speed_planner.limit(progress,self.state[3])) if self.adaptive_speed else settings['max_speed']
                margin=-1.
                if self.acquiring and error>.25:
                    margin=self.supervisor.clearance.swept_margin(self.state,self.yaw_rate,self.rear_slip)[1]
                tracking_limit = tracking_speed_limit(self.route,progress,self.state,settings['max_speed'],capture=self.acquiring,clearance_margin=margin) if self.governor_enabled else settings['max_speed']
                if error<.04:self.acquiring=False
                limits={'cap':settings['max_speed'],'turning':route_limit,'lidar':scan_limit,
                        'braking_profile':profile_limit,'tracking':tracking_limit}
                active=min(limits,key=limits.get)
                desired_speed=limits[active]
                requested_steer = next_steer
                if scan_limit < min(self.max_speed, route_limit, profile_limit):
                    reason = scan_reason
                if active == 'tracking': reason = 'tracking-error speed reduction'
            except Exception as exc:
                desired_speed = 0.
                requested_steer = 0.
                reason = f'protective stop: {exc}'
                active='exception'
        # No minimum speed. Braking requests apply immediately; acceleration is gradual.
        self.command_speed = min(desired_speed, self.command_speed+(settings['command_accel'] if self.adaptive_speed else .5)*dt)
        self.command_steer = requested_steer
        self.publish(self.command_steer, self.command_speed)
        if self.telemetry is not None and self.state is not None and now-self.telemetry_last>=.1:
            try:
                self.writer.writerow([time.time(),self.profile,self.mode,*self.state[:3],self.state[3],
                    self.command_speed,self.command_steer,error,progress,route_limit,profile_limit,
                    scan_limit,tracking_limit,active,now-self.odom_time,now-self.scan_time,
                    1000*(time.monotonic()-now),pace,settings['lateral_accel'],settings['braking'],
                    self.yaw_rate,self.rear_slip,dt,self.supervisor.last_margin,int(self.supervisor.clearance_allowed),int(self.acquiring)])
                self.telemetry_last=now
                if now-self.telemetry_flush>=1.:
                    self.telemetry.flush();self.telemetry_flush=now
            except OSError:
                self.close_telemetry()
        if now-self.last_log > 2:
            self.get_logger().info(f'{reason} | v={self.command_speed:.2f} m/s '
                                   f'steer={math.degrees(self.command_steer):.1f} deg '
                                   f'actual={self.state[3] if self.state else 0.:.2f} m/s limit={active} pace={pace:.2f} route_error={error:.2f} m')
            self.last_log = now


def main(args=None):
    rclpy.init(args=args)
    node = CompetitionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish(0., 0.)
        node.close_telemetry()
        node.destroy_node()
        rclpy.try_shutdown()
