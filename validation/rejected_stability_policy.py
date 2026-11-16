"""One shared high-speed control step for native validation and ROS."""
import math
import numpy as np
from .trajectory import wrap
from .map_tracking import LR,MAX_STEER,map_guidance
from .tracking import route_lidar_speed_limit


class AttackPolicy:
    def __init__(self,route,lookup,family=2,lead=.01,speed_factor=1.,scaled=True,
                 max_command=12.,steering_slew=3.,clearance=None,stability_guard=False):
        if family not in range(4) or not 0<=lead<=.04 or not .75<=speed_factor<=1.:
            raise ValueError('Unsupported trajectory feedback configuration')
        if not 0<max_command<=12 or not 0<steering_slew<=3.:
            raise ValueError('Unsupported command limits')
        self.route=route;self.lookup=lookup;self.family=family;self.lead=lead
        self.speed_factor=speed_factor;self.scaled=scaled
        self.max_command=max_command;self.steering_slew=steering_slew
        self.stability_guard=stability_guard;self.stability_hold=0.
        self.acquiring=True;self.steer=0.;self.clearance=clearance

    def step(self,state,slip,yaw_rate,ranges,angle_min,angle_increment,range_max,dt=.02):
        if not np.isfinite([*state,slip,yaw_rate,dt]).all() or not 0<dt<=.05:
            raise ValueError('Invalid state or missed high-speed control deadline')
        steer,reference_speed,error,station,reason=self.route.command(
            state,slip,yaw_rate,self.lookup,self.family,self.lead,self.speed_factor,self.scaled)
        target=self.route.sample(station)
        if self.acquiring:
            steer,_,error,station,reason=map_guidance(self.route,*state,self.lookup,slip,2.,.45,yaw_rate,.08)
            reference_speed=min(1.2,reference_speed)
            rear_heading=target[4]+math.atan2(target[3]*math.sin(target[6])-LR*target[5],target[3]*math.cos(target[6]))
            if error<.025 and abs(wrap(state[2]+slip-rear_heading))<.08 and state[3]>.8:
                self.acquiring=False
        scan_cap,scan_reason=route_lidar_speed_limit(self.route,station,state,ranges,angle_min,angle_increment,range_max,braking_decel=1.4)
        angle=abs(wrap(state[2]-target[4]))
        scale=min(float(np.clip((.09-error)/.06,0.,1.)),float(np.clip((.30-angle)/.22,0.,1.)))
        guard=0. if error>.25 or angle>1. else min(self.max_command,.45+(self.max_command-.45)*scale)
        if self.acquiring and .25<error<=.45 and self.clearance is not None:
            rear_heading=target[4]+math.atan2(target[3]*math.sin(target[6])-LR*target[5],target[3]*math.cos(target[6]))
            if abs(wrap(state[2]+slip-rear_heading))<.35:
                current,future=self.clearance.swept_margin(state,yaw_rate,slip)
                if min(current,future)>=.08:guard=.35
        limits={'trajectory':reference_speed,'lidar':scan_cap,'tracking':guard,'cap':self.max_command}
        feedback=getattr(self.route,'last_feedback',{})
        if self.stability_guard and not self.acquiring:
            # Brake on dynamic tracking error before large geometric deviation.
            # Compare against planned yaw/slip; a tight planned bend alone is OK.
            unstable=(abs(feedback.get('yaw_rate_error',0.))>.8
                      or abs(feedback.get('slip_error',0.))>.06
                      or abs(feedback.get('heading_error',0.))>.12)
            self.stability_hold=.20 if unstable and state[3]>3. else max(0.,self.stability_hold-dt)
            if self.stability_hold>0.:
                # Moderate 2 m/s^2 physical braking, not a zero-speed jump.
                limits['stability']=max(0.,feedback.get('cog_speed',state[3])-2./19.02)
        active=min(limits,key=limits.get);speed=limits[active]
        self.steer+=float(np.clip(steer-self.steer,-self.steering_slew*dt,self.steering_slew*dt))
        self.steer=float(np.clip(self.steer,-MAX_STEER,MAX_STEER))
        # Speed is an inverse-actuator setpoint, NOT a commanded physical jump.
        # The reference tracker bounds requested acceleration to +/-8 m/s^2;
        # the unmodified native actuator applies its own physical constraints.
        if not np.isfinite([self.steer,speed,error,station]).all():
            raise ValueError('Nonfinite trajectory command')
        return dict(steer=self.steer,speed=max(0.,float(speed)),error=error,station=station,
                    reference_speed=float(target[3]),scan_limit=scan_cap,tracking_limit=guard,
                    active=active,reason=(scan_reason if active=='lidar' else 'dynamic stability braking' if active=='stability' else reason),capture=self.acquiring,**feedback,stability_hold=self.stability_hold)
