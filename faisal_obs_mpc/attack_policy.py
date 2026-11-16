"""One shared high-speed control step for native validation and ROS."""
import math
import numpy as np
from .trajectory import wrap
from .map_tracking import LR,MAX_STEER,map_guidance
from .tracking import route_lidar_speed_limit


class AttackPolicy:
    def __init__(self,route,lookup,family=0,lead=.01,speed_factor=1.,scaled=True,
                 max_command=12.,steering_slew=3.,clearance=None,predictive_lag=None,predictive_family=0,predictive_blend=False,steering_method='lqr',preview_time=.08,mpc_samples=32):
        if family not in range(4) or not 0<=lead<=.04 or not .75<=speed_factor<=1.:
            raise ValueError('Unsupported trajectory feedback configuration')
        if not 0<max_command<=18 or not 0<steering_slew<=3.:
            raise ValueError('Unsupported command limits')
        if steering_method not in ('lqr','preview','stanley','mpc','residual_l1'):raise ValueError('Unknown steering method')
        from .steering_alternatives import ShootingMPC
        self.steering_method=steering_method;self.preview_time=preview_time
        self.mpc=ShootingMPC(route,clearance,samples=mpc_samples) if steering_method=='mpc' else None
        self.previous_speed=0.
        from .delay_feedback import DelayFeedback
        self.predictive_blend=predictive_blend
        self.servo=DelayFeedback(.02,2) if steering_method=='mpc' else None if predictive_lag is None else DelayFeedback(predictive_lag,predictive_family)
        self.route=route;self.lookup=lookup;self.family=family;self.lead=lead
        self.speed_factor=speed_factor;self.scaled=scaled
        self.max_command=max_command;self.steering_slew=steering_slew
        self.acquiring=True;self.steer=0.;self.clearance=clearance

    def step(self,state,slip,yaw_rate,ranges,angle_min,angle_increment,range_max,dt=.02):
        if not np.isfinite([*state,slip,yaw_rate,dt]).all() or not 0<dt<=.05:
            raise ValueError('Invalid state or missed high-speed control deadline')
        if self.servo:self.servo.predict(dt)
        steer,reference_speed,error,station,reason=self.route.command(
            state,slip,yaw_rate,self.lookup,self.family,self.lead,self.speed_factor,self.scaled)
        if self.servo:self.servo.correct(self.route.last_feedback)
        servo_ff=steer
        if not self.acquiring and self.steering_method=='mpc':
            feedback_seed,_=self.servo.command(self.route.last_feedback)
            steer,servo_ff=self.mpc.command(state,slip,yaw_rate,self.servo,self.lookup,self.speed_factor,dt,self.previous_speed,feedback_seed)
            self.route.last_feedback.update(feedback=float(steer-servo_ff),estimated_steering=self.servo.delta,mpc_compute_ms=self.mpc.last_runtime_ms,mpc_cost=self.mpc.last_cost,mpc_model_margin=self.mpc.last_margin)
        elif not self.acquiring and self.steering_method=='residual_l1':
            from .steering_alternatives import residual_l1
            steer=residual_l1(self.route,state,slip,yaw_rate,self.lookup,self.route.last_feedback,self.preview_time)
        elif not self.acquiring and self.steering_method in ('preview','stanley'):
            from .steering_alternatives import preview_steer
            steer=preview_steer(self.route,state,slip,yaw_rate,self.lookup,self.preview_time,self.steering_method)
        elif self.servo and not self.acquiring:
            original_steer=steer
            steer,servo_ff=self.servo.command(self.route.last_feedback)
            if self.predictive_blend:
                weight=float(np.clip((state[3]-4.)/3.,0.,1.))
                steer=weight*steer+(1-weight)*original_steer
            self.route.last_feedback.update(feedback=float(steer-servo_ff),estimated_steering=self.servo.delta)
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
        if self.mpc and not self.acquiring and self.mpc.last_margin<.025:
            limits['mpc_clearance']=0.
        active=min(limits,key=limits.get);speed=limits[active]
        self.steer+=float(np.clip(steer-self.steer,-self.steering_slew*dt,self.steering_slew*dt))
        self.steer=float(np.clip(self.steer,-MAX_STEER,MAX_STEER))
        self.previous_speed=max(0.,float(speed))
        if self.servo:self.servo.commit(self.steer,self.steer if self.acquiring else servo_ff)
        # Speed is an inverse-actuator setpoint, NOT a commanded physical jump.
        # The reference tracker bounds requested acceleration to +/-8 m/s^2;
        # the unmodified native actuator applies its own physical constraints.
        if not np.isfinite([self.steer,speed,error,station]).all():
            raise ValueError('Nonfinite trajectory command')
        return dict(steer=self.steer,speed=max(0.,float(speed)),error=error,station=station,
                    reference_speed=float(target[3]),scan_limit=scan_cap,tracking_limit=guard,
                    active=active,reason=scan_reason if active=='lidar' else reason,capture=self.acquiring,**getattr(self.route,'last_feedback',{}))
