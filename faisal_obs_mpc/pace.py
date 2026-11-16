"""Feedback pace scheduling; changes speed limits, not the known-map route."""
import math
import numpy as np


class PaceSupervisor:
    def __init__(self,clearance=None):
        self.factor=1.
        self.hold=0.
        self.clearance=clearance
        self.last_margin=float('nan')
        self.clearance_allowed=False

    def update(self,route,state,dt,yaw_rate=0.,slip=0.):
        if not np.isfinite([*state,dt,yaw_rate,slip]).all() or dt<=0:
            raise ValueError("Nonfinite pace state or invalid time step")
        x,y,yaw,speed=state
        station,error=route.project(np.array([x,y]))
        delta=route.at(station+.04)-route.at(station-.04)
        heading=math.atan2(delta[1],delta[0])
        angle=abs(math.atan2(math.sin(yaw+slip-heading),math.cos(yaw+slip-heading)))
        # Rear velocity heading matches the route-following reference frame.
        # The body orientation still determines the actual footprint margin.
        # Project current heading disagreement over a short response horizon.
        # This is a risk indicator, not an obstacle-clearance estimate.
        risk=error+.12*speed*abs(math.sin(angle))
        self.clearance_allowed=False
        self.last_margin=float('nan')
        if self.clearance is not None and error<.04 and angle<.14:
            current,future=self.clearance.swept_margin(state,yaw_rate,slip)
            self.last_margin=min(current,future)
            self.clearance_allowed=current>=.10 and future>=.08
        self.hold=max(0.,self.hold-dt)
        if speed>.6:
            if (risk>.055 or angle>.14) and not self.clearance_allowed:
                self.factor=0.;self.hold=1.
            elif risk>.035 and not self.clearance_allowed:
                self.factor=max(0.,self.factor-1.5*dt)
            elif self.hold==0 and ((error<.02 and angle<.06) or self.clearance_allowed):
                self.factor=min(1.,self.factor+.20*dt)
        return self.factor


def effective_settings(factor,max_speed,lateral_accel,command_accel,braking):
    """Interpolate between requested and a bounded lower-pace fallback."""
    if not np.isfinite([factor,max_speed,lateral_accel,command_accel,braking]).all():
        raise ValueError('Nonfinite pace configuration')
    f=float(np.clip(factor,0.,1.))
    def blend(target,fallback):return min(target,fallback)+f*(target-min(target,fallback))
    return dict(max_speed=blend(max_speed,3.5),lateral_accel=blend(lateral_accel,1.6),
                command_accel=blend(command_accel,1.),braking=blend(braking,.8))


def blended_profile(factor,fast,safe):
    # Squared-speed interpolation preserves the backward-braking inequality
    # for the correspondingly interpolated deceleration at fixed factor.
    return math.sqrt(float(np.clip(factor,0.,1.))*fast*fast+
                     (1-float(np.clip(factor,0.,1.)))*safe*safe)
