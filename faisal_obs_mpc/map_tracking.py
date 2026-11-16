"""MAP-inspired rear-axle L1 guidance with a simulator-specific steering table.

Independent implementation of the acceleration-guidance / steady-state lookup
idea described in https://f1tenth.github.io/publications/Pursuit_Controller.pdf.
This is not ForzaETH's implementation or its hardware Pacejka calibration.
The model here is the committee-pinned F1TENTH linear-tire ST model.
"""
import math
import numpy as np

LF, LR = .15875, .17145
WHEELBASE = LF + LR
MU, CSF, CSR, MASS, INERTIA = 1.0489, 4.718, 5.4562, 3.74, .04712
MAX_STEER = .4189
MAX_SPEED_CAP = 10.0
LOOKUP_MAX_SPEED = 16.0  # Margin above requested cap; no extrapolation.


def steady_response(cog_speed, steering):
    """Return (yaw rate, CoG slip) at zero longitudinal acceleration.

    Solve r_dot=beta_dot=0 for the pinned ST differential equations.  The
    solve is linear in r and beta at fixed speed; no integration timeout or
    experimentally fitted hardware table is involved.
    """
    v = np.asarray(cog_speed, dtype=float)
    glr, glf = 9.81*LR, 9.81*LF
    yaw_gain = MU*MASS/(INERTIA*WHEELBASE)
    slip_gain = MU/(v*WHEELBASE)
    a11 = -yaw_gain*(LF*LF*CSF*glr+LR*LR*CSR*glf)/v
    a12 = yaw_gain*(LR*CSR*glf-LF*CSF*glr)
    a21 = slip_gain*(CSR*glf*LR-CSF*glr*LF)/v-1
    a22 = -slip_gain*(CSR*glf+CSF*glr)
    b1 = yaw_gain*LF*CSF*glr
    b2 = slip_gain*CSF*glr
    det = a11*a22-a12*a21
    r = (-b1*a22+a12*b2)*steering/det
    beta = (-a11*b2+a21*b1)*steering/det
    return r, beta


class SteeringLookup:
    """Invert rear-axle steady acceleration at the measured rear-axle speed.

    A rear-referenced table matches the route and published pose.  CoG speed
    is iterated to obtain the requested rear speed. Runtime table construction
    is deterministic, vectorized, and requires only NumPy.
    """
    def __init__(self):
        self.speeds = np.linspace(.45, LOOKUP_MAX_SPEED, 1556)
        self.steering = np.linspace(0., MAX_STEER, 301)
        target = self.speeds[:, None]
        delta = self.steering[None, :]
        cog = np.broadcast_to(target, (len(self.speeds),len(self.steering))).copy()
        for _ in range(100):
            r, beta = steady_response(cog, delta)
            rear = np.hypot(cog*np.cos(beta), cog*np.sin(beta)-LR*r)
            cog *= target/rear
        r, beta = steady_response(cog, delta)
        rear = np.hypot(cog*np.cos(beta), cog*np.sin(beta)-LR*r)
        if np.max(np.abs(rear-target)) > 1e-7:
            raise ValueError('Steering lookup rear-speed solve did not converge')
        self.accel = rear*r
        if not np.isfinite(self.accel).all() or np.any(np.diff(self.accel,axis=1)<=0):
            raise ValueError('Steering lookup is not finite and monotonic')

    def command(self, speed, curvature):
        if not np.isfinite([speed,curvature]).all() or speed < 0 or speed > LOOKUP_MAX_SPEED:
            raise ValueError('Outside calibrated steering-table speed range')
        if speed < .5:
            return float(np.clip(math.atan(WHEELBASE*curvature),-MAX_STEER,MAX_STEER))
        index = min(int(np.searchsorted(self.speeds,speed)),len(self.speeds)-1)
        lo = max(index-1,0)
        t = (speed-self.speeds[lo])/(self.speeds[index]-self.speeds[lo]) if index != lo else 0.
        curve = (1-t)*self.accel[lo]+t*self.accel[index]
        delta = np.interp(abs(curvature)*speed*speed,curve,self.steering)
        return math.copysign(float(delta),curvature)


def map_guidance(route, x, y, yaw, speed, lookup, rear_slip=0., lateral_accel=.6,
                 lookahead=.40, yaw_rate=0., prediction_time=0.):
    if not np.isfinite([x,y,yaw,speed,rear_slip,yaw_rate,prediction_time,lookahead]).all():
        raise ValueError('Nonfinite MAP state')
    if not 0 <= prediction_time <= .12 or not .3 <= lookahead <= 1.2:
        raise ValueError('Prediction or preview outside supported bounds')
    progress,error = route.project(np.array([x,y]))
    actual_progress=progress
    # Constant-twist prediction compensates a bounded steering-response delay.
    # Return actual progress/error for braking and LiDAR, not predicted ones.
    if prediction_time:
        theta=yaw+rear_slip
        turn=yaw_rate*prediction_time
        if abs(yaw_rate)>1e-5:
            x+=speed/yaw_rate*(math.sin(theta+turn)-math.sin(theta))
            y+=speed/yaw_rate*(math.cos(theta)-math.cos(theta+turn))
        else:
            x+=speed*prediction_time*math.cos(theta)
            y+=speed*prediction_time*math.sin(theta)
        yaw+=turn
        progress,_=route.project(np.array([x,y]))
    # Retain the proven short preview: long lookahead cuts the obstacle slalom.
    target = route.at(progress+lookahead)
    dx,dy = target-np.array([x,y])
    if math.cos(yaw)*dx+math.sin(yaw)*dy <= .05:
        return 0.,0.,error,actual_progress,'MAP target behind car: reset heading'
    heading = yaw+(rear_slip if speed >= .5 else 0.)
    side = -math.sin(heading)*dx+math.cos(heading)*dy
    curvature = 2*side/max(dx*dx+dy*dy,.05)
    steer = lookup.command(speed,curvature)
    limit = math.sqrt(lateral_accel/max(abs(curvature),.05))
    if error > .55:
        return 0.,0.,error,actual_progress,'too far from planned route'
    return steer,limit,error,actual_progress,'MAP tracking planned obstacle route'


def tracking_speed_limit(route, progress, state, max_speed, strict=False, capture=False, clearance_margin=-1.):
    """Reduce speed as cross-track / heading errors consume corridor margin.

    This is a feedback governor, not a clearance or collision guarantee.
    """
    x,y,yaw,speed=state
    xy=route.at(progress)
    tangent=route.at(progress+.04)-xy
    heading=math.atan2(tangent[1],tangent[0])
    angle=abs(math.atan2(math.sin(yaw-heading),math.cos(yaw-heading)))
    error=math.hypot(x-xy[0],y-xy[1])
    if error>.25 or angle>1.:
        # One-time acquisition in a verified wide corridor. Normal tracking
        # keeps the original hard stop. No capture without a map margin.
        if capture and error<=.4 and angle<.35 and clearance_margin>=.08:
            return min(max_speed,.35)
        return 0.
    if strict:
        position_scale=float(np.clip((.065-error)/.05,0.,1.))
        heading_scale=float(np.clip((.22-angle)/.18,0.,1.))
        recovery_cap=.30
    else:
        position_scale=float(np.clip((.09-error)/.06,0.,1.))
        heading_scale=float(np.clip((.30-angle)/.22,0.,1.))
        recovery_cap=.45
    return min(max_speed,recovery_cap+(max_speed-recovery_cap)*min(position_scale,heading_scale))
