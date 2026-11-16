"""Comparable rear-reference tracking laws, with one common protection layer.

LQR uses the continuous kinematic error model ey_dot=v*eheading,
eheading_dot=v*(kappa-kappa_ref). Analytic CARE gain is
[sqrt(qy/R), sqrt(qheading/R+2*sqrt(qy/R))]. This is kinematic
LQR plus a dynamic steady steering lookup, not full dynamic NMPC/LQR.
"""
import math
import numpy as np
from .map_tracking import map_guidance, WHEELBASE, MAX_STEER

MODES=('map','pure_pursuit','stanley','lqr','hybrid')


def wrap(angle):
    return math.atan2(math.sin(angle),math.cos(angle))


def geometry(route, station):
    a,b,c=route.at(station-.2),route.at(station),route.at(station+.2)
    u,v=b-a,c-b
    curvature=2*(u[0]*v[1]-u[1]*v[0])/max(np.linalg.norm(u)*np.linalg.norm(v)*np.linalg.norm(c-a),1e-9)
    tangent=route.at(station+.04)-route.at(station-.04)
    return b,math.atan2(tangent[1],tangent[0]),float(curvature)


def command(mode,route,state,lookup,slip=0.,yaw_rate=0.,lateral_accel=3.2,
            lookahead=.45,prediction=.08,gain=1.,hybrid_weight=.5):
    if mode not in MODES:raise ValueError('Unknown steering controller')
    if mode=='map':
        return map_guidance(route,*state,lookup,slip,lateral_accel,lookahead,yaw_rate,prediction)
    x,y,yaw,speed=state
    if not np.isfinite([*state,slip,yaw_rate,gain,prediction,lookahead,hybrid_weight]).all():
        raise ValueError('Nonfinite steering state/configuration')
    if not .2 <= gain <= 2. or not 0 <= hybrid_weight <= 1. or not 0 <= prediction <= .12 or not .3 <= lookahead <= .55:
        raise ValueError('Unsupported steering settings')
    actual_s,error=route.project(np.array([x,y]))
    theta=yaw+slip
    turn=yaw_rate*prediction
    if abs(yaw_rate)>1e-5:
        x+=speed/yaw_rate*(math.sin(theta+turn)-math.sin(theta))
        y+=speed/yaw_rate*(math.cos(theta)-math.cos(theta+turn))
    else:
        x+=speed*prediction*math.cos(theta);y+=speed*prediction*math.sin(theta)
    yaw+=turn
    station,_=route.project(np.array([x,y]))
    xy,heading,reference=geometry(route,station)
    ey=-math.sin(heading)*(x-xy[0])+math.cos(heading)*(y-xy[1])
    eh=wrap(yaw+slip-heading)
    dx,dy=route.at(station+lookahead)-np.array([x,y])
    if math.cos(yaw)*dx+math.sin(yaw)*dy <= .05 or error>.55:
        return 0.,0.,error,actual_s,'invalid tracking geometry'
    map_k=2*(-math.sin(yaw+slip)*dx+math.cos(yaw+slip)*dy)/max(dx*dx+dy*dy,.05)
    if mode=='pure_pursuit':
        curvature=2*(-math.sin(yaw)*dx+math.cos(yaw)*dy)/max(dx*dx+dy*dy,.05)
        steer=math.atan(WHEELBASE*curvature)
    elif mode=='stanley':
        front_error=ey+WHEELBASE*math.sin(eh)
        steer=lookup.command(speed,reference)-eh-math.atan2(2.*gain*front_error,speed+.3)
        curvature=math.tan(steer)/WHEELBASE
    else:
        # Qy=4*gain^2, Qheading=.5, R=.05: exact continuous CARE.
        ky=math.sqrt(4.*gain*gain/.05)
        kh=math.sqrt(.5/.05+2*ky)
        curvature=reference-ky*ey-kh*eh
        if mode=='hybrid':curvature=hybrid_weight*curvature+(1-hybrid_weight)*map_k
        steer=lookup.command(speed,curvature)
    limit=math.sqrt(lateral_accel/max(abs(curvature),.05))
    return float(np.clip(steer,-MAX_STEER,MAX_STEER)),limit,error,actual_s,mode+' tracking'
