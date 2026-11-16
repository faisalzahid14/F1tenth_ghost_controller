"""Dynamic LQR with route feedforward, measured yaw rate and CoG slip."""
import math
import numpy as np
from .dynamic_gains import SPEEDS,GAINS
from .map_tracking import LR,MAX_STEER,steady_response,map_guidance

def wrap(x):return math.atan2(math.sin(x),math.cos(x))

def guidance(route,state,lookup,slip,yaw_rate,ay,family=1,lead=.06):
    x,y,yaw,v=state
    if v<.6:return map_guidance(route,*state,lookup,slip,ay,.45,yaw_rate,.08)
    station,error=route.project(np.array([x,y]))
    tangent=route.at(station+.04)-route.at(station-.04)
    heading=math.atan2(tangent[1],tangent[0]);p=route.at(station)
    ey=-math.sin(heading)*(x-p[0])+math.cos(heading)*(y-p[1])
    s=station+lead*v
    a,b,c=route.at(s-.2),route.at(s),route.at(s+.2)
    u,w=b-a,c-b
    curvature=2*(u[0]*w[1]-u[1]*w[0])/max(np.linalg.norm(u)*np.linalg.norm(w)*np.linalg.norm(c-a),1e-9)
    ff=lookup.command(v,curvature)
    cog=v
    for _ in range(8):
        r_ref,beta_ref=steady_response(cog,ff)
        computed=math.hypot(cog*math.cos(beta_ref),cog*math.sin(beta_ref)-LR*r_ref)
        cog*=v/max(computed,1e-6)
    r_ref,beta_ref=map(float,steady_response(cog,ff))
    rear_ref=math.atan2(cog*math.sin(beta_ref)-LR*r_ref,cog*math.cos(beta_ref))
    vx=v*math.cos(slip);vy=v*math.sin(slip)+LR*yaw_rate
    beta=math.atan2(vy,vx);cog_actual=math.hypot(vx,vy)
    K=np.array([np.interp(cog_actual,SPEEDS,GAINS[int(family),:,i]) for i in range(4)])
    errors=np.array([ey,wrap(yaw-heading+rear_ref),yaw_rate-r_ref,wrap(beta-beta_ref)])
    steer=float(np.clip(ff-K@errors,-MAX_STEER,MAX_STEER))
    if error>.55:return 0.,0.,error,station,'dynamic LQR off-route stop'
    return steer,math.sqrt(ay/max(abs(curvature),.05)),error,station,'dynamic LQR route tracking'
