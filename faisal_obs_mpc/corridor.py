"""Precompute a width-dependent speed ceiling for released-map bottlenecks.

Measure both sides of each cross section, including the front of the car.
This distinguishes a narrow obstacle gap from a wide bend near one boundary.
Runtime LiDAR remains independent; this is not an online detour planner.
"""
import numpy as np


def corridor_widths(route,field):
    stations=route.cumulative[:-1]
    pos=route.at_many(stations)
    tangent=route.at_many(stations+.04)-route.at_many(stations-.04)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-9)
    normal=np.c_[-tangent[:,1],tangent[:,0]]
    distances=np.arange(0.,2.001,.025)
    widths=np.full(len(pos),4.)
    for front in [0.,.2,.4]:
        center=pos+front*tangent
        sides=[]
        for sign in [-1.,1.]:
            probes=center[:,None,:]+sign*distances[None,:,None]*normal[:,None,:]
            occupied=field.sample(probes.reshape(-1,2)).reshape(len(pos),-1)<=0.
            hit=occupied.any(axis=1)
            first=np.argmax(occupied,axis=1)
            sides.append(np.where(hit,np.maximum(0.,distances[first]-.025),2.))
        widths=np.minimum(widths,sides[0]+sides[1])
    return widths


def speed_caps(route,field,max_speed):
    widths=corridor_widths(route,field)
    return np.clip(2.2+5.5*(widths-.8),2.2,max_speed),widths


def constrain_profile(planner,caps,braking):
    """Reapply cyclic braking after adding bottleneck speed ceilings."""
    planner.speeds=np.minimum(planner.speeds,caps)
    for _ in range(3):
        for i in range(len(planner.speeds)-1,-1,-1):
            following=planner.speeds[(i+1)%len(planner.speeds)]
            planner.speeds[i]=min(planner.speeds[i],np.sqrt(following**2+2*braking*planner.route.lengths[i]))
