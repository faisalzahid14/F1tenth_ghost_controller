"""Known-map footprint clearance for pace scheduling; NumPy-only runtime.

Live LiDAR remains independent and can always request a stop. This static map
estimate is not a detour planner or a proof of collision avoidance.
"""
import hashlib
import math
from pathlib import Path
import numpy as np


class KnownMapClearance:
    def __init__(self,path,route_path,map_path):
        with np.load(path,allow_pickle=False) as data:
            self.field=data['field'].copy()
            self.origin=data['origin'].copy()
            self.resolution=float(data['resolution'])
            route_hash=str(data['route_hash'])
            map_hash=str(data['map_hash'])
        if hashlib.sha256(Path(route_path).read_bytes()).hexdigest()!=route_hash:
            raise ValueError('Clearance field does not match route')
        if hashlib.sha256(Path(map_path).read_bytes()).hexdigest()!=map_hash:
            raise ValueError('Clearance field does not match installed map')
        if self.field.ndim!=2 or not np.isfinite(self.field).all() or self.resolution<=0:
            raise ValueError('Invalid clearance field')
        self.offsets=np.array([(x,y) for x in np.linspace(-.12,.46,13)
                              for y in np.linspace(-.155,.155,9)])

    def sample(self,points):
        uv=(np.asarray(points)-self.origin)/self.resolution
        ix=np.floor(uv[:,0]).astype(int);iy=np.floor(uv[:,1]).astype(int)
        valid=(ix>=0)&(iy>=0)&(ix+1<self.field.shape[1])&(iy+1<self.field.shape[0])
        result=np.full(len(uv),-1.,dtype=float)
        x=ix[valid];y=iy[valid];fx=uv[valid,0]-x;fy=uv[valid,1]-y
        result[valid]=(1-fy)*((1-fx)*self.field[y,x]+fx*self.field[y,x+1])+fy*((1-fx)*self.field[y+1,x]+fx*self.field[y+1,x+1])
        return result

    def swept_margin(self,state,yaw_rate=0.,slip=0.):
        if not np.isfinite([*state,yaw_rate,slip]).all():raise ValueError('Invalid clearance pose')
        x,y,yaw,speed=state
        times=np.array([0.,.06,.12])
        angles=yaw+yaw_rate*times
        theta=yaw+slip
        if abs(yaw_rate)>1e-5:
            xs=x+speed/yaw_rate*(np.sin(theta+yaw_rate*times)-math.sin(theta))
            ys=y+speed/yaw_rate*(math.cos(theta)-np.cos(theta+yaw_rate*times))
        else:
            xs=x+speed*times*math.cos(theta);ys=y+speed*times*math.sin(theta)
        c=np.cos(angles)[:,None];s=np.sin(angles)[:,None]
        gx=xs[:,None]+c*self.offsets[None,:,0]-s*self.offsets[None,:,1]
        gy=ys[:,None]+s*self.offsets[None,:,0]+c*self.offsets[None,:,1]
        margin=self.sample(np.c_[gx.ravel(),gy.ravel()]).reshape(3,-1).min(axis=1)
        # Reserve 2 cm for footprint/grid sampling and short-horizon approximation.
        return float(margin[0]-.02),float(np.min(margin)-.02)
