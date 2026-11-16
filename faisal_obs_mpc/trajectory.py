"""Dynamically optimized reference plus yaw/slip LQR tracking."""
from pathlib import Path
import math
import numpy as np
from .tracking import ClosedRoute
from .map_tracking import LR,MAX_STEER,map_guidance
from .dynamic_gains import SPEEDS,GAINS

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

class Trajectory(ClosedRoute):
    def __init__(self,path):
        with np.load(path) as d:
            self.references=d['references'].copy()
            points=d['points'].copy()
            self.accel=d['accel'].copy();self.steer_rate=d['steer_rate'].copy()
            self.planned_time=float(d['planned_time'])
        n=len(points)
        if (points.shape!=(n,2) or self.references.shape!=(7,n) or n<100
                or self.accel.shape!=(n,) or self.steer_rate.shape!=(n,)
                or not all(np.isfinite(a).all() for a in [points,self.references,self.accel,self.steer_rate])
                or not 0<self.planned_time<60 or np.any(self.references[3]<=0)
                or np.max(np.abs(self.references[2]))>MAX_STEER+1e-6):
            raise ValueError('Invalid optimized trajectory')
        rear=self.references[:2].T-LR*np.c_[np.cos(self.references[4]),np.sin(self.references[4])]
        if not np.allclose(rear,points,atol=1e-8,rtol=0):
            raise ValueError('Trajectory rear/CoG coordinates disagree')
        super().__init__(points)
        # Correctly unwrap a full CCW circuit, including the finish-line seam.
        self.yaw_end=self.references[4,0]+2*math.pi
        self.periodic_refs=np.column_stack([self.references,self.references[:,0]])
        self.periodic_refs[4,-1]=self.yaw_end
        self.periodic_inputs=np.array([np.r_[row,row[0]] for row in [self.accel,self.steer_rate]])

    def sample(self,station):
        s=station%self.length
        values=[]
        for row in self.periodic_refs:
            values.append(float(np.interp(s,self.cumulative,row)))
        return np.asarray(values)

    def body_headings(self,stations):
        return np.interp(np.asarray(stations)%self.length,self.cumulative,
                         self.periodic_refs[4])

    def control_reference(self,station):
        s=station%self.length
        return np.array([np.interp(s,self.cumulative,row) for row in self.periodic_inputs])

    def command(self,state,slip,yaw_rate,lookup,family=1,lead=.035,speed_factor=1.,scaled=False):
        x,y,yaw,v=state;station,error=self.project(np.array([x,y]))
        ref=self.sample(station)
        # Feedback errors use the actual station; only feedforward is advanced.
        ff=self.sample(station+lead*v)
        ayaw=ref[4]
        ey=-math.sin(ayaw)*(x-self.at(station)[0])+math.cos(ayaw)*(y-self.at(station)[1])
        vx=v*math.cos(slip);vy=v*math.sin(slip)+LR*yaw_rate
        cog_speed=math.hypot(vx,vy);beta=math.atan2(vy,vx) if cog_speed>.5 else 0.
        K=np.array([np.interp(max(cog_speed,.5),SPEEDS,GAINS[family,:,i]) for i in range(4)])
        psi_ref,rate_ref,beta_ref=ref[4],ref[5],ref[6]
        feedforward=ff[2];delta_reference=ref[2]
        ratio=cog_speed/max(ref[3],.1)
        if scaled:
            f=float(np.clip(ratio,.1,1.25))
            rear_v=math.hypot(ref[3]*math.cos(ref[6]),ref[3]*math.sin(ref[6])-LR*ref[5])
            rear_beta=math.atan2(ref[3]*math.sin(ref[6])-LR*ref[5],ref[3]*math.cos(ref[6]))
            path_heading=ref[4]+rear_beta
            psi_ref=path_heading-f*f*rear_beta
            rate_ref=f*ref[5]
            beta_ref=math.atan2(f*rear_v*math.sin(f*f*rear_beta)+LR*rate_ref,f*rear_v*math.cos(f*f*rear_beta))
            a=self.at(station-.1);b=self.at(station);c=self.at(station+.1)
            u=b-a;w=c-b
            kappa=2*(u[0]*w[1]-u[1]*w[0])/max(np.linalg.norm(u)*np.linalg.norm(w)*np.linalg.norm(c-a),1e-9)
            nominal=lookup.command(rear_v,kappa)
            current=lookup.command(v,kappa)
            feedforward=current+f*f*(ff[2]-nominal)
            delta_reference=current+f*f*(ref[2]-nominal)
        errors=np.array([ey,wrap(yaw-psi_ref),yaw_rate-rate_ref,wrap(beta-beta_ref)])
        self.last_feedback=dict(cross_track=float(ey),heading_error=float(errors[1]),yaw_rate_error=float(errors[2]),slip_error=float(errors[3]),cog_speed=float(cog_speed),cog_beta=float(beta),measured_yaw_rate=float(yaw_rate),feedforward=float(feedforward),feedback=float(-K@errors))
        # Native steering-angle P controller gain is about 38.2 1/s.
        rates=self.control_reference(station+lead*v)
        self.last_feedback.update(delta_reference=float(delta_reference),steer_rate_reference=float(rates[1]))
        steer=float(np.clip(feedforward+rates[1]/38.195-K@errors,-MAX_STEER,MAX_STEER))
        ratio=cog_speed/max(ref[3],.1)
        alpha=float(np.clip((ratio-.65)/.25,0.,1.))
        if not scaled:
            geometric=map_guidance(self,*state,lookup,slip,8.,.45,yaw_rate,.04)[0]
            steer=alpha*steer+(1-alpha)*geometric
        desired_speed=ref[3]*speed_factor
        accel=rates[0]*speed_factor**2+4.*(desired_speed-cog_speed)
        accel=float(np.clip(accel,-8.,8.))
        # Pinned native forward speed regulator has different acceleration/brake gains.
        kp=4.755 if accel>=0 else 19.02
        speed_command=max(0.,cog_speed+accel/kp)
        return steer,speed_command,error,station,'optimized trajectory + dynamic LQR'
