"""Actuator/delay augmented feedback; no measured steering angle is required."""
import math
import numpy as np
from .delay_gains import SPEEDS,GAINS
from .map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE

class DelayFeedback:
 def __init__(self,lag=.02,family=0):
  if lag not in (0.,.01,.02) or family not in range(5):raise ValueError('Unsupported augmented design')
  self.lag=lag;self.design=int(round(lag*100));self.family=family
  self.time=0.;self.delta=0.;self.history=[(-1.,0.)];self.previous=0.;self.previous_ff=0.;self.previous_measurement=None;self.interval=.02;self.start_delta=0.
 def predict(self,dt):
  if not math.isfinite(dt) or not 0<dt<=.05:raise ValueError('Invalid observer interval')
  self.interval=dt;self.start_delta=self.delta
  n=max(1,int(math.ceil(dt/.002)));h=dt/n
  for _ in range(n):
   query=self.time-self.lag;command=0.
   for t,u in reversed(self.history):
    if t<=query+1e-9:command=u;break
   self.delta+=float(np.clip(38.195*(command-self.delta),-3.2,3.2))*h
   self.time+=h
 def correct(self,feedback):
  measurement=np.array([feedback['cog_speed'],feedback['cog_beta'],feedback['measured_yaw_rate']])
  if self.previous_measurement is not None and min(measurement[0],self.previous_measurement[0])>1.:
   old=self.previous_measurement;v,beta,r=(measurement+old)*.5
   accel=float(np.clip((measurement[0]-old[0])/self.interval,-9.51,9.51))
   front=9.81*LR-accel*.074;rear=9.81*LF+accel*.074
   yg=MU*MASS/(INERTIA*WHEELBASE)
   a11=-yg*(LF*LF*CSF*front+LR*LR*CSR*rear)/v
   a12=yg*(LR*CSR*rear-LF*CSF*front);b=yg*LF*CSF*front
   average=((measurement[2]-old[2])/self.interval-a11*r-a12*beta)/b
   discrepancy=average-.5*(self.start_delta+self.delta)
   self.delta=float(np.clip(self.delta+.35*np.clip(discrepancy,-.12,.12),-.4189,.4189))
  self.previous_measurement=measurement
 def command(self,feedback):
  errors=np.array([feedback['cross_track'],feedback['heading_error'],feedback['yaw_rate_error'],feedback['slip_error'],self.delta-feedback['delta_reference'],self.previous-self.previous_ff])
  K=np.array([np.interp(max(.5,feedback['cog_speed']),SPEEDS,GAINS[self.design,self.family,:,i]) for i in range(6)])
  ff=feedback['feedforward']+feedback['steer_rate_reference']/38.195
  return float(np.clip(ff-K@errors,-.4189,.4189)),ff
 def commit(self,command,feedforward):
  self.previous=float(command);self.previous_ff=float(feedforward)
  self.history.append((self.time,float(command)));self.history=[p for p in self.history if p[0]>=self.time-.2]
