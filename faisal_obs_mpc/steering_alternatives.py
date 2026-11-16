"""Alternative tracking laws; common speed controller and protections stay outside.

ShootingMPC optimizes a finite sequence of steering commands by deterministic
cross-entropy shooting. Rollouts include nonlinear planar motion, dynamic tire
states, steering rate/servo limits,10ms rollout command delay and static-map footprint
cost. This is sampling MPC, not a claim of a globally optimal solution.
"""
import math
import time
import numpy as np
from .map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE,MAX_STEER

def wrap(a):return np.arctan2(np.sin(a),np.cos(a))

def preview_steer(route,state,slip,yaw_rate,lookup,preview=.08,mode='preview'):
 x,y,yaw,v=state;s,_=route.project(np.array([x,y]));h=.02
 if abs(yaw_rate)>1e-5:
  x+=v/yaw_rate*(math.sin(yaw+slip+yaw_rate*h)-math.sin(yaw+slip))
  y+=v/yaw_rate*(math.cos(yaw+slip)-math.cos(yaw+slip+yaw_rate*h))
 else:x+=v*h*math.cos(yaw+slip);y+=v*h*math.sin(yaw+slip)
 yaw+=yaw_rate*h
 s,_=route.project(np.array([x,y]));look=float(np.clip(.25+preview*v,.35,.95))
 if mode=='stanley':
  a,b,c=route.at(s-.12),route.at(s),route.at(s+.12);u=b-a;w=c-b
  k=2*(u[0]*w[1]-u[1]*w[0])/max(np.linalg.norm(u)*np.linalg.norm(w)*np.linalg.norm(c-a),1e-9)
  heading=math.atan2(c[1]-a[1],c[0]-a[0]);eh=float(wrap(yaw+slip-heading))
  ey=-math.sin(heading)*(x-b[0])+math.cos(heading)*(y-b[1])
  return float(np.clip(lookup.command(v,k)-.7*eh-math.atan2(1.5*ey,v+.5),-MAX_STEER,MAX_STEER))
 target=route.at(s+look);dx,dy=target-np.array([x,y]);k=2*(-math.sin(yaw+slip)*dx+math.cos(yaw+slip)*dy)/max(dx*dx+dy*dy,.04)
 return lookup.command(v,k)

def tire_step(v,a,h=.02):
 """Exact ZOH2x2 yaw/slip discretization at fixed speed and acceleration."""
 v=max(.5,float(v));front=9.81*LR-a*.074;rear=9.81*LF+a*.074
 yg=MU*MASS/(INERTIA*WHEELBASE);sg=MU/(v*WHEELBASE)
 aa=-yg*(LF*LF*CSF*front+LR*LR*CSR*rear)/v;bb=yg*(LR*CSR*rear-LF*CSF*front)
 cc=sg*(CSR*rear*LR-CSF*front*LF)/v-1;dd=-sg*(CSR*rear+CSF*front)
 b=np.array([yg*LF*CSF*front,sg*CSF*front]);tr=.5*(aa+dd);disc=.25*(aa-dd)**2+bb*cc
 if disc>=0:
  w=math.sqrt(disc);ch=math.cosh(w*h);sh=math.sinh(w*h)/w if w>1e-8 else h
 else:
  w=math.sqrt(-disc);ch=math.cos(w*h);sh=math.sin(w*h)/w
 A=np.array([[aa,bb],[cc,dd]]);Ad=math.exp(tr*h)*(ch*np.eye(2)+sh*(A-tr*np.eye(2)))
 Bd=np.linalg.solve(A,(Ad-np.eye(2))@b)
 return Ad,Bd

class ShootingMPC:
 def __init__(self,route,clearance,samples=32,horizon=8):
  if clearance is None:raise ValueError('MPC requires the verified map field')
  if samples<16 or horizon<4:raise ValueError('Insufficient shooting horizon')
  self.route=route;self.clearance=clearance;self.samples=samples;self.horizon=horizon
  self.rng=np.random.default_rng(1701);self.warm=None
  self.offsets=np.array([(xx,yy) for xx in [-.12,.025,.17,.315,.46] for yy in [-.155,-.0775,0.,.0775,.155]])
  self.last_cost=0.;self.last_margin=0.
  from .mpc_kernel import evaluate_rollouts
  self.kernel=evaluate_rollouts
  self.warmed=False
  # Compile before subscriptions/timer/any nonzero drive command can exist.
  dummy=np.zeros((self.horizon,4,7));dummy[:,:,0]=1.;dummy[:,:,3]=1.
  self.kernel(np.zeros((1,self.horizon)),np.zeros(6),0.,dummy,np.zeros((self.horizon,5)),np.zeros(self.horizon),self.offsets,self.clearance.field,self.clearance.origin,self.clearance.resolution)
  from .mpc_kernel import prepare_rollout,optimize_shooting
  models,targets,nominal=prepare_rollout(0.,1.,1.,1.,self.horizon,self.route.cumulative,self.route.points,self.route.periodic_refs,self.route.periodic_inputs,np.array([.45,16.]),np.array([0.,.4189]),np.array([[0.,10.],[0.,100.]]))
  optimize_shooting(np.zeros((2,self.samples,self.horizon)),np.zeros(6),0.,models,targets,nominal,nominal.copy(),0.,.02,self.offsets,self.clearance.field,self.clearance.origin,self.clearance.resolution)
 def command(self,state,slip,yaw_rate,observer,lookup,speed_factor,dt,previous_speed,feedback_seed=None):
  start=time.perf_counter()
  from .mpc_kernel import prepare_rollout,optimize_shooting
  x,y,yaw,vrear=state;station,_=self.route.project(np.array([x,y]))
  vx=vrear*math.cos(slip);vy=vrear*math.sin(slip)+LR*yaw_rate
  v=math.hypot(vx,vy);beta=math.atan2(vy,vx) if v>.5 else 0.
  models,targets,nominal=prepare_rollout(station,v,previous_speed,speed_factor,self.horizon,self.route.cumulative,self.route.points,self.route.periodic_refs,self.route.periodic_inputs,lookup.speeds,lookup.steering,lookup.accel)
  warm=nominal.copy() if self.warm is None else .5*self.warm+.5*np.r_[self.warm[1:],self.warm[-1]]
  initial=np.array([x+LR*math.cos(yaw),y+LR*math.sin(yaw),yaw,yaw_rate,beta,observer.delta])
  noises=self.rng.normal(size=(2,self.samples,self.horizon))
  best,cost,margin=optimize_shooting(noises,initial,float(observer.previous),models,targets,nominal,warm,float(nominal[0] if feedback_seed is None else feedback_seed),dt,self.offsets,self.clearance.field,self.clearance.origin,self.clearance.resolution)
  self.warm=best;self.last_cost=float(cost);self.last_margin=float(margin);self.warmed=True;self.last_runtime_ms=1000*(time.perf_counter()-start)
  return float(best[0]),float(nominal[0])

def residual_l1(route,state,slip,yaw_rate,lookup,feedback,prediction=.04):
 """Dynamic trajectory feedforward plus geometric velocity-course error only.

Subtracting nominal preview curvature avoids counting the planned bend twice.
"""
 x,y,yaw,v=state;heading=yaw+slip;turn=yaw_rate*prediction
 if abs(yaw_rate)>1e-5:
  x+=v/yaw_rate*(math.sin(heading+turn)-math.sin(heading))
  y+=v/yaw_rate*(math.cos(heading)-math.cos(heading+turn))
 else:x+=v*prediction*math.cos(heading);y+=v*prediction*math.sin(heading)
 heading+=turn;s,_=route.project(np.array([x,y]));center=route.at(s)
 tangent=route.at(s+.04)-route.at(s-.04);reference_heading=math.atan2(tangent[1],tangent[0])
 look=float(np.clip(.35+.025*v,.40,.65));target=route.at(s+look)
 d=target-np.array([x,y]);dr=target-center
 actual=2*(-math.sin(heading)*d[0]+math.cos(heading)*d[1])/max(float(d@d),.04)
 nominal=2*(-math.sin(reference_heading)*dr[0]+math.cos(reference_heading)*dr[1])/max(float(dr@dr),.04)
 correction=lookup.command(v,actual)-lookup.command(v,nominal)
 ff=feedback['feedforward']+feedback['steer_rate_reference']/38.195
 return float(np.clip(ff+np.clip(correction,-.15,.15),-MAX_STEER,MAX_STEER))
