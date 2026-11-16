"""Compiled rollout kernel for steering-only nonlinear shooting MPC."""
import math
import numpy as np
from numba import njit

@njit(cache=True)
def evaluate_rollouts(U,initial,old,models,targets,nominal,offsets,field,origin,resolution):
 n,H=U.shape;costs=np.zeros(n);margins=np.full(n,1e6)
 for i in range(n):
  X,Y,psi,r,b,delta=initial
  previous=old;cost=0.
  for j in range(H):
   for sub in range(4):
    command=previous if sub==0 else U[i,j]
    diff=command-delta;threshold=3.2/38.195;sign=1. if diff>=0 else -1.
    tsat=max(0.,(abs(diff)-threshold)/3.2)
    if tsat>=.01:dn=delta+sign*.032
    else:dn=command-sign*min(abs(diff),threshold)*math.exp(-38.195*max(0.,.01-tsat))
    model=models[j,sub];dm=.5*(delta+dn)
    rn=model[0]*r+model[1]*b+model[4]*dm;bn=model[2]*r+model[3]*b+model[5]*dm
    pm=psi+.0025*(r+rn);bm=.5*(b+bn)
    X+=.01*model[6]*math.cos(pm+bm);Y+=.01*model[6]*math.sin(pm+bm)
    psi+=.005*(r+rn);r=rn;b=bn;delta=dn
    margin=footprint_margin(X,Y,psi,offsets,field,origin,resolution)
    margins[i]=min(margins[i],margin)
    cost+=1000*min(margin-.06,0.)**2
    if margin<.025:cost+=1e6
   c=math.cos(psi);s=math.sin(psi);rearx=X-.17145*c;reary=Y-.17145*s
   ep=math.atan2(math.sin(psi-targets[j,2]),math.cos(psi-targets[j,2]))
   eb=math.atan2(math.sin(b-targets[j,4]),math.cos(b-targets[j,4]))
   terminal=3. if j==H-1 else 1.
   cost+=terminal*(80*((rearx-targets[j,0])**2+(reary-targets[j,1])**2)+4*ep*ep+.04*(r-targets[j,3])**2+.2*eb*eb)
   cost+=.04*(U[i,j]-previous)**2+.005*(U[i,j]-nominal[j])**2

   previous=U[i,j]
  costs[i]=cost
 return costs,margins

@njit(cache=True)
def route_point(s,cumulative,points):
 s=s%cumulative[-1];i=min(len(points)-1,np.searchsorted(cumulative,s,side='right')-1)
 t=(s-cumulative[i])/(cumulative[i+1]-cumulative[i]);j=(i+1)%len(points)
 return points[i,0]+t*(points[j,0]-points[i,0]),points[i,1]+t*(points[j,1]-points[i,1])

@njit(cache=True)
def reference_at(s,cumulative,references):
 s=s%cumulative[-1];i=min(references.shape[1]-2,np.searchsorted(cumulative,s,side='right')-1)
 t=(s-cumulative[i])/(cumulative[i+1]-cumulative[i]);return references[:,i]*(1.-t)+references[:,i+1]*t

@njit(cache=True)
def lookup_steer(v,k,speeds,steering,accel):
 if v<.5:return min(.4189,max(-.4189,math.atan(.3302*k)))
 index=min(len(speeds)-1,np.searchsorted(speeds,v));lo=max(0,index-1)
 t=(v-speeds[lo])/(speeds[index]-speeds[lo]) if index!=lo else 0.
 target=abs(k)*v*v;l=0;r=len(steering)-1
 while l<r:
  mid=(l+r)//2;value=(1.-t)*accel[lo,mid]+t*accel[index,mid]
  if value<target:l=mid+1
  else:r=mid
 j=l
 if j==0:answer=steering[0]
 else:
  low=(1.-t)*accel[lo,j-1]+t*accel[index,j-1];high=(1.-t)*accel[lo,j]+t*accel[index,j]
  answer=steering[j-1]+min(1.,max(0.,(target-low)/(high-low)))*(steering[j]-steering[j-1])
 return answer if k>=0 else -answer

@njit(cache=True)
def make_tire_model(v,a,h=.01):
 v=max(.5,v);LF=.15875;LR=.17145;MU=1.0489;CSF=4.718;CSR=5.4562
 front=9.81*LR-a*.074;rear=9.81*LF+a*.074
 yg=MU*3.74/(.04712*.3302);sg=MU/(v*.3302)
 aa=-yg*(LF*LF*CSF*front+LR*LR*CSR*rear)/v;bb=yg*(LR*CSR*rear-LF*CSF*front)
 cc=sg*(CSR*rear*LR-CSF*front*LF)/v-1.;dd=-sg*(CSR*rear+CSF*front)
 b0=yg*LF*CSF*front;b1=sg*CSF*front;tr=.5*(aa+dd);disc=.25*(aa-dd)**2+bb*cc
 if disc>=0:
  w=math.sqrt(disc);ch=math.cosh(w*h);sh=math.sinh(w*h)/w if w>1e-8 else h
 else:
  w=math.sqrt(-disc);ch=math.cos(w*h);sh=math.sin(w*h)/w
 e=math.exp(tr*h);a00=e*(ch+sh*(aa-tr));a01=e*sh*bb;a10=e*sh*cc;a11=e*(ch+sh*(dd-tr))
 q0=(a00-1.)*b0+a01*b1;q1=a10*b0+(a11-1.)*b1;det=aa*dd-bb*cc
 return a00,a01,a10,a11,(dd*q0-bb*q1)/det,(aa*q1-cc*q0)/det

@njit(cache=True)
def prepare_rollout(station,v,previous_speed,speed_factor,horizon,cumulative,points,refs,inputs,speeds,steering,accel):
 models=np.empty((horizon,4,7));targets=np.empty((horizon,5));nominal=np.empty(horizon)
 last_speed=previous_speed
 for k in range(horizon):
  ref=reference_at(station,cumulative,refs);rates=reference_at(station,cumulative,inputs)
  request=min(8.,max(-8.,rates[0]*speed_factor**2+4.*(ref[3]*speed_factor-v)))
  kp=4.755 if request>=0 else 19.02;new_speed=max(0.,v+request/kp)
  for sub in range(4):
   command_speed=last_speed if sub==0 else new_speed
   kp=4.755 if command_speed>=v else 19.02;a=min(9.51,max(-9.51,kp*(command_speed-v)))
   if a>0:a=min(a,9.51*7.319/max(v,7.319))
   dv=a*.01*(1.-math.exp(-kp*.01))/(kp*.01);vn=max(.1,v+dv);vm=.5*(v+vn)
   model=make_tire_model(vm,dv/.01)
   for j in range(6):models[k,sub,j]=model[j]
   models[k,sub,6]=vm
   ratio=math.hypot(ref[3]*math.cos(ref[6]),ref[3]*math.sin(ref[6])-.17145*ref[5])/ref[3]
   station+=vm*ratio*.01;v=vn
  last_speed=new_speed;ref=reference_at(station,cumulative,refs);f=min(1.25,max(.1,v/max(ref[3],.1)))
  rear_v=math.hypot(ref[3]*math.cos(ref[6]),ref[3]*math.sin(ref[6])-.17145*ref[5])
  rb=math.atan2(ref[3]*math.sin(ref[6])-.17145*ref[5],ref[3]*math.cos(ref[6]))
  psi=ref[4]+(1.-f*f)*rb;rref=f*ref[5]
  bref=math.atan2(f*rear_v*math.sin(f*f*rb)+.17145*rref,f*rear_v*math.cos(f*f*rb))
  x,y=route_point(station,cumulative,points);targets[k]=np.array([x,y,psi,rref,bref])
  ax,ay=route_point(station-.1,cumulative,points);cx,cy=route_point(station+.1,cumulative,points)
  ux=x-ax;uy=y-ay;wx=cx-x;wy=cy-y
  curv=2.*(ux*wy-uy*wx)/max(math.hypot(ux,uy)*math.hypot(wx,wy)*math.hypot(cx-ax,cy-ay),1e-9)
  equilibrium=lookup_steer(rear_v,curv,speeds,steering,accel)
  at_speed=lookup_steer(max(.1,f*rear_v),curv,speeds,steering,accel)
  ahead=reference_at(station+.02*v,cumulative,refs);rates=reference_at(station+.02*v,cumulative,inputs)
  nominal[k]=min(.4189,max(-.4189,at_speed+f*f*(ahead[2]-equilibrium)+rates[1]/38.195))
 return models,targets,nominal

@njit(cache=True)
def constrain_controls(U,old,dt):
 n,H=U.shape
 for i in range(n):
  previous=old
  for j in range(H):
   step=3.*(dt if j==0 else .04)
   U[i,j]=min(.4189,max(-.4189,min(previous+step,max(previous-step,U[i,j]))));previous=U[i,j]
 return U

@njit(cache=True)
def optimize_shooting(noises,initial,old,models,targets,nominal,warm,feedback_seed,dt,offsets,field,origin,resolution):
 iters,n,H=noises.shape;mean=np.empty(H);std=np.full(H,.035);feedback_nominal=np.empty(H)
 for j in range(H):
  feedback_nominal[j]=nominal[j]+(feedback_seed-nominal[0])*math.exp(-j*.04/.16)
  mean[j]=.5*warm[j]+.5*feedback_nominal[j]
 fixed=np.empty((3,H));fixed[0]=nominal;fixed[1]=warm;fixed[2]=feedback_nominal;constrain_controls(fixed,old,dt)
 best=np.zeros(H);best_cost=1e100;best_margin=-1.;elite_count=max(4,n//5)
 for iteration in range(iters):
  noise=noises[iteration].copy()
  for i in range(n):
   for j in range(1,H):noise[i,j]=.75*noise[i,j-1]+.66*noise[i,j]
  U=np.empty((n,H))
  for i in range(n):
   for j in range(H):U[i,j]=mean[j]+noise[i,j]*std[j]
  constrain_controls(U,old,dt)
  U[0]=fixed[0];U[1]=fixed[1];U[2]=fixed[2]
  if iteration>0:U[3]=best
  costs,margins=evaluate_rollouts(U,initial,old,models,targets,nominal,offsets,field,origin,resolution)
  order=np.argsort(costs);i=order[0]
  if costs[i]<best_cost:best=U[i].copy();best_cost=costs[i];best_margin=margins[i]
  for j in range(H):
   total=0.
   for k in range(elite_count):total+=U[order[k],j]
   mean[j]=total/elite_count;variance=0.
   for k in range(elite_count):variance+=(U[order[k],j]-mean[j])**2
   std[j]=max(.006,math.sqrt(variance/elite_count))
 return best,best_cost,best_margin

@njit(cache=True)
def footprint_margin(X,Y,psi,offsets,field,origin,resolution):
 c=math.cos(psi);s=math.sin(psi);rearx=X-.17145*c;reary=Y-.17145*s;margin=1e6
 for o in range(len(offsets)):
  px=rearx+c*offsets[o,0]-s*offsets[o,1];py=reary+s*offsets[o,0]+c*offsets[o,1]
  ux=(px-origin[0])/resolution;uy=(py-origin[1])/resolution;ix=int(math.floor(ux));iy=int(math.floor(uy));value=-1.
  if ix>=0 and iy>=0 and ix+1<field.shape[1] and iy+1<field.shape[0]:
   fx=ux-ix;fy=uy-iy
   value=(1-fy)*((1-fx)*field[iy,ix]+fx*field[iy,ix+1])+fy*((1-fx)*field[iy+1,ix]+fx*field[iy+1,ix+1])
  margin=min(margin,value)
 return margin
