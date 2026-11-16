"""Offline minimum-time closed orbit, pinned ST model and map footprint.

Two-stage Radau collocation is used for stiff yaw/slip dynamics. Official
simulation and scoring remain unchanged; every result still needs native tests.
"""
from pathlib import Path
import argparse,sys,time,json
import numpy as np
import casadi as ca
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parent))
from faisal_obs_mpc.tracking import ClosedRoute,CurvatureSpeedPlanner
from faisal_obs_mpc.map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE,SteeringLookup,steady_response
parser=argparse.ArgumentParser();parser.add_argument('--nodes',type=int,default=260)
parser.add_argument('--acceleration-budget',type=float,default=10.0845);parser.add_argument('--max-speed',type=float,default=10.);parser.add_argument('--margin',type=float,default=.04)
parser.add_argument('--output',default='dynamic_plan');parser.add_argument('--dual-heading',action='store_true');parser.add_argument('--warm-start');parser.add_argument('--adaptive-margin',action='store_true');args=parser.parse_args()
root=r.parent;route=ClosedRoute(np.loadtxt(root/'routes/levine_obs_route.csv',delimiter=','))
N=args.nodes;stations=np.linspace(0,route.length,N,endpoint=False);ref=route.at_many(stations)
tangent=route.at_many(stations+.04)-route.at_many(stations-.04);tangent/=np.linalg.norm(tangent,axis=1)[:,None]
normal=np.c_[-tangent[:,1],tangent[:,0]];theta=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
with np.load(root/'data/levine_obs_clearance.npz') as data:
 field=data['field'].astype(float);origin=data['origin'];res=float(data['resolution'])
ny,nx=field.shape
sdf=ca.interpolant('map_clearance','linear',[origin[0]+res*np.arange(nx),origin[1]+res*np.arange(ny)],field.ravel())
def dynamics(x,u):
 px,py,delta,v,yaw,yawrate,beta=[x[i] for i in range(7)]
 a,steerrate=u[0],u[1];front=9.81*LR-a*.074;rear=9.81*LF+a*.074
 gain=MU*MASS/(INERTIA*WHEELBASE);sg=MU/(v*WHEELBASE)
 rdot=gain*(-(LF*LF*CSF*front+LR*LR*CSR*rear)/v*yawrate+(LR*CSR*rear-LF*CSF*front)*beta+LF*CSF*front*delta)
 bdot=(sg*(CSR*rear*LR-CSF*front*LF)/v-1)*yawrate-sg*(CSR*rear+CSF*front)*beta+sg*CSF*front*delta
 return ca.vertcat(v*ca.cos(yaw+beta),v*ca.sin(yaw+beta),steerrate,a,yawrate,rdot,bdot)
margins=np.full(N,args.margin)
if args.adaptive_margin:
 from faisal_obs_mpc.clearance import KnownMapClearance
 metric=KnownMapClearance(root/'data/levine_obs_clearance.npz',root/'routes/levine_obs_route.csv',root/'validation/levine_obs.png')
 with np.load(args.warm_start) as warm:
  old=warm['states'][:,:-1]
 offsets_est=np.array([(xx,yy) for xx in [-.12,.025,.17,.315,.46] for yy in [-.155,0.,.155]])
 for j,z in enumerate(old.T):
  yy=z[4];cc,ss=np.cos(yy),np.sin(yy);rearpos=z[:2]-LR*np.array([cc,ss])
  footprint_pts=rearpos+offsets_est@np.array([[cc,ss],[-ss,cc]])
  local_best=max(metric.sample(footprint_pts+shift*np.array([-ss,cc])).min() for shift in np.linspace(-.2,.2,41))
  margins[j]=min(args.margin,max(.06,local_best-.02))
 print('Adaptive margins',float(margins.min()),float(margins.max()),flush=True)
op=ca.Opti();X=op.variable(7,N+1);Z=op.variable(7,N);U=op.variable(2,N);dt=op.variable(1,N)
op.subject_to(op.bounded(.008,dt,.30));op.subject_to(op.bounded(-8.,U[0,:],8.));op.subject_to(op.bounded(-2.5,U[1,:],2.5))
for states in [X,Z]:
 op.subject_to(op.bounded(-.4189,states[2,:],.4189));op.subject_to(op.bounded(1.2,states[3,:],args.max_speed))
 op.subject_to(op.bounded(-5.,states[5,:],5.));op.subject_to(op.bounded(-.5,states[6,:],.5))
offsets=[(xx,yy) for xx in [-.12,.025,.17,.315,.46] for yy in [-.155,0.,.155]]
def footprint(states,margin):
 yaw=states[4];rearpos=states[:2]-LR*ca.vertcat(ca.cos(yaw),ca.sin(yaw))
 angles=[yaw]
 if args.dual_heading:
  rear_slip=ca.atan2(states[3]*ca.sin(states[6])-LR*states[5],states[3]*ca.cos(states[6]))
  angles += [yaw+rear_slip]
 for angle in angles:
  for ox,oy in offsets:
   point=rearpos+ca.vertcat(ca.cos(angle)*ox-ca.sin(angle)*oy,ca.sin(angle)*ox+ca.cos(angle)*oy)
   op.subject_to(sdf(point)>=margin)
for i in range(N):
 # Radau IIA: stage at 1/3 and endpoint, coefficients of the Lagrange basis.
 op.subject_to(dt[i]*dynamics(Z[:,i],U[:,i])==-2.*X[:,i]+1.5*Z[:,i]+.5*X[:,i+1])
 op.subject_to(dt[i]*dynamics(X[:,i+1],U[:,i])==2.*X[:,i]-4.5*Z[:,i]+2.5*X[:,i+1])
 rear=X[:2,i]-LR*ca.vertcat(ca.cos(X[4,i]),ca.sin(X[4,i]))
 diff=rear-ref[i]
 op.subject_to(ca.dot(tangent[i],diff)==0.)
 op.subject_to(op.bounded(-.4,ca.dot(normal[i],diff),.4))
 op.subject_to(op.bounded(theta[i]-.7,X[4,i],theta[i]+.7))
 # A physical acceleration budget, rather than exploiting unsaturated tires.
 op.subject_to(U[0,i]**2+(X[3,i]*X[5,i])**2 <= args.acceleration_budget**2)
 footprint(X[:,i],margins[i]);footprint(Z[:,i],margins[i])
op.subject_to(X[[0,1,2,3,5,6],-1]==X[[0,1,2,3,5,6],0])
op.subject_to(X[4,-1]==X[4,0]+2*np.pi)
op.minimize(ca.sum2(dt)+.0005*ca.sum2(U[0,:]**2*dt)+.002*ca.sum2(U[1,:]**2*dt))
# Conservative feasible-shape warm start.
planner=CurvatureSpeedPlanner(route,min(args.max_speed,6.),3.,4.)
v=np.interp(stations,route.cumulative,np.r_[planner.speeds,planner.speeds[0]])
v=np.maximum(v,1.2);lookup=SteeringLookup()
curv=np.interp(stations,route.cumulative,np.r_[planner.curvature,planner.curvature[0]])
before=route.at_many(stations-.2);after=route.at_many(stations+.2)
signed=np.sign(tangent[:,0]*(after[:,1]-before[:,1])-tangent[:,1]*(after[:,0]-before[:,0]))
# Recover curvature sign using neighboring tangents.
ta=route.at_many(stations)-before;tb=after-route.at_many(stations)
signed=np.sign(ta[:,0]*tb[:,1]-ta[:,1]*tb[:,0])
delta=np.array([lookup.command(vv,kk*sgn) for vv,kk,sgn in zip(v,curv,signed)])
cog=v.copy()
for _ in range(15):
 rr,bb=steady_response(cog,delta);rear=np.hypot(cog*np.cos(bb),cog*np.sin(bb)-LR*rr);cog*=v/rear
rr,bb=steady_response(cog,delta);slip=np.arctan2(cog*np.sin(bb)-LR*rr,cog*np.cos(bb));yaw=theta-slip
initial=np.vstack([ref[:,0]+LR*np.cos(yaw),ref[:,1]+LR*np.sin(yaw),delta,cog,yaw,rr,bb])
last=initial[:,0].copy();last[4]+=2*np.pi
initial=np.column_stack([initial,last]);times=route.length/N/(.5*(v+np.roll(v,-1)))
op.set_initial(X,initial);op.set_initial(Z,initial[:,:-1]*2/3+initial[:,1:]/3)
op.set_initial(dt,times[None,:]);op.set_initial(U,np.vstack([np.clip(np.diff(initial[3])/times,-7,7),np.clip(np.diff(initial[2])/times,-2.5,2.5)]))
if args.warm_start:
 with np.load(args.warm_start) as warm:
  if warm['states'].shape!=(7,N+1):raise ValueError('Warm-start node count differs')
  op.set_initial(X,warm['states']);op.set_initial(Z,warm['stages']);op.set_initial(U,warm['controls']);op.set_initial(dt,warm['dt'][None,:])
op.solver('ipopt',{'expand':False},{'max_iter':1200,'tol':1e-5,'acceptable_tol':1e-3,'print_level':5,'max_cpu_time':180.,'max_wall_time':240.,'mu_strategy':'adaptive'})
print('Solving',N,'nodes; initial time',times.sum(),flush=True);start=time.time()
try:sol=op.solve();success=True
except RuntimeError as error:
 print('Solve failure:',str(error)[-500:],flush=True);sol=op.debug;success=False
try:
 states=np.asarray(sol.value(X));controls=np.asarray(sol.value(U));times=np.asarray(sol.value(dt)).reshape(-1)
 np.savez_compressed(r/(args.output+'.npz'),states=states,controls=controls,dt=times,stations=stations,reference=ref,success=success,stages=np.asarray(sol.value(Z)),margins=margins)
 print(json.dumps(dict(success=success,planned_lap_time=float(times.sum()),wall_seconds=time.time()-start,max_speed=float(states[3].max()))),flush=True)
except Exception as error:print('No iterate available:',error,flush=True)
