"""Hermite-resample the solved trajectory for inexpensive NumPy tracking."""
from pathlib import Path
import sys,numpy as np,hashlib
r=Path(__file__).resolve().parent
sys.path.insert(0,str(r.parent))
from faisal_obs_mpc.map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE
source=Path(sys.argv[1]) if len(sys.argv)>1 else r/'dynamic_plan.npz'
name=sys.argv[2] if len(sys.argv)>2 else 'attack'
with np.load(source) as d:X=d['states'];U=d['controls'];dt=d['dt'];success=bool(d['success'])
if not success:raise ValueError('Trajectory solver did not converge')
def f(x,u):
 px,py,delta,v,yaw,yawrate,beta=x;a,sv=u
 front=9.81*LR-a*.074;rear=9.81*LF+a*.074
 gain=MU*MASS/(INERTIA*WHEELBASE);sg=MU/(v*WHEELBASE)
 rdot=gain*(-(LF*LF*CSF*front+LR*LR*CSR*rear)/v*yawrate+(LR*CSR*rear-LF*CSF*front)*beta+LF*CSF*front*delta)
 bdot=(sg*(CSR*rear*LR-CSF*front*LF)/v-1)*yawrate-sg*(CSR*rear+CSF*front)*beta+sg*CSF*front*delta
 return np.array([v*np.cos(yaw+beta),v*np.sin(yaw+beta),sv,a,yawrate,rdot,bdot])
states=[];inputs=[]
for i,t in enumerate(dt):
 n=max(2,int(np.ceil(t/.008)))
 for z in np.linspace(0.,1.,n,endpoint=False):
  states.append((2*z**3-3*z**2+1)*X[:,i]+(z**3-2*z**2+z)*t*f(X[:,i],U[:,i])+(-2*z**3+3*z**2)*X[:,i+1]+(z**3-z**2)*t*f(X[:,i+1],U[:,i]))
  inputs.append(U[:,i])
states=np.asarray(states).T;inputs=np.asarray(inputs).T
points=states[:2].T-LR*np.c_[np.cos(states[4]),np.sin(states[4])]
out=r.parent/'data';route=r.parent/'routes'
np.savez_compressed(out/(name+'_trajectory.npz'),references=states,points=points,accel=inputs[0],steer_rate=inputs[1],planned_time=dt.sum(),solver_source_hash=hashlib.sha256(source.read_bytes()).hexdigest())
path=route/(name+'_route.csv');np.savetxt(path,points,delimiter=',',fmt='%.10f')
with np.load(out/'levine_obs_clearance.npz') as d:field={k:d[k] for k in d.files}
field['route_hash']=hashlib.sha256(path.read_bytes()).hexdigest()
np.savez_compressed(out/(name+'_clearance.npz'),**field)
print('Dense trajectory:',states.shape,'planned seconds',dt.sum(),flush=True)
