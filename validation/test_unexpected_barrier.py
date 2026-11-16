"""Validation-only in-memory barrier. Does not edit any map asset or official source."""
from pathlib import Path
import sys,numpy as np,json,io,contextlib,argparse,math
import validate_gym as v
original=v.load_track
barrier=None

def modified(track):
 global barrier
 t=original(track);res=t.spec.resolution;ox,oy,_=t.spec.origin
 # Block the upper straight in the simulator, while the controller keeps its
 # original map/route. The controller can discover the barrier only via LiDAR.
 barrier=(2.,8.15,.15,1.1)
 cx,cy,hx,hy=barrier
 yy,xx=np.indices(t.occupancy_map.shape)
 mask=(abs(ox+xx*res-cx)<=hx)&(abs(oy+yy*res-cy)<=hy)
 t.occupancy_map=t.occupancy_map.copy();t.occupancy_map[mask]=0.
 t.occupancy_grey=t.occupancy_grey.copy();t.occupancy_grey[mask]=0.
 return t

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--delay',type=int,default=2);a=p.parse_args()
 v.load_track=modified
 cfg=dict(width_buffer=0.,narrow_ay=4.,width_aware=False,track='levine_obs',start='practice',start_dx=0.,start_dy=0.,start_dyaw=0.,corridor=False,clearance_aware=False,no_governor=False,adaptive_pace=False,strict_tracking=False,scaled_steering=True,direct_input='speed',plan_prefix='attack',clearance_governor=False,slew_rate=3.,straight_boost=0.,speed_factor=1.,steering_method='mpc',mpc_samples=48,family=0,lead=.02,mode='policy',laps=3,max_speed=12.,lateral_accel=10.,lookahead=.45,prediction=.08,accel_ramp=8.,braking=7.,gain=1.,hybrid_weight=.5,seed=202,noise=.02,jitter_steps=0,sensor_lag_steps=0,delay=a.delay,mu_scale=1.,steer_kp=None)
 output=io.StringIO()
 with contextlib.redirect_stdout(output):v.run(argparse.Namespace(**cfg))
 print(output.getvalue(),end='')
 records=[json.loads(line) for line in output.getvalue().splitlines() if line.startswith('{')]
 result=records[-1]
 stopped=result['result']=='PROTECTIVE_STOP' and result['state'][3]<.05
 x,y,yaw,speed=result['state'];cx,cy,hx,hy=barrier
 # Whole body remains before the near face of the barrier, approaching from+x.
 offsets=np.array([(xx,yy) for xx in [-.12,.46] for yy in [-.155,.155]])
 c,s=math.cos(yaw),math.sin(yaw);points=np.array([x,y])+offsets@np.array([[c,s],[-s,c]])
 clearance=float(points[:,0].min()-(cx+hx))
 passed=stopped and clearance>.02
 print(json.dumps(dict(result='PASS_BRAKING' if passed else 'FAIL_BRAKING',test_only_map_barrier=barrier,delay_steps=a.delay,noise_sigma_m=.02,final_speed_mps=speed,barrier_clearance_m=clearance,reference_map_unchanged=True)))
 raise SystemExit(0 if passed else 1)
