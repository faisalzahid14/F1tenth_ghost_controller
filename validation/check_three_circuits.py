import numpy as np,math,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from PIL import Image
from scipy.ndimage import distance_transform_edt,map_coordinates
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.tracking import ClosedRoute,pursuit,route_lidar_speed_limit,CurvatureSpeedPlanner
from faisal_obs_mpc.map_tracking import SteeringLookup,map_guidance,LR,tracking_speed_limit
from faisal_obs_mpc.controller_bank import command,MODES
from st_model import advance,rear_state
import st_model as physics
from faisal_obs_mpc.map_tracking import MU as NOMINAL_MU
route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
img=np.array(Image.open(ROOT/'validation/levine_obs.png').convert('L'))[::-1]
field=distance_transform_edt(img>128)*.05
road=img>240
signed=(distance_transform_edt(road)-distance_transform_edt(~road))*.05
origin=np.array([-51.224998,-51.224998]);res=.05
angles=np.linspace(-math.pi*.75,math.pi*.75,819)
offsets=np.array([(x,y) for x in np.linspace(-.12,.46,13) for y in np.linspace(-.155,.155,9)])
def raycast(x,y,yaw):
 sensor=np.array([x+.275*math.cos(yaw),y+.275*math.sin(yaw)])
 dirs=np.c_[np.cos(angles+yaw),np.sin(angles+yaw)]
 ranges=np.full(len(angles),.05)
 active=np.ones(len(angles),bool)
 for _ in range(160):
  ids=np.flatnonzero(active)
  if len(ids)==0:break
  points=sensor+ranges[ids,None]*dirs[ids]
  uv=(points-origin)/res
  ds=map_coordinates(field,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=25)
  hit=ds<.025
  active[ids[hit]]=False
  ranges[ids[~hit]]+=np.clip(ds[~hit]*.8,.015,.8)
  active[ranges>=25]=False
 return np.minimum(ranges,25)

def footprint_clearance(x,y,yaw):
 c,s=math.cos(yaw),math.sin(yaw)
 points=np.array([x,y])+offsets@np.array([[c,s],[-s,c]])
 uv=(points-origin)/res
 return map_coordinates(signed,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-2).min()

def run(laps=1, noise_std=0.0, seed=42, captured_start=False, range_bias=0.0, max_speed=1.0, adaptive=True, mode="map", lag=.08, lateral_accel=.6, lookahead=.4, accel_ramp=.7, braking=.8, actuator="slow", prediction=.0, governor=False,mu_scale=1.,gain=1.,hybrid_weight=.5):

 physics.MU=NOMINAL_MU*mu_scale
 x,y,yaw=9.96,2.8,math.pi/2
 if captured_start:
  fixture=np.load(ROOT/'test/recorded_stop_fixture.npz')
  x,y,yaw=fixture['state'][:3]
 rng=np.random.default_rng(seed)
 lateral_accel=lateral_accel if adaptive else .35
 if not adaptive:max_speed=min(max_speed,.6)
 planner=CurvatureSpeedPlanner(route,max_speed,lateral_accel,braking)
 v,steer,cmdsteer,cmdspeed=0.,0.,0.,0.
 model=np.array([x+LR*math.cos(yaw),y+LR*math.sin(yaw),0.,0.,yaw,0.,0.])
 lookup=SteeringLookup()
 slip=0.
 progress=0.;last_s=route.project(np.array([x,y]))[0]
 minclear=10.;maxerr=0.;mincap=10.;stopped=0;trajectory=[];lap_times=[];last_cross=0.
 started=time.time()
 for i in range(30000):
  desired,limit,err,s,status=command(mode,route,(x,y,yaw,v),lookup,slip,model[5],lateral_accel,lookahead,prediction,gain,hybrid_weight)
  progress+=(s-last_s+route.length/2)%route.length-route.length/2;last_s=s
  if i%5==0:
   r=raycast(x,y,yaw)
   if noise_std or range_bias:r=np.clip(r+rng.normal(0,noise_std,len(r))+range_bias,.05,25)
  cmdsteer+=np.clip(desired-cmdsteer,-1.5*.02,1.5*.02)
  cap,reason=route_lidar_speed_limit(route,s,(x,y,yaw,v),r,angles[0],angles[1]-angles[0],25,braking_decel=braking)
  profile=planner.limit(s,v) if adaptive else max_speed
  guard=tracking_speed_limit(route,s,(x,y,yaw,v),max_speed) if governor else max_speed
  requested=min(max_speed,limit,cap,profile,guard)
  cmdspeed=min(requested,cmdspeed+(accel_ramp if adaptive else .5)*.02)
  model=advance(model,cmdsteer,cmdspeed,lag=lag,actuator=actuator)
  (x,y,yaw,v),slip=rear_state(model)
  d=footprint_clearance(x,y,yaw);minclear=min(minclear,d);maxerr=max(maxerr,err)
  trajectory.append([x,y,yaw,cmdspeed,cap])
  stopped=stopped+1 if cmdspeed<.01 and i>100 else 0
  if d<0 or stopped>250:
   print('FAIL',i*.02,'pose',x,y,yaw,'clearance',d,'reason',reason,'error',err,'cap',cap,'requested',requested,flush=True)
   return False
  if progress > (len(lap_times)+1)*route.length:
   lap_times.append(round(i*.02-last_cross,2));last_cross=i*.02
  if progress>laps*route.length:
   print(json.dumps(dict(result='PASS',lap_times=lap_times,mode=mode,laps=laps,sim_seconds=round(i*.02,2),min_clearance_m=float(minclear),max_route_error_m=maxerr,peak_command_mps=max(row[3] for row in trajectory),noise_std=noise_std,range_bias=range_bias,lag=lag,max_speed=max_speed,seed=seed,lateral_accel=lateral_accel,lookahead=lookahead,accel_ramp=accel_ramp,braking=braking,actuator=actuator,prediction=prediction,governor=governor,mu_scale=mu_scale,gain=gain,hybrid_weight=hybrid_weight)),flush=True)
   return True
  if i and i%2000==0:print('progress',round(progress,1),'of',round(laps*route.length,1),'time',round(time.time()-started,1),flush=True)
 return False
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser()
 parser.add_argument('--laps',type=int,default=3)
 parser.add_argument('--noise-std',type=float,default=0.0)
 parser.add_argument('--max-speed',type=float,default=1.0)
 parser.add_argument('--baseline',action='store_true')
 parser.add_argument('--lateral-accel',type=float,default=.6)
 parser.add_argument('--lookahead',type=float,default=.4)
 parser.add_argument('--accel-ramp',type=float,default=.7)
 parser.add_argument('--braking',type=float,default=.8)
 parser.add_argument('--mu-scale',type=float,default=1.)
 parser.add_argument('--prediction',type=float,default=0.)
 parser.add_argument('--governor',action='store_true')
 parser.add_argument('--actuator',choices=['slow','nominal'],default='slow')
 parser.add_argument('--mode',choices=MODES,default='map')
 parser.add_argument('--gain',type=float,default=1.)
 parser.add_argument('--hybrid-weight',type=float,default=.5)
 parser.add_argument('--lag',type=float,default=.08)
 parser.add_argument('--range-bias',type=float,default=0.0)
 parser.add_argument('--seed',type=int,default=42)
 parser.add_argument('--captured-start',action='store_true')
 args=parser.parse_args()
 raise SystemExit(0 if run(args.laps,args.noise_std,args.seed,args.captured_start,args.range_bias,args.max_speed,not args.baseline,args.mode,args.lag,args.lateral_accel,args.lookahead,args.accel_ramp,args.braking,args.actuator,args.prediction,args.governor,args.mu_scale,args.gain,args.hybrid_weight) else 1)
