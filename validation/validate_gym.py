"""Headless validation in the unmodified committee-pinned F110Env backend.

Requires that backend and its headless dependencies in the interpreter.
Runs no ROS, GUI, or changes to official maps/configuration/scoring.
"""
from pathlib import Path
import argparse,json,math,sys,time,warnings
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.tracking import ClosedRoute,CurvatureSpeedPlanner,route_lidar_speed_limit
from faisal_obs_mpc.map_tracking import SteeringLookup,tracking_speed_limit,LR
from faisal_obs_mpc.controller_bank import command,MODES

from faisal_obs_mpc.clearance import KnownMapClearance
from faisal_obs_mpc.corridor import speed_caps,constrain_profile
from faisal_obs_mpc.envelope import WidthEnvelope
from faisal_obs_mpc.attack_policy import AttackPolicy
from faisal_obs_mpc.trajectory import Trajectory,wrap
from faisal_obs_mpc.map_tracking import map_guidance
from faisal_obs_mpc.dynamic_feedback import guidance as dynamic_guidance
from faisal_obs_mpc.pace import PaceSupervisor,effective_settings,blended_profile


def load_track(track):
    from f1tenth_gym.envs.track import Track,Raceline
    from f1tenth_gym.envs.track.track import _occupancy_from_image,_grayscale_from_image
    yaml=ROOT/('validation/'+track+'.yaml')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        spec=Track.load_spec(track=track,filespec=str(yaml))
    image=Image.open(yaml.parent/spec.image).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    reference=Raceline.from_centerline_file(yaml.parent/'levine_centerline.csv')
    return Track(spec=spec,filepath=str(yaml),ext='.png',
                 occupancy_map=_occupancy_from_image(image,spec),
                 occupancy_grey=_grayscale_from_image(image),
                 centerline=reference,raceline=reference)


def run(args):
    from f1tenth_gym.envs import F110Env
    from f1tenth_gym.envs.env_config import EnvConfig,SimulationConfig,ControlConfig
    from f1tenth_gym.envs.lidar import LiDARConfig
    from f1tenth_gym.envs.dynamic_models import F1TENTH_VEHICLE_PARAMETERS
    track=getattr(args,'track','levine_obs')
    prefix=getattr(args,'plan_prefix','attack')
    route_path=ROOT/('routes/'+prefix+'_route.csv') if args.mode in ('trajectory','policy') else ROOT/('routes/'+track+'_route.csv')
    route=Trajectory(ROOT/('data/'+prefix+'_trajectory.npz')) if args.mode in ('trajectory','policy') else ClosedRoute(np.loadtxt(route_path,delimiter=','))
    planner=CurvatureSpeedPlanner(route,args.max_speed,args.lateral_accel,args.braking)
    lookup=SteeringLookup()
    metric=KnownMapClearance(ROOT/('data/'+prefix+'_clearance.npz' if args.mode in ('trajectory','policy') else 'data/'+track+'_clearance.npz'),route_path,ROOT/('validation/'+track+'.png'))
    clearance=metric if args.clearance_aware else None
    def footprint_clearance(x,y,yaw):
        c,s=math.cos(yaw),math.sin(yaw)
        pts=np.array([x,y])+metric.offsets@np.array([[c,s],[-s,c]])
        return metric.sample(pts).min()
    supervisor=PaceSupervisor(clearance)
    safe_planner=CurvatureSpeedPlanner(route,min(args.max_speed,3.5),min(args.lateral_accel,1.6),min(args.braking,.8))
    if getattr(args,'corridor',False):
        caps,_=speed_caps(route,metric,args.max_speed)
        constrain_profile(planner,caps,args.braking)
        constrain_profile(safe_planner,caps,min(args.braking,.8))
    envelope=WidthEnvelope(route,metric,args.lateral_accel,min(getattr(args,'narrow_ay',4.),args.lateral_accel),getattr(args,'width_buffer',0.)) if getattr(args,'width_aware',False) else None
    if envelope is not None:envelope.apply(planner,args.braking)
    policy=AttackPolicy(route,lookup,getattr(args,'family',2),getattr(args,'lead',.01),getattr(args,'speed_factor',1.),getattr(args,'scaled_steering',False),args.max_speed,getattr(args,'slew_rate',3.),clearance=metric,predictive_lag=getattr(args,'predictive_lag',None),predictive_family=getattr(args,'predictive_family',0),predictive_blend=getattr(args,'predictive_blend',False),steering_method=getattr(args,'steering_method','lqr'),preview_time=getattr(args,'preview_time',.08),mpc_samples=getattr(args,'mpc_samples',32)) if args.mode=='policy' else None
    acquiring=True
    min_pace=1.
    lidar=LiDARConfig(num_beams=819,range_min=.05,range_max=25.,noise_std=args.noise,
                      angle_min=-3*math.pi/4,angle_max=3*math.pi/4,
                      base_link_to_lidar_tf=(.275,0.,0.))
    cfg=EnvConfig(map_name=load_track(track),num_agents=1,render_enabled=False,
        params=F1TENTH_VEHICLE_PARAMETERS.with_updates(mu=1.0489*args.mu_scale),
        simulation_config=SimulationConfig(max_laps=None,count_partial_first_lap=False),
        control_config=ControlConfig(steer_delay_steps=(0 if getattr(args,"jitter_steps",0) else args.delay),throttle_delay_steps=(0 if getattr(args,"jitter_steps",0) else args.delay),steer_kp=args.steer_kp),
        lidar_config=lidar)
    print('Creating pinned Gym backend',flush=True)
    env=F110Env(config=cfg,render_mode=None)
    start=[-12.+LR,0.,0.] if getattr(args,'start','practice')=='official' else [9.96,2.8+LR,math.pi/2]
    start=np.array(start)+np.array([getattr(args,'start_dx',0.),getattr(args,'start_dy',0.),getattr(args,'start_dyaw',0.)])
    obs,info=env.reset(seed=args.seed,options={'poses':np.array([start])})
    print('Gym reset; beginning physics/scan/contact compilation',flush=True)
    steer=speed=0.;laps=[];stopped=0;peak=0.;maxerr=0.;minclear=10.;started=time.time()
    mpc_compute=[]
    history=[obs];pending=[];delivered=np.array([[0.,0.]],np.float32);physics_step=0
    delay_rng=np.random.default_rng(args.seed+1101)
    # 50 Hz controller, two 10 ms physics steps per command; receive scan every
    # physics step, as in the bridge. ROS scheduling/transport is not modeled.
    for tick in range(30000):
        lag=getattr(args,'sensor_lag_steps',0)
        observed=history[max(0,len(history)-1-lag)]
        agent=next(iter(observed.values()))
        m=np.asarray(agent['std_state']).reshape(-1)
        x,y,delta,v,yaw,r,beta=map(float,m)
        vx,vy=v*math.cos(beta),v*math.sin(beta)-LR*r
        rear=(x-LR*math.cos(yaw),y-LR*math.sin(yaw),yaw,math.hypot(vx,vy))
        slip=math.atan2(vy,vx) if rear[3]>=.5 else 0.
        pace=supervisor.update(route,rear,.02,r,slip) if args.adaptive_pace else 1.
        min_pace=min(min_pace,pace)
        settings=effective_settings(pace,args.max_speed,args.lateral_accel,args.accel_ramp,args.braking)
        if envelope is not None:
            actual_station,_=route.project(np.array(rear[:2]))
            settings['lateral_accel']=envelope.limit(actual_station,pace)
        capture=False
        if args.mode in ('trajectory','policy'):
            desired,traj_speed,error,station,status=route.command(rear,slip,r,lookup,getattr(args,'family',1),getattr(args,'lead',.035),getattr(args,'speed_factor',1.),getattr(args,'scaled_steering',False))
            capture=acquiring
            if capture:
                desired,_,error,station,status=map_guidance(route,*rear,lookup,slip,2.,.45,r,.08)
                traj_speed=min(1.2,traj_speed)
                reference=route.sample(station)
                rear_heading=reference[4]+np.arctan2(reference[3]*np.sin(reference[6])-LR*reference[5],reference[3]*np.cos(reference[6]))
                if error<.025 and abs(wrap(rear[2]+slip-rear_heading))<.08 and rear[3]>.8:acquiring=False
            limit=float('inf')
        elif args.mode=='dynamic_lqr':
            desired,limit,error,station,status=dynamic_guidance(route,rear,lookup,slip,r,settings['lateral_accel'],getattr(args,'family',1),getattr(args,'lead',.06))
        else:
            desired,limit,error,station,status=command(args.mode,route,rear,lookup,slip,r,
                 settings['lateral_accel'],args.lookahead,args.prediction,args.gain,args.hybrid_weight)
        ranges=np.asarray(agent['scan']).reshape(-1)
        scan_cap,reason=route_lidar_speed_limit(route,station,rear,ranges,
             lidar.angle_min,lidar.angle_increment,lidar.range_max,braking_decel=min(settings['braking'],1.4))
        margin=metric.swept_margin(rear,r,slip)[1] if acquiring and error>.25 else -1.
        guard=settings['max_speed'] if args.no_governor else tracking_speed_limit(route,station,rear,settings['max_speed'],args.strict_tracking,acquiring,margin)
        if args.mode not in ('trajectory','policy') and error<.04:acquiring=False
        if args.mode in ('trajectory','policy'):
            target=route.sample(station);angle=abs(wrap(rear[2]-target[4]))
            scale=min(float(np.clip((.09-error)/.06,0.,1.)),float(np.clip((.30-angle)/.22,0.,1.)))
            guard=0. if error>.25 or angle>1. else min(args.max_speed,.45+(args.max_speed-.45)*scale)
            if getattr(args,'clearance_governor',False) and error<.10 and angle<.20:
                current,future=metric.swept_margin(rear,r,slip)
                if current>=.10 and future>=.08:guard=args.max_speed
        profile=blended_profile(pace,planner.limit(station,rear[3]),safe_planner.limit(station,rear[3]))
        if args.mode in ('trajectory','policy'):profile=traj_speed
        requested=min(settings['max_speed'],limit,profile,scan_cap,guard)
        if args.mode in ('trajectory','policy') and getattr(args,'direct_input','none') in ('speed','both'):
            speed=requested
        else:
            speed=min(requested,speed+settings['command_accel']*.02)
        steer+=float(np.clip(desired-steer,-getattr(args,'slew_rate',1.5)*.02,getattr(args,'slew_rate',1.5)*.02))
        if args.mode in ('trajectory','policy') and getattr(args,'direct_input','none')=='both':steer=desired
        if policy is not None:
            decision=policy.step(rear,slip,r,ranges,lidar.angle_min,lidar.angle_increment,lidar.range_max,.02)
            steer=decision['steer'];speed=decision['speed'];error=decision['error'];reason=decision['reason']
            if 'mpc_compute_ms' in decision:mpc_compute.append(decision['mpc_compute_ms'])
        if getattr(args,'jitter_steps',0):
            delay=args.delay+int(delay_rng.integers(0,args.jitter_steps+1))
            pending.append((physics_step+delay,np.array([[steer,speed]],np.float32)))
        for _ in range(2):
            action=np.array([[steer,speed]],np.float32)
            if getattr(args,'jitter_steps',0):
                while pending and pending[0][0]<=physics_step:
                    _,delivered=pending.pop(0)
                action=delivered
            obs,_,terminated,truncated,info=env.step(action)
            physics_step+=1;history.append(obs)
            history=history[-max(2,getattr(args,'sensor_lag_steps',0)+2):]
            if np.any(info['collisions']):
                row=dict(result='COLLISION',mode=args.mode,sim_time=info['sim_time'],laps=laps,
                         state=list(rear),reason=reason,wall_seconds=time.time()-started)
                print(json.dumps(row),flush=True);env.close();return False
            count=int(info['lap_counts'][0])
            if count>len(laps):
                laps.append(round(float(info['lap_times'][0]),3))
                print('Timed lap',count,laps[-1],flush=True)
        peak=max(peak,rear[3]);maxerr=max(maxerr,error)
        minclear=min(minclear,float(footprint_clearance(*rear[:3])))
        stopped=stopped+1 if speed<.01 and tick>100 else 0
        if stopped>250:
            print(json.dumps(dict(result='PROTECTIVE_STOP',mode=args.mode,laps=laps,
                    sim_time=info['sim_time'],state=list(rear),reason=reason)),flush=True)
            env.close();return False
        if len(laps)>=args.laps:
            row=dict(result='PASS',backend='committee_pinned_F110Env',mode=args.mode,
                     lap_times=laps,seed=args.seed,delay_steps=args.delay,
                     peak_measured_speed=peak,max_route_error=maxerr,min_estimated_clearance_m=minclear,min_pace=min_pace,
                     wall_seconds=time.time()-started,configuration=vars(args),mpc_compute_median_ms=float(np.median(mpc_compute)) if mpc_compute else None,mpc_compute_p95_ms=float(np.percentile(mpc_compute,95)) if mpc_compute else None)
            print(json.dumps(row),flush=True);env.close();return True
        if tick%1000==0:print('sim time',round(float(info['sim_time']),2),'wall',round(time.time()-started,1),flush=True)
    env.close();return False


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--width-buffer',type=float,default=0.)
    parser.add_argument('--narrow-ay',type=float,default=4.)
    parser.add_argument('--width-aware',action='store_true')
    parser.add_argument('--track',choices=['levine_obs'],default='levine_obs')
    parser.add_argument('--start',choices=['practice','official'],default='practice')
    parser.add_argument('--start-dx',type=float,default=0.)
    parser.add_argument('--start-dy',type=float,default=0.)
    parser.add_argument('--start-dyaw',type=float,default=0.)
    parser.add_argument('--corridor',action='store_true')
    parser.add_argument('--clearance-aware',action='store_true')
    parser.add_argument('--no-governor',action='store_true')
    parser.add_argument('--adaptive-pace',action='store_true')
    parser.add_argument('--strict-tracking',action='store_true')
    parser.add_argument('--scaled-steering',action='store_true')
    parser.add_argument('--direct-input',choices=['none','speed','both'],default='none')
    parser.add_argument('--plan-prefix',default='attack')
    parser.add_argument('--clearance-governor',action='store_true')
    parser.add_argument('--slew-rate',type=float,default=1.5)
    parser.add_argument('--speed-factor',type=float,default=1.)
    parser.add_argument('--steering-method',choices=['lqr','preview','stanley','mpc','residual_l1'],default='lqr')
    parser.add_argument('--preview-time',type=float,default=.08)
    parser.add_argument('--mpc-samples',type=int,default=32)
    parser.add_argument('--predictive-blend',action='store_true')
    parser.add_argument('--predictive-lag',type=float,default=None)
    parser.add_argument('--predictive-family',type=int,default=0)
    parser.add_argument('--family',type=int,default=1)
    parser.add_argument('--lead',type=float,default=.06)
    parser.add_argument('--mode',choices=(*MODES,'dynamic_lqr','trajectory','policy'),default='map')
    parser.add_argument('--laps',type=int,default=3)
    parser.add_argument('--max-speed',type=float,default=4.)
    parser.add_argument('--lateral-accel',type=float,default=3.2)
    parser.add_argument('--lookahead',type=float,default=.45)
    parser.add_argument('--prediction',type=float,default=.08)
    parser.add_argument('--accel-ramp',type=float,default=1.2)
    parser.add_argument('--braking',type=float,default=1.)
    parser.add_argument('--gain',type=float,default=1.)
    parser.add_argument('--hybrid-weight',type=float,default=.5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--noise',type=float,default=.01)
    parser.add_argument('--jitter-steps',type=int,default=0)
    parser.add_argument('--sensor-lag-steps',type=int,default=0)
    parser.add_argument('--delay',type=int,default=0)
    parser.add_argument('--mu-scale',type=float,default=1.)
    parser.add_argument('--steer-kp',type=float,default=None)
    raise SystemExit(0 if run(parser.parse_args()) else 1)
