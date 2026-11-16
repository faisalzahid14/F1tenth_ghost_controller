"""Native simulator uses exactly the released per-map ROS profile settings."""
import argparse
from validate_gym import run
from faisal_obs_mpc.profiles import PROFILES,profile_config
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--profile',choices=list(PROFILES),default='race')
    p.add_argument('--track',choices=['levine_obs'],default='levine_obs')
    p.add_argument('--start',choices=['practice','official'],default='practice')
    p.add_argument('--laps',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--delay',type=int,default=0)
    p.add_argument('--mu-scale',type=float,default=1.)
    p.add_argument('--noise',type=float,default=.01)
    p.add_argument('--steer-kp',type=float,default=None)
    p.add_argument('--start-dx',type=float,default=0.)
    p.add_argument('--start-dy',type=float,default=0.)
    p.add_argument('--start-dyaw',type=float,default=0.)
    args=p.parse_args();c=profile_config(args.profile,args.track)
    settings=argparse.Namespace(**{k:v for k,v in vars(args).items() if k!='profile'},
        mode='map',max_speed=c['max_speed'],lateral_accel=c['lateral_accel'],lookahead=c['lookahead'],
        prediction=c['prediction_time'],accel_ramp=c['command_accel'],braking=c['braking_decel'],
        gain=1.,hybrid_weight=.25,clearance_aware=True,adaptive_pace=True,
        strict_tracking=False,no_governor=False,corridor=False,
        width_aware=c['width_aware'],narrow_ay=c['narrow_ay'],width_buffer=c['width_buffer'])
    raise SystemExit(0 if run(settings) else 1)
