"""Validated profile candidates for the fixed levine_obs reference."""
STABLE=dict(family=0,lead=.02,speed_factor=.9,scaled=True,max_command=12.,steering_slew=3.)
PREDICTIVE=dict(STABLE,speed_factor=.95,predictive_lag=.02,predictive_family=2)
MPC=dict(STABLE,speed_factor=1.,steering_method='mpc',mpc_samples=48)
PROFILES={'mpc':dict(MPC),'predictive':dict(PREDICTIVE),'stable':dict(STABLE)}
