"""Levine_obs-only released profiles; the baseline matches v1.1."""
PROFILES={
 'race':dict(max_speed=5.,lateral_accel=5.,narrow_ay=4.,width_buffer=1.2,width_aware=True,
             command_accel=2.6,braking_decel=3.5,lookahead=.45,prediction_time=.08,
             adaptive_pace=True,clearance_aware=True),
 'baseline':dict(max_speed=5.,lateral_accel=4.,narrow_ay=4.,width_buffer=0.,width_aware=False,
                 command_accel=1.8,braking_decel=3.5,lookahead=.45,prediction_time=.08,
                 adaptive_pace=True,clearance_aware=True),
 'conservative':dict(max_speed=3.5,lateral_accel=1.6,narrow_ay=1.6,width_buffer=0.,width_aware=False,
                     command_accel=1.,braking_decel=.8,lookahead=.45,prediction_time=.08,
                     adaptive_pace=True,clearance_aware=True),
}
def profile_config(name,track='levine_obs'):
 if name not in PROFILES or track!='levine_obs':raise ValueError('This package supports levine_obs only')
 return PROFILES[name].copy()
