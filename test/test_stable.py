from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.attack_profiles import PROFILES
from faisal_obs_mpc.dynamic_gains import SPEEDS,GAINS
class StableChecks(unittest.TestCase):
    def test_lower_position_heading_slip_gains_at_racing_speed(self):
        for speed in [5.,7.,9.]:
            i=np.argmin(abs(SPEEDS-speed))
            self.assertTrue(np.all(GAINS[0,i,[0,1,3]]<GAINS[2,i,[0,1,3]]))
            self.assertGreater(GAINS[0,i,2],0.) # yaw-rate damping retained
    def test_release_profiles_cannot_enable_aggressive_family(self):
        self.assertEqual(set(PROFILES),{'stable','mpc','predictive'})
        for cfg in PROFILES.values():
            self.assertEqual(cfg['family'],0);self.assertLessEqual(cfg['speed_factor'],1.)
    def test_skipped_unused_guidance_preserves_scaled_command(self):
        from unittest.mock import patch
        from faisal_obs_mpc.trajectory import Trajectory
        from faisal_obs_mpc.map_tracking import SteeringLookup
        r=Trajectory(ROOT/'data/attack_trajectory.npz');z=r.sample(2.)
        with patch('faisal_obs_mpc.trajectory.map_guidance',side_effect=AssertionError('unused guidance called')):
            out=r.command((*r.at(2.),z[4],2.),0.,0.,SteeringLookup(),0,.02,.9,True)
        self.assertTrue(np.isfinite(out[:4]).all())
