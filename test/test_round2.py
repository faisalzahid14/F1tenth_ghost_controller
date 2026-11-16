"""Map selection and velocity-frame risk regression checks."""
import math,unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.tracking import ClosedRoute
from faisal_obs_mpc.clearance import KnownMapClearance
from faisal_obs_mpc.pace import PaceSupervisor
from faisal_obs_mpc.profiles import profile_config
from faisal_obs_mpc.map_tracking import tracking_speed_limit

class Round2Checks(unittest.TestCase):
    def test_both_assets_have_matching_map_and_route_identities(self):
        for track in ['levine_obs']:
            field=KnownMapClearance(ROOT/('data/'+track+'_clearance.npz'),ROOT/('routes/'+track+'_route.csv'),ROOT/('validation/'+track+'.png'))
            self.assertTrue(np.isfinite(field.field).all())
        with self.assertRaises(ValueError):
            KnownMapClearance(ROOT/'data/levine_obs_clearance.npz',ROOT/'README.txt',ROOT/'validation/levine_obs.png')

    def test_velocity_heading_and_body_clearance_have_distinct_roles(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        station,_=route.project(np.array([-5.,-.2]));p=route.at(station)
        tangent=route.at(station+.04)-route.at(station-.04)
        heading=math.atan2(tangent[1],tangent[0])
        class Clear:
            def swept_margin(self,*args):return .3,.25
        supervisor=PaceSupervisor(Clear())
        factor=supervisor.update(route,(*p,heading+.18,3.),.02,0.,-.18)
        self.assertEqual(factor,1.)
        self.assertTrue(supervisor.clearance_allowed)
        class Close:
            def swept_margin(self,*args):return .06,.03
        supervisor=PaceSupervisor(Close())
        supervisor.update(route,(*p,heading+.18,3.),.02,0.,-.18)
        self.assertFalse(supervisor.clearance_allowed)

    def test_nonfinite_supervisor_input_fails_closed(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        for slip,dt in [(float('nan'),.02),(0.,0.)]:
            with self.assertRaises(ValueError):PaceSupervisor().update(route,(.5,0.,0.,1.),dt,0.,slip)

    def test_startup_capture_needs_known_clearance_and_small_heading_error(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        station,_=route.project(np.array([-5.,-.2]));xy=route.at(station)
        tangent=route.at(station+.04)-xy;yaw=math.atan2(tangent[1],tangent[0])
        p=xy+.28*np.array([-math.sin(yaw),math.cos(yaw)])
        state=(*p,yaw,0.)
        self.assertEqual(tracking_speed_limit(route,station,state,5.),0.)
        self.assertEqual(tracking_speed_limit(route,station,state,5.,capture=True),0.)
        self.assertEqual(tracking_speed_limit(route,station,state,5.,capture=True,clearance_margin=.1),.35)
        self.assertEqual(tracking_speed_limit(route,station,(*p,yaw+.5,0.),5.,capture=True,clearance_margin=.1),0.)

    def test_profiles_are_separate_bounded_copies(self):
        race=profile_config('race','levine_obs')
        baseline=profile_config('baseline','levine_obs')
        self.assertTrue(race['width_aware'])
        self.assertFalse(baseline['width_aware'])
        self.assertEqual(race['command_accel'],2.6)
        race['max_speed']=99.
        self.assertEqual(profile_config('race','levine_obs')['max_speed'],5.)
        with self.assertRaises(ValueError):profile_config('race','levine_blocked')

if __name__=='__main__':unittest.main()
