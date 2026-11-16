from pathlib import Path
import sys,unittest,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.controller_bank import command,MODES
from faisal_obs_mpc.map_tracking import SteeringLookup
from faisal_obs_mpc.tracking import ClosedRoute
from faisal_obs_mpc.pace import PaceSupervisor,effective_settings,blended_profile


class BankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        cls.lookup=SteeringLookup()

    def test_all_laws_keep_actual_progress_and_steering_bounds(self):
        station,_=self.route.project(np.array([-5.,-.2]))
        xy=self.route.at(station)
        tangent=self.route.at(station+.04)-xy
        yaw=math.atan2(tangent[1],tangent[0])
        for mode in MODES:
            steer,cap,error,progress,_=command(mode,self.route,(*xy,yaw,2.),self.lookup)
            self.assertAlmostEqual(progress,station)
            self.assertLessEqual(abs(steer),.4189)
            self.assertGreater(cap,0.)

    def test_unknown_law_rejected(self):
        with self.assertRaises(ValueError):command('unknown',self.route,(0.,0.,0.,1.),self.lookup)

    def test_all_laws_off_route_stop(self):
        for mode in MODES:
            self.assertEqual(command(mode,self.route,(300.,0.,0.,1.),self.lookup)[1],0.)

    def test_pace_falls_before_large_tracking_deviation(self):
        station,_=self.route.project(np.array([-5.,-.2]))
        xy=self.route.at(station);delta=self.route.at(station+.04)-xy
        yaw=math.atan2(delta[1],delta[0]);normal=np.array([-math.sin(yaw),math.cos(yaw)])
        supervisor=PaceSupervisor()
        factor=supervisor.update(self.route,(*(xy+.045*normal),yaw+.1,3.),.02)
        self.assertEqual(factor,0.)
        factor=supervisor.update(self.route,(*xy,yaw,2.),.02)
        self.assertEqual(factor,0.,'pace must not jump back up during hold')

    def test_fallback_never_raises_a_lower_requested_limit(self):
        for f in [0.,.5,1.]:
            config=effective_settings(f,2.,.6,.7,.6)
            self.assertEqual(config['max_speed'],2.)
            self.assertEqual(config['lateral_accel'],.6)
            self.assertEqual(config['braking'],.6)
        self.assertAlmostEqual(blended_profile(.5,4.,2.),math.sqrt(10.))


if __name__=='__main__':unittest.main(verbosity=2)
