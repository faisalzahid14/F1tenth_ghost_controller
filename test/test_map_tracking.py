"""Model inversion, frame conversion, and guidance checks independent of ROS."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'validation'))
from faisal_obs_mpc.map_tracking import SteeringLookup,steady_response,LR,map_guidance,tracking_speed_limit
from faisal_obs_mpc.tracking import ClosedRoute
from st_model import derivative,rear_state


class MapChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = SteeringLookup()

    def test_lookup_recovers_steady_model_acceleration(self):
        for cog in [.6,1.,1.5,2.5,4.,5.]:
            for delta in [.03,.15,.30]:
                r,beta = steady_response(cog,delta)
                state=np.array([0.,0.,delta,cog,0.,r,beta])
                self.assertLess(np.max(np.abs(derivative(state,0.,0.)[5:])),1e-11)
                rear,slip=rear_state(state)
                # Rear normal acceleration is speed * yaw_rate at steady state.
                recovered=self.lookup.command(rear[3],r/rear[3])
                self.assertAlmostEqual(recovered,delta,places=4)

    def test_zero_and_symmetry(self):
        for v in [.1,.5,1.,3.,5.,6.]:
            self.assertEqual(self.lookup.command(v,0.),0.)
            self.assertAlmostEqual(self.lookup.command(v,.8),-self.lookup.command(v,-.8))

    def test_invalid_or_uncalibrated_speed_rejected(self):
        for v in [float('nan'),-1.,16.01]:
            with self.assertRaises(ValueError):self.lookup.command(v,.5)

    def test_velocity_frame_conversion(self):
        rear,slip=rear_state(np.array([1.,2.,0.,1.,0.,.5,0.]))
        self.assertAlmostEqual(rear[0],1-LR)
        self.assertLess(slip,0.)
        self.assertAlmostEqual(rear[3],math.hypot(1.,LR*.5))

    def test_map_off_route_stops(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        self.assertEqual(map_guidance(route,300.,0.,0.,1.,self.lookup)[1],0.)

    def test_governor_reduces_speed_before_large_tracking_error(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        progress,_=route.project(np.array([-5.,-.2]))
        xy=route.at(progress)
        tangent=route.at(progress+.04)-xy
        yaw=math.atan2(tangent[1],tangent[0])
        normal=np.array([-math.sin(yaw),math.cos(yaw)])
        centered=tracking_speed_limit(route,progress,(*xy,yaw,2.),4.)
        offset=tracking_speed_limit(route,progress,(*(xy+.08*normal),yaw,2.),4.)
        misaligned=tracking_speed_limit(route,progress,(*xy,yaw+.25,2.),4.)
        self.assertEqual(centered,4.)
        self.assertLess(offset,1.1)
        self.assertLess(misaligned,1.5)
        self.assertEqual(tracking_speed_limit(route,progress,(*(xy+.3*normal),yaw,2.),4.),0.)

    def test_prediction_retains_actual_progress_for_braking(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        s,_=route.project(np.array([-5.,-.2]));xy=route.at(s)
        tangent=route.at(s+.04)-xy;yaw=math.atan2(tangent[1],tangent[0])
        result=map_guidance(route,*xy,yaw,2.,self.lookup,yaw_rate=.1,prediction_time=.08)
        self.assertAlmostEqual(result[3],s)
        self.assertTrue(np.isfinite(result[:4]).all())

    def test_invalid_prediction_is_rejected(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        for prediction in [float('nan'),-.01,.2]:
            with self.assertRaises(ValueError):
                map_guidance(route,-5.,-.2,0.,1.,self.lookup,prediction_time=prediction)


if __name__=='__main__':unittest.main(verbosity=2)
