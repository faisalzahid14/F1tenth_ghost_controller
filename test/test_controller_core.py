from pathlib import Path
import sys, unittest, math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.tracking import ClosedRoute,pursuit,route_lidar_speed_limit,CurvatureSpeedPlanner

class CoreChecks(unittest.TestCase):
    def setUp(self):
        self.route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        self.a=np.linspace(-3*math.pi/4,3*math.pi/4,819)
    def limit(self,r):
        # A pose on the bottom straight. Injected close obstacle is ahead.
        s,error=self.route.project(np.array([-5.,-.2]))
        xy=self.route.at(s)
        tangent=self.route.at(s+.02)-xy
        yaw=math.atan2(tangent[1],tangent[0])
        return route_lidar_speed_limit(self.route,s,(*xy,yaw,.6),r,
                                      self.a[0],self.a[1]-self.a[0],25)
    def test_bad_scan_stops(self):
        self.assertEqual(self.limit(np.full(819,np.nan))[0],0)
    def test_max_range_stops(self):
        self.assertEqual(self.limit(np.full(819,25.))[0],0)
    def test_injected_front_obstacle_stops(self):
        r=np.full(819,25.)
        r[np.abs(self.a)<.1]=.2
        self.assertEqual(self.limit(r)[0],0)
    def test_wrong_map_pose_stops(self):
        self.assertEqual(pursuit(self.route,300,0,0,1)[1],0)
    def test_loop_continuity(self):
        self.assertLess(np.linalg.norm(self.route.at(-.001)-self.route.at(.001)),.003)

    def test_real_recorded_stop_scans_allow_cautious_motion(self):
        fixture=np.load(ROOT/'test/recorded_stop_fixture.npz')
        state=fixture['state']
        progress,_=self.route.project(state[:2])
        for index,ranges in enumerate(fixture['ranges']):
            cap,reason=route_lidar_speed_limit(self.route,progress,state,ranges,*fixture['metadata'])
            self.assertGreater(cap,.1,(index,reason))

    def test_one_beam_immediate_obstacle_still_stops(self):
        r=np.full(819,25.)
        r[np.argmin(np.abs(self.a))]=.10
        self.assertEqual(self.limit(r)[0],0)

    def test_one_beam_obstacle_ahead_still_brakes(self):
        r=np.full(819,25.)
        r[np.argmin(np.abs(self.a))]=.6
        cap,reason=self.limit(r)
        self.assertLess(cap,.6,reason)

    def test_speed_profile_has_straights_and_slower_bends(self):
        planner=CurvatureSpeedPlanner(self.route,1.2,.6)
        self.assertGreater(planner.speeds.max(),1.19)
        self.assertLess(planner.speeds.min(),.8)
        self.assertTrue(np.all(planner.speeds<=1.2))

    def test_profile_brakes_before_upcoming_curve(self):
        planner=CurvatureSpeedPlanner(self.route,1.2,.6)
        unbraked=np.minimum(1.2,np.sqrt(.6/np.maximum(planner.curvature,.01)))
        # Some points must slow before their own local curvature requires it.
        self.assertTrue(np.any(planner.speeds<unbraked-.02))

    def test_forward_obstacle_brakes_at_higher_speed(self):
        progress,_=self.route.project(np.array([9.96,4.]))
        xy=self.route.at(progress)
        tangent=self.route.at(progress+.02)-xy
        yaw=math.atan2(tangent[1],tangent[0])
        r=np.full(819,25.)
        r[np.argmin(np.abs(self.a))]=1.3
        cap,reason=route_lidar_speed_limit(self.route,progress,(*xy,yaw,1.2),r,
                                         self.a[0],self.a[1]-self.a[0],25)
        self.assertLess(cap,1.2,reason)

if __name__=='__main__':unittest.main(verbosity=2)
