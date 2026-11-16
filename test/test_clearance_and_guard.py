from pathlib import Path
import sys,unittest,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.clearance import KnownMapClearance
from faisal_obs_mpc.tracking import ClosedRoute,blocked_stations
from faisal_obs_mpc.pace import PaceSupervisor


class GeometryTests(unittest.TestCase):
    def test_vector_route_matches_scalar_including_wrap_and_vertices(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        rng=np.random.default_rng(7)
        stations=np.r_[route.cumulative,rng.uniform(-2*route.length,2*route.length,2000)]
        np.testing.assert_array_equal(route.at_many(stations),np.array([route.at(s) for s in stations]))

    def test_broadphase_preserves_rectangle_hits_and_grazing_boundaries(self):
        rng=np.random.default_rng(7)
        for trial in range(50):
            headings=rng.uniform(-math.pi,math.pi,40)
            positions=rng.normal(size=(40,2))
            cloud=rng.normal(size=(300,2))
            corners=np.array([[-.14,-.17],[-.14,.17],[.48,-.17],[.48,.17]])
            theta=headings[0];c,s=math.cos(theta),math.sin(theta)
            cloud=np.r_[cloud,positions[0]+corners@np.array([[c,s],[-s,c]])]
            dx=cloud[:,0,None]-positions[None,:,0]
            dy=cloud[:,1,None]-positions[None,:,1]
            lx=np.cos(headings)*dx+np.sin(headings)*dy
            ly=-np.sin(headings)*dx+np.cos(headings)*dy
            expected=np.any((lx>=-.14)&(lx<=.48)&(np.abs(ly)<=.17),axis=0)
            np.testing.assert_array_equal(blocked_stations(cloud[:,0],cloud[:,1],positions,headings),expected)

    def test_clearance_field_identity_and_outside_crop(self):
        field=KnownMapClearance(ROOT/'data/levine_clearance.npz',ROOT/'routes/levine_obs_route.csv',ROOT/'validation/levine_obs.png')
        self.assertLess(field.sample(np.array([[300.,300.]]))[0],0.)
        with self.assertRaises(ValueError):
            KnownMapClearance(ROOT/'data/levine_clearance.npz',ROOT/'README.txt',ROOT/'validation/levine_obs.png')

    def test_clearance_never_overrides_large_heading_or_position_error(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        class Clear:
            def swept_margin(self,*args):return 1.,1.
        s,_=route.project(np.array([-5.,-.2]));xy=route.at(s)
        d=route.at(s+.04)-route.at(s-.04);yaw=math.atan2(d[1],d[0])
        supervisor=PaceSupervisor(Clear())
        self.assertEqual(supervisor.update(route,(*xy,yaw+.2,3.),.02),0.)
        self.assertFalse(supervisor.clearance_allowed)

    def test_recorded_scan_braking_decisions_match_frozen_v09(self):
        import importlib.util
        from faisal_obs_mpc.tracking import route_lidar_speed_limit
        spec=importlib.util.spec_from_file_location('legacy_guard_test',ROOT/'validation/legacy_tracking.py')
        legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
        points=np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=',')
        route=ClosedRoute(points);old_route=legacy.ClosedRoute(points)
        for name in ['recorded_stop_fixture.npz','recorded_stop_fixture_2.npz']:
            with np.load(ROOT/'test'/name) as data:
                state=data['state'];metadata=data['metadata'];scans=data['ranges']
            station,_=route.project(state[:2])
            for scan in scans:
                for brake in [.8,1.4]:
                    self.assertEqual(route_lidar_speed_limit(route,station,state,scan,*metadata,braking_decel=brake),
                        legacy.route_lidar_speed_limit(old_route,station,state,scan,*metadata,braking_decel=brake))


if __name__=='__main__':unittest.main(verbosity=2)
