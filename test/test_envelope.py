"""Spatial pace preview and braking constraints, independent of ROS."""
from pathlib import Path
import sys,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.tracking import ClosedRoute,CurvatureSpeedPlanner
from faisal_obs_mpc.envelope import WidthEnvelope
from faisal_obs_mpc.clearance import KnownMapClearance

class SyntheticCorridor:
    def sample(self,points):
        p=np.asarray(points)
        half=np.where((p[:,0]>=10.)&(p[:,0]<=12.),.4,1.)
        return half-np.abs(p[:,1])

class EnvelopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v=np.array([[0.,0.],[30.,0.],[30.,10.],[0.,10.]])
        cls.route=ClosedRoute(np.concatenate([a+(b-a)*np.linspace(0,1,120,endpoint=False)[:,None] for a,b in zip(v,np.roll(v,-1,axis=0))]))

    def test_buffer_can_only_reduce_the_local_allowance(self):
        raw=WidthEnvelope(self.route,SyntheticCorridor(),5.,4.,0.)
        buffered=WidthEnvelope(self.route,SyntheticCorridor(),5.,4.,1.2)
        self.assertTrue(np.all(buffered.targets<=raw.targets+1e-12))
        self.assertLess(buffered.limit(9.,1.),raw.limit(9.,1.))
        self.assertAlmostEqual(buffered.limit(6.,1.),5.)
        self.assertAlmostEqual(buffered.limit(11.,1.),4.)

    def test_fallback_and_finish_line_wrap_are_bounded(self):
        envelope=WidthEnvelope(self.route,SyntheticCorridor(),5.,4.,1.2)
        for station in np.linspace(0,self.route.length,100):
            self.assertAlmostEqual(envelope.limit(station,0.),1.6)
            self.assertLessEqual(envelope.limit(station,.5),envelope.limit(station,1.))
            self.assertAlmostEqual(envelope.limit(station,.5),envelope.limit(station+self.route.length,.5))

    def test_width_constraints_preserve_cyclic_braking(self):
        route=ClosedRoute(np.loadtxt(ROOT/'routes/levine_obs_route.csv',delimiter=','))
        field=KnownMapClearance(ROOT/'data/levine_obs_clearance.npz',ROOT/'routes/levine_obs_route.csv',ROOT/'validation/levine_obs.png')
        envelope=WidthEnvelope(route,field,5.,4.,1.2)
        planner=CurvatureSpeedPlanner(route,5.,5.,3.5)
        before=planner.speeds.copy();envelope.apply(planner,3.5)
        self.assertTrue(np.all(planner.speeds<=before+1e-12))
        self.assertTrue(np.all(planner.speeds**2*planner.curvature<=envelope.targets+1e-9))
        self.assertTrue(np.all(planner.speeds**2<=np.roll(planner.speeds,-1)**2+7.*route.lengths+1e-9))

    def test_invalid_envelopes_are_rejected(self):
        for maximum,narrow,buffer in [(3.,4.,1.2),(float('nan'),4.,1.2),(5.,4.,-1.),(5.,4.,3.)]:
            with self.assertRaises(ValueError):WidthEnvelope(self.route,SyntheticCorridor(),maximum,narrow,buffer)

if __name__=='__main__':unittest.main()
