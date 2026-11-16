from pathlib import Path
import sys,unittest,tempfile,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.trajectory import Trajectory
from faisal_obs_mpc.map_tracking import LR,SteeringLookup
from faisal_obs_mpc.attack_policy import AttackPolicy
from faisal_obs_mpc.spatial_guard import blocked_stations_indexed
from faisal_obs_mpc.tracking import blocked_stations
class AttackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.route=Trajectory(ROOT/'data/attack_trajectory.npz');cls.lookup=SteeringLookup()
    def test_reference_coordinates_and_finish_seam(self):
        r=self.route
        for s in np.linspace(0,r.length,100):
            z=r.sample(s);rear=z[:2]-LR*np.array([math.cos(z[4]),math.sin(z[4])])
            np.testing.assert_allclose(rear,r.at(s),atol=.0001)
        np.testing.assert_allclose(r.sample(0),r.sample(r.length))
        a=r.sample(r.length-1e-7);b=r.sample(1e-7)
        self.assertLess(abs(math.atan2(math.sin(a[4]-b[4]),math.cos(a[4]-b[4]))),1e-6)
    def test_inverse_actuator_bounds_and_positive_braking(self):
        r=self.route
        for s in np.linspace(0,r.length,200):
            z=r.sample(s);vx=z[3]*math.cos(z[6]);vy=z[3]*math.sin(z[6])-LR*z[5]
            speed=math.hypot(vx,vy);slip=math.atan2(vy,vx)
            state=(*r.at(s),z[4],speed)
            for delta in [-1.,0.,1.]:
                actual=max(.5,speed+delta)
                steer,cmd,*_=r.command((*state[:3],actual),slip,z[5],self.lookup,2,.02,.9,True)
                cog=math.hypot(actual*math.cos(slip),actual*math.sin(slip)+LR*z[5])
                accel=(cmd-cog)*(4.755 if cmd>=cog else 19.02)
                self.assertLessEqual(abs(accel),8.00001);self.assertGreaterEqual(cmd,0.)
                self.assertLessEqual(abs(steer),.4189)
    def test_policy_invalid_scan_and_deadline_stop(self):
        p=AttackPolicy(self.route,self.lookup);z=self.route.sample(1.);state=(*self.route.at(1.),z[4],0.)
        for ranges in [np.full(819,np.nan),np.full(819,25.)]:
            self.assertEqual(p.step(state,0.,0.,ranges,-2.356,4.712/818,25.)['speed'],0.)
        for dt in [0.,.051,float('nan')]:
            with self.assertRaises(ValueError):p.step(state,0.,0.,np.ones(819),-2.356,4.712/818,25.,dt)
    def test_invalid_reference_rejected(self):
        with np.load(ROOT/'data/attack_trajectory.npz') as data:d={k:data[k] for k in data.files}
        d['points']=d['points'].copy();d['points'][0,0]+=1.
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'bad.npz';np.savez(path,**d)
            with self.assertRaises(ValueError):Trajectory(path)
    def test_indexed_guard_exact_random_and_grazing(self):
        rng=np.random.default_rng(17)
        for _ in range(30):
            pos=rng.uniform(-12,12,(500,2));angles=rng.uniform(-math.pi,math.pi,500)
            cloud=rng.uniform(-12,12,(819,2))
            local=np.array([[-.14,-.17],[-.14,.17],[.48,-.17],[.48,.17]])
            c,s=math.cos(angles[0]),math.sin(angles[0]);cloud=np.r_[cloud,pos[0]+local@np.array([[c,s],[-s,c]])]
            np.testing.assert_array_equal(blocked_stations_indexed(cloud[:,0],cloud[:,1],pos,angles),blocked_stations(cloud[:,0],cloud[:,1],pos,angles))
        self.assertFalse(blocked_stations_indexed([],[],pos,angles).any())
if __name__=='__main__':unittest.main()
