from pathlib import Path
import sys,unittest,math
import numpy as np
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.mpc_kernel import make_tire_model,footprint_margin,constrain_controls,prepare_rollout
from faisal_obs_mpc.steering_alternatives import ShootingMPC,tire_step
from faisal_obs_mpc.trajectory import Trajectory
from faisal_obs_mpc.clearance import KnownMapClearance
from faisal_obs_mpc.map_tracking import SteeringLookup
from faisal_obs_mpc.attack_policy import AttackPolicy
class MPCChecks(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.route=Trajectory(ROOT/'data/attack_trajectory.npz');cls.lookup=SteeringLookup()
  cls.field=KnownMapClearance(ROOT/'data/attack_clearance.npz',ROOT/'routes/attack_route.csv',ROOT/'validation/levine_obs.png')
 def test_tire_discretization_matches_analytic_numpy_solver(self):
  for v in [.7,2.,5.,9.,14.]:
   for a in [-8.,0.,8.]:
    Ad,Bd=tire_step(v,a,.01);actual=np.array(make_tire_model(v,a))
    np.testing.assert_allclose(actual,np.r_[Ad.ravel(),Bd],atol=1e-11,rtol=1e-10)
 def test_model_footprint_interpolation_matches_verified_field(self):
  rng=np.random.default_rng(37);offsets=np.array([(x,y) for x in [-.12,.025,.17,.315,.46] for y in [-.155,0.,.155]])
  for station in rng.uniform(0,self.route.length,100):
   z=self.route.sample(station);yaw=z[4];xy=self.route.at(station);c,s=math.cos(yaw),math.sin(yaw)
   expected=self.field.sample(xy+offsets@np.array([[c,s],[-s,c]])).min()
   actual=footprint_margin(xy[0]+.17145*c,xy[1]+.17145*s,yaw,offsets,self.field.field,self.field.origin,self.field.resolution)
   self.assertAlmostEqual(actual,float(expected),places=10)
 def test_command_sequences_obey_angle_and_slew_limits(self):
  rng=np.random.default_rng(17)
  for old in [-.4,0.,.4]:
   U=constrain_controls(rng.normal(size=(64,8)),old,.02)
   self.assertLessEqual(np.abs(U).max(),.4189)
   self.assertLessEqual(np.abs(U[:,0]-old).max(),.0600000001)
   self.assertLessEqual(np.abs(np.diff(U,axis=1)).max(),.1200000001)
 def test_cached_reference_exact_across_finish_line(self):
  r=self.route
  for station in np.linspace(-r.length,2*r.length,100):
   expected=np.array([np.interp(station%r.length,r.cumulative,np.r_[row,r.yaw_end if i==4 else row[0]]) for i,row in enumerate(r.references)])
   np.testing.assert_array_equal(r.sample(station),expected)
 def test_compiled_reference_preparation_matches_python_path(self):
  r=self.route;look=self.lookup
  args=(4.,7.,8.,1.,8,r.cumulative,r.points,r.periodic_refs,r.periodic_inputs,look.speeds,look.steering,look.accel)
  compiled=prepare_rollout(*args);reference=prepare_rollout.py_func(*args)
  for a,b in zip(compiled,reference):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
 def test_infeasible_predicted_clearance_forces_stop(self):
  class Blocked:
   field=np.full((2,2),-1.,dtype=np.float32);origin=np.array([-100.,-100.]);resolution=1.
  p=AttackPolicy(self.route,self.lookup,speed_factor=1.,steering_method='mpc',mpc_samples=16,clearance=Blocked())
  p.acquiring=False;z=self.route.sample(5.);state=(*self.route.at(5.),z[4],3.)
  with patch('faisal_obs_mpc.attack_policy.route_lidar_speed_limit',return_value=(float('inf'),'clear')):
   d=p.step(state,0.,0.,np.ones(819),-2.356,4.712/818,25.)
  self.assertEqual(d['speed'],0.);self.assertEqual(d['active'],'mpc_clearance')
