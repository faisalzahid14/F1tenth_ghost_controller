from pathlib import Path
import sys,unittest,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from faisal_obs_mpc.delay_feedback import DelayFeedback
from faisal_obs_mpc.map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE
class DelayChecks(unittest.TestCase):
 def test_command_waits_for_delay_and_respects_physical_rate(self):
  o=DelayFeedback(.02,2);o.commit(.4,0.)
  o.predict(.02);self.assertAlmostEqual(o.delta,0.)
  o.predict(.02);self.assertGreater(o.delta,0.);self.assertLessEqual(o.delta,.06400001)
 def test_history_stays_bounded(self):
  o=DelayFeedback(.02,2)
  for _ in range(1000):o.predict(.02);o.commit(.1,.1)
  self.assertLessEqual(len(o.history),12);self.assertAlmostEqual(o.delta,.1,places=5)
 def test_invalid_configuration_and_time_rejected(self):
  for lag,family in [(-.1,0),(.03,0),(.02,5)]:
   with self.assertRaises(ValueError):DelayFeedback(lag,family)
  o=DelayFeedback(.02,2)
  for dt in [0.,-.01,.051,float('nan')]:
   with self.assertRaises(ValueError):o.predict(dt)
 def test_yaw_measurements_correct_transport_model_mismatch(self):
  o=DelayFeedback(.02,2);delta=r=beta=0.;v=8.;h=.001
  glr,glf=9.81*LR,9.81*LF;yg=MU*MASS/(INERTIA*WHEELBASE);sg=MU/(v*WHEELBASE)
  A=np.array([[-yg*(LF*LF*CSF*glr+LR*LR*CSR*glf)/v,yg*(LR*CSR*glf-LF*CSF*glr)],
       [sg*(CSR*glf*LR-CSF*glr*LF)/v-1,-sg*(CSR*glf+CSF*glr)]])
  B=np.array([yg*LF*CSF*glr,sg*CSF*glr])
  # True actuator has zero transport delay; observer assumes20ms.
  o.commit(.12,.12)
  for _ in range(30):
   for _ in range(20):
    delta+=np.clip(38.195*(.12-delta),-3.2,3.2)*h
    r,beta=np.array([r,beta])+h*(A@np.array([r,beta])+B*delta)
   o.predict(.02);o.correct(dict(cog_speed=v,cog_beta=beta,measured_yaw_rate=r));o.commit(.12,.12)
  self.assertLess(abs(o.delta-delta),.01)
