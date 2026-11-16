from pathlib import Path
import sys,numpy as np
from scipy.linalg import expm,solve_discrete_are
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from faisal_obs_mpc.map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE
speeds=np.linspace(.5,16,156);lags=[0.,.01,.02];gains=[]
for lag in lags:
 families=[]
 for qy in [.5,2.,6.,18.,54.]:
  rows=[]
  for v in speeds:
   glr,glf=9.81*LR,9.81*LF;yg=MU*MASS/(INERTIA*WHEELBASE);sg=MU/(v*WHEELBASE)
   A=np.zeros((5,5));A[0]=[0,v,-LR,v,0];A[1,2]=1
   A[2,2]=-yg*(LF*LF*CSF*glr+LR*LR*CSR*glf)/v;A[2,3]=yg*(LR*CSR*glf-LF*CSF*glr);A[2,4]=yg*LF*CSF*glr
   A[3,2]=sg*(CSR*glf*LR-CSF*glr*LF)/v-1;A[3,3]=-sg*(CSF*glr+CSR*glf);A[3,4]=sg*CSF*glr
   A[4,4]=-38.195;B=np.zeros((5,1));B[4,0]=38.195
   C=np.zeros((6,6));C[:5,:5]=A;C[:5,5:]=B
   full=expm(C*.02);early=expm(C*lag);late=expm(C*(.02-lag))
   Ad=np.zeros((6,6));Ad[:5,:5]=full[:5,:5];Ad[:5,5:]=late[:5,:5]@early[:5,5:]
   Bd=np.r_[late[:5,5:],[[1.]]]
   Q=np.diag([qy,2.,.04,.1,.02,.005]);R=np.array([[.5]])
   P=solve_discrete_are(Ad,Bd,Q,R);K=np.linalg.solve(R+Bd.T@P@Bd,Bd.T@P@Ad)
   radius=max(abs(np.linalg.eigvals(Ad-Bd@K)))
   if radius>=1.:raise ValueError('unstable linear closed loop')
   rows.append(K[0])
  families.append(rows)
 gains.append(families)
out=root/'faisal_obs_mpc/delay_gains.py'
out.write_text('"""Offline actuator/delay-augmented discrete LQR tables; 20ms."""\nimport numpy as np\nSPEEDS=np.array('+repr(speeds.tolist())+')\nGAINS=np.array('+repr(np.array(gains).tolist())+')\n')
print('Generated',np.array(gains).shape)
