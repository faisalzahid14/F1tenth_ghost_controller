"""Offline discrete dynamic LQR tables for the pinned linear-tire model."""
from pathlib import Path
import sys,numpy as np
from scipy.linalg import expm,solve_discrete_are
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
from faisal_obs_mpc.map_tracking import LF,LR,MU,CSF,CSR,MASS,INERTIA,WHEELBASE
speeds=np.linspace(.5,12.,116)
families=[]
for qy in [1.,4.,12.,36.]:
    rows=[]
    for v in speeds:
        glr,glf=9.81*LR,9.81*LF
        yaw_gain=MU*MASS/(INERTIA*WHEELBASE);slip_gain=MU/(v*WHEELBASE)
        a11=-yaw_gain*(LF*LF*CSF*glr+LR*LR*CSR*glf)/v
        a12=yaw_gain*(LR*CSR*glf-LF*CSF*glr)
        a21=slip_gain*(CSR*glf*LR-CSF*glr*LF)/v-1
        a22=-slip_gain*(CSF*glr+CSR*glf)
        b1=yaw_gain*LF*CSF*glr;b2=slip_gain*CSF*glr
        A=np.array([[0,v,-LR,v],[0,0,1,0],[0,0,a11,a12],[0,0,a21,a22]])
        B=np.array([[0.],[0.],[b1],[b2]])
        matrix=np.zeros((5,5));matrix[:4,:4]=A;matrix[:4,4:]=B
        discrete=expm(matrix*.02);Ad=discrete[:4,:4];Bd=discrete[:4,4:]
        Q=np.diag([qy,2.,.04,.1]);R=np.array([[.5]])
        P=solve_discrete_are(Ad,Bd,Q,R)
        K=np.linalg.solve(R+Bd.T@P@Bd,Bd.T@P@Ad).reshape(-1)
        if max(abs(np.linalg.eigvals(Ad-Bd@K[None,:])))>=1.:
            raise ValueError('Unstable scheduled linear feedback')
        rows.append(K)
    families.append(rows)
out=root.parent/'faisal_obs_mpc/dynamic_gains.py'
out.write_text('"""Generated offline by validation/make_gains.py; 20 ms control period."""\nimport numpy as np\nSPEEDS=np.array('+repr(speeds.tolist())+')\nGAINS=np.array('+repr(np.array(families).tolist())+')\n')
print('Generated',np.array(families).shape,'gain tables',flush=True)
