"""Offline corridor-constrained smoothing; native physics must validate output.

Uses full footprint samples, signed map clearance, segment regularity, and
curvature penalties. Local optimization only; not a global minimum-time proof.
"""
import argparse,time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

parser=argparse.ArgumentParser()
parser.add_argument('map');parser.add_argument('route');parser.add_argument('output')
parser.add_argument('--margin',type=float,default=.11)
args=parser.parse_args()
origin=np.array([-51.224998,-51.224998]);res=.05
free=np.array(Image.open(args.map).convert('L'))[::-1]>240
signed=(distance_transform_edt(free)-distance_transform_edt(~free))*res
path=np.loadtxt(args.route,delimiter=',')
ds=np.linalg.norm(np.roll(path,-1,axis=0)-path,axis=1)
s=np.r_[0,np.cumsum(ds)];n=int(s[-1]/.18)
ss=np.linspace(0,s[-1],n,endpoint=False);spacing=s[-1]/n
ref=np.c_[np.interp(ss,s,np.r_[path[:,0],path[0,0]]),np.interp(ss,s,np.r_[path[:,1],path[0,1]])]
offsets=np.array([(x,y) for x in np.linspace(-.12,.46,9) for y in [-.155,0,.155]])
def geometry(p):
 d=np.roll(p,-1,axis=0)-p
 tangent=np.roll(p,-1,axis=0)-np.roll(p,1,axis=0)
 t=tangent/np.maximum(np.linalg.norm(tangent,axis=1)[:,None],1e-6)
 normal=np.c_[-t[:,1],t[:,0]]
 fp=p[:,None,:]+offsets[None,:,0,None]*t[:,None,:]+offsets[None,:,1,None]*normal[:,None,:]
 uv=(fp-origin)/res
 clear=map_coordinates(signed,[uv[:,:,1].ravel(),uv[:,:,0].ravel()],order=1,mode='constant',cval=-2).reshape(n,-1)
 k=np.linalg.norm(np.roll(t,-1,axis=0)-t,axis=1)/np.maximum(np.linalg.norm(d,axis=1),1e-5)
 return d,clear,k
def residual(flat):
 p=flat.reshape(-1,2);d,clear,k=geometry(p)
 second=np.roll(p,-1,axis=0)+np.roll(p,1,axis=0)-2*p
 return np.r_[.015*(p-ref).ravel(),12*second.ravel(),
              3*(np.linalg.norm(d,axis=1)-spacing),
              500*np.maximum(args.margin-clear,0).ravel(),12*np.maximum(k-1.05,0)]
sp=lil_matrix(((6+len(offsets))*n,2*n),dtype=int)
for i in range(n):
 cols=[2*((i+j)%n)+k for j in [-1,0,1,2] for k in [0,1]]
 rows=[2*i,2*i+1,2*n+2*i,2*n+2*i+1,4*n+i,(5+len(offsets))*n+i]
 rows+=list(range(5*n+len(offsets)*i,5*n+len(offsets)*(i+1)))
 for r in rows:sp[r,cols]=1
start=time.time()
result=least_squares(residual,ref.ravel(),bounds=((ref-.5).ravel(),(ref+.5).ravel()),
 jac_sparsity=sp.tocsr(),max_nfev=400,ftol=1e-5,gtol=1e-6)
p=result.x.reshape(-1,2);d,clear,k=geometry(p)
np.savetxt(args.output,p,delimiter=',',fmt='%.8f')
print(dict(evaluations=result.nfev,seconds=time.time()-start,length=np.linalg.norm(d,axis=1).sum(),
 min_static_sampled_clearance=clear.min(),max_curvature=k.max()),flush=True)
