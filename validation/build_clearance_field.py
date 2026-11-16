"""Development-only rebuild of the bundled known-map field (SciPy/Pillow)."""
from pathlib import Path
import hashlib
import numpy as np
from check_three_circuits import signed,origin,res,route

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    lo=np.floor((route.points.min(axis=0)-2-origin)/res).astype(int)
    hi=np.ceil((route.points.max(axis=0)+2-origin)/res).astype(int)
    x0,y0=lo;x1,y1=hi
    destination=root/'data/levine_clearance.npz'
    destination.parent.mkdir(exist_ok=True)
    np.savez_compressed(destination,field=signed[y0:y1+1,x0:x1+1].astype(np.float32),
        origin=origin+lo*res,resolution=res,
        route_hash=hashlib.sha256((root/'routes/levine_obs_route.csv').read_bytes()).hexdigest(),
        map_hash=hashlib.sha256((root/'validation/levine_obs.png').read_bytes()).hexdigest())
    print(destination)
