"""Development-only signed map fields, keyed to exact map/route bytes."""
from pathlib import Path
import hashlib
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

root=Path(__file__).resolve().parents[1]
for track in ['levine_obs']:
    route_path=root/('routes/'+track+'_route.csv')
    map_path=root/('validation/'+track+'.png')
    route=np.loadtxt(route_path,delimiter=',')
    origin=np.array([-51.224998,-51.224998]);res=.05
    free=np.array(Image.open(map_path).convert('L'))[::-1]>240
    signed=(distance_transform_edt(free)-distance_transform_edt(~free))*res
    lo=np.floor((route.min(axis=0)-2-origin)/res).astype(int)
    hi=np.ceil((route.max(axis=0)+2-origin)/res).astype(int)
    x0,y0=lo;x1,y1=hi
    np.savez_compressed(root/('data/'+track+'_clearance.npz'),
        field=signed[y0:y1+1,x0:x1+1].astype(np.float32),origin=origin+lo*res,resolution=res,
        route_hash=hashlib.sha256(route_path.read_bytes()).hexdigest(),
        map_hash=hashlib.sha256(map_path.read_bytes()).hexdigest())
