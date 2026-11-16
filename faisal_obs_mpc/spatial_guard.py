"""Exact swept-rectangle predicate with a uniform-grid candidate index."""
import numpy as np

def blocked_stations_indexed(gx,gy,positions,headings):
    gx=np.asarray(gx);gy=np.asarray(gy)
    blocked=np.zeros(len(positions),dtype=bool)
    if not len(gx) or not len(positions):return blocked
    c=np.cos(headings);s=np.sin(headings)
    centers=positions+.17*np.c_[c,s]
    cloud=np.c_[gx,gy]
    point_cells=np.floor(cloud/.4).astype(np.int64)
    center_cells=np.floor(centers/.4).astype(np.int64)
    neighbors=np.array([(a,b) for a in [-1,0,1] for b in [-1,0,1]])
    query=(center_cells[:,None,:]+neighbors).reshape(-1,2)
    minimum=np.minimum(point_cells.min(axis=0),query.min(axis=0))
    maximum=np.maximum(point_cells.max(axis=0),query.max(axis=0))
    stride=maximum[1]-minimum[1]+1
    keys=(point_cells[:,0]-minimum[0])*stride+point_cells[:,1]-minimum[1]
    qkeys=(query[:,0]-minimum[0])*stride+query[:,1]-minimum[1]
    order=np.argsort(keys);sorted_keys=keys[order]
    start=np.searchsorted(sorted_keys,qkeys,'left');end=np.searchsorted(sorted_keys,qkeys,'right')
    counts=end-start
    if not counts.any():return blocked
    ids=np.repeat(np.arange(len(query)),counts)
    offsets=np.arange(len(ids))-np.repeat(np.cumsum(counts)-counts,counts)
    row=order[start[ids]+offsets];col=ids//9
    dx=gx[row]-positions[col,0];dy=gy[row]-positions[col,1]
    near=(dx-.17*c[col])**2+(dy-.17*s[col])**2<=.31**2+.17**2+1e-12
    dx=dx[near];dy=dy[near];col=col[near]
    lx=c[col]*dx+s[col]*dy;ly=-s[col]*dx+c[col]*dy
    hit=(lx>=-.14)&(lx<=.48)&(np.abs(ly)<=.17)
    blocked[col[hit]]=True
    return blocked
