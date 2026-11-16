"""Known-track Pure Pursuit and LiDAR braking; independent of ROS."""
import math
import numpy as np


class ClosedRoute:
    def __init__(self, points):
        self.points = np.asarray(points, dtype=float)[:, :2]
        if len(self.points) < 10 or not np.isfinite(self.points).all():
            raise ValueError('Route must have at least 10 finite XY points')
        self.delta = np.roll(self.points, -1, axis=0) - self.points
        self.lengths = np.linalg.norm(self.delta, axis=1)
        if np.any(self.lengths < 1e-5):
            raise ValueError('Route has duplicate consecutive points')
        self.cumulative = np.r_[0., np.cumsum(self.lengths)]
        self.length = float(self.cumulative[-1])

    def project(self, xy):
        relative = np.asarray(xy) - self.points
        t = np.clip(np.sum(relative*self.delta, axis=1)/self.lengths**2, 0, 1)
        feet = self.points + t[:, None]*self.delta
        distances = np.linalg.norm(feet-xy, axis=1)
        i = int(np.argmin(distances))
        return float(self.cumulative[i]+t[i]*self.lengths[i]), float(distances[i])

    def at(self, s):
        s = float(s) % self.length
        i = min(int(np.searchsorted(self.cumulative, s, side='right')-1), len(self.points)-1)
        return self.points[i] + (s-self.cumulative[i])/self.lengths[i]*self.delta[i]

    def at_many(self, stations):
        """Vector equivalent of at(); preserves wrap and segment boundaries."""
        stations=np.asarray(stations,dtype=float)%self.length
        indices=np.minimum(np.searchsorted(self.cumulative,stations,side='right')-1,
                           len(self.points)-1)
        fraction=(stations-self.cumulative[indices])/self.lengths[indices]
        return self.points[indices]+fraction[...,None]*self.delta[indices]


def pursuit(route, x, y, yaw, speed, wheelbase=.3302, lateral_accel=.35):
    if not np.isfinite([x, y, yaw, speed]).all():
        raise ValueError('Nonfinite vehicle state')
    progress, error = route.project(np.array([x, y]))
    lookahead = 0.40
    target = route.at(progress+lookahead)
    dx, dy = target-np.array([x, y])
    local_x = math.cos(yaw)*dx + math.sin(yaw)*dy
    local_y = -math.sin(yaw)*dx + math.cos(yaw)*dy
    if local_x <= .05:
        return 0., 0., error, progress, 'target behind car: reset heading'
    curvature = 2*local_y/max(dx*dx+dy*dy, .05)
    steer = float(np.clip(math.atan(wheelbase*curvature), -.4189, .4189))
    # Requested speed cap comes from the ROS parameter; here limit lateral acceleration.
    speed_limit = math.sqrt(lateral_accel/max(abs(curvature), .05))
    if error > .55:
        return 0., 0., error, progress, 'too far from released route'
    return steer, speed_limit, error, progress, 'tracking planned obstacle route'


def route_lidar_speed_limit(route, progress, state, ranges, angle_min, angle_increment,
                           range_max, lidar_x=.275, braking_decel=.8):
    """Compare live returns with rectangles swept along the planned local route.

    Braking follows the upcoming bend rather than extrapolating today's steering
    through a slalom. This is predictive checking, not a collision guarantee.
    """
    r = np.asarray(ranges, dtype=float)
    if (r.ndim != 1 or len(r) < 20 or not np.isfinite([angle_min, angle_increment, range_max]).all()
            or angle_increment <= 0 or range_max <= 0):
        return 0., 'invalid LiDAR metadata'
    a = angle_min + np.arange(len(r))*angle_increment
    forward = np.abs(a) < math.radians(100)
    valid = (np.isfinite(r) & (r > 0)) | np.isposinf(r)
    if np.count_nonzero(forward) < 20 or np.mean(valid[forward]) < .95:
        return 0., 'invalid LiDAR returns'
    raw_hits = np.isfinite(r) & (r > 0) & (r < .98*range_max)
    if not np.any(raw_hits & forward):
        return 0., 'no wall returns: inspect map/spawn'
    # Keep an unfiltered close-obstacle guard, including one-beam obstacles.
    # A 1 cm inset avoids interpreting side-boundary noise as body penetration.
    raw_x = r[raw_hits]*np.cos(a[raw_hits])+lidar_x
    raw_y = r[raw_hits]*np.sin(a[raw_hits])
    if np.any((raw_x >= -.11)&(raw_x <= .45)&(np.abs(raw_y) <= .145)):
        return 0., 'raw LiDAR immediate obstacle stop'
    # Single noisy rays near a side wall must not lock the vehicle permanently.
    # Median filtering preserves supported obstacle surfaces; edge padding avoids
    # introducing artificial short returns at the edges of the scan.
    clean = np.where(valid, np.minimum(r, range_max), 0.0)
    median = np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(clean, 2, mode='edge'), 5), axis=1)
    # Limit smoothing to close lateral returns. Forward rays remain unfiltered
    # so even a narrow obstacle ahead still triggers predictive braking.
    lateral = (np.abs(a) >= math.radians(60)) & (clean < .8)
    r = np.where(lateral, median, clean)
    hits = np.isfinite(r) & (r > 0) & (r < .98*range_max)
    x, y, yaw, speed = state
    bx = r[hits]*np.cos(a[hits])+lidar_x
    by = r[hits]*np.sin(a[hits])
    gx = x+math.cos(yaw)*bx-math.sin(yaw)*by
    gy = y+math.sin(yaw)*bx+math.cos(yaw)*by
    horizon = max(1.6, speed*speed/(2*braking_decel) + .20*abs(speed) + .40)
    nearby = np.hypot(gx-x, gy-y) < horizon+.7
    gx, gy = gx[nearby], gy[nearby]
    if not len(gx):
        return math.inf, 'clear'
    distances = np.linspace(0, horizon, int(math.ceil(horizon/.025))+1)
    positions = route.at_many(progress+distances)
    ahead = route.at_many(progress+distances+.04)
    tangents = ahead-positions
    headings = route.body_headings(progress+distances) if hasattr(route,'body_headings') else np.arctan2(tangents[:,1], tangents[:,0])
    correction = np.array([x,y])-route.at(progress)
    blend = np.clip(1-distances/.5, 0, 1)
    positions += blend[:,None]*correction
    headings += blend*np.arctan2(np.sin(yaw-headings),np.cos(yaw-headings))
    if len(positions)>128:
        from .spatial_guard import blocked_stations_indexed
        blocked=blocked_stations_indexed(gx,gy,positions,headings)
    else:
        blocked=blocked_stations(gx,gy,positions,headings)
    if not np.any(blocked):
        return math.inf, 'clear'
    available = float(distances[np.flatnonzero(blocked)[0]])
    # Leave a distance reserve and account for latency while moving.
    available -= .10 + .20*abs(speed)
    if available <= .02:
        return 0., 'LiDAR protective stop on planned route'
    return math.sqrt(2*braking_decel*available), 'LiDAR braking on planned route'


def blocked_stations(gx,gy,positions,headings):
    """Same rectangle test with a containing-circle broad phase.

    Rectangle [-.14,.48] x [-.17,.17] is contained in the circle centered at
    (.17,0), radius sqrt(.31^2+.17^2). Only candidate pairs need rotation.
    The final test uses the original coordinates and inclusive boundaries.
    """
    c=np.cos(headings);s=np.sin(headings)
    dx=np.asarray(gx)[:,None]-positions[None,:,0]
    dy=np.asarray(gy)[:,None]-positions[None,:,1]
    near=(dx-.17*c)**2+(dy-.17*s)**2 <= .31**2+.17**2+1e-12
    row,col=np.nonzero(near)
    blocked=np.zeros(len(positions),dtype=bool)
    lx=c[col]*dx[row,col]+s[col]*dy[row,col]
    ly=-s[col]*dx[row,col]+c[col]*dy[row,col]
    hit=(lx>=-.14)&(lx<=.48)&(np.abs(ly)<=.17)
    blocked[col[hit]]=True
    return blocked


class CurvatureSpeedPlanner:
    """Cyclic speed profile with lateral limits and backward braking propagation."""
    def __init__(self, route, max_speed=1.2, lateral_accel=.6, braking_decel=.8):
        if not np.isfinite([max_speed,lateral_accel,braking_decel]).all() or min(max_speed,lateral_accel,braking_decel)<=0:
            raise ValueError('Speed-planner parameters must be positive and finite')
        self.route=route
        self.max_speed=float(max_speed)
        stations=route.cumulative[:-1]
        # Three-point geometry over 0.4m reduces curvature noise from polyline spacing.
        curvature=[]
        for s in stations:
            a,b,c=route.at(s-.2),route.at(s),route.at(s+.2)
            u,v=b-a,c-b
            cross=u[0]*v[1]-u[1]*v[0]
            denom=max(np.linalg.norm(u)*np.linalg.norm(v)*np.linalg.norm(c-a),1e-9)
            curvature.append(abs(2*cross/denom))
        self.curvature=np.asarray(curvature)
        speeds=np.minimum(max_speed,np.sqrt(lateral_accel/np.maximum(self.curvature,.01)))
        # Cyclic passes carry braking constraints across the finish-line seam.
        for _ in range(3):
            for i in range(len(speeds)-1,-1,-1):
                following=speeds[(i+1)%len(speeds)]
                speeds[i]=min(speeds[i],math.sqrt(following**2+2*braking_decel*route.lengths[i]))
        self.speeds=speeds

    def limit(self, progress, measured_speed):
        # Look ahead by the distance travelled during a 0.25s response reserve.
        station=(progress+.25*abs(measured_speed))%self.route.length
        return float(np.interp(station,self.route.cumulative,np.r_[self.speeds,self.speeds[0]]))
