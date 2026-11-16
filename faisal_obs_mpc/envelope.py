"""Higher lateral pace in wide corridors, baseline pace in obstacle gaps."""
import numpy as np
from .corridor import corridor_widths,constrain_profile


class WidthEnvelope:
    def __init__(self,route,field,maximum=5.5,narrow=4.,buffer=0.):
        if not np.isfinite([maximum,narrow]).all() or not 0<narrow<=maximum<=12.:
            raise ValueError('Invalid lateral envelope')
        self.route=route
        self.widths=corridor_widths(route,field)
        fraction=np.clip((self.widths-1.1)/.4,0.,1.)
        self.targets=narrow+(maximum-narrow)*fraction
        if not np.isfinite(buffer) or not 0<=buffer<=2.:
            raise ValueError('Invalid bottleneck preview buffer')
        if buffer:
            stations=route.cumulative[:-1]
            raw=self.targets.copy()
            probes=[np.interp((stations+d)%route.length,route.cumulative,np.r_[raw,raw[0]])
                    for d in np.linspace(-.5*buffer,buffer,21)]
            self.targets=np.minimum(raw,np.min(probes,axis=0))

    def apply(self,planner,braking):
        caps=np.sqrt(self.targets/np.maximum(planner.curvature,.01))
        constrain_profile(planner,caps,braking)

    def limit(self,station,pace):
        target=float(np.interp(station%self.route.length,self.route.cumulative,
                              np.r_[self.targets,self.targets[0]]))
        safe=min(target,1.6)
        return safe+float(np.clip(pace,0.,1.))*(target-safe)
