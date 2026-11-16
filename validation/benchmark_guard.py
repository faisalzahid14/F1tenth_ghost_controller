"""Check exact v0.9 braking decisions and compare checker compute cost locally."""
from pathlib import Path
import json,time
import numpy as np
from check_three_circuits import raycast,angles
from faisal_obs_mpc.tracking import ClosedRoute,route_lidar_speed_limit
import legacy_tracking as old


def run():
    root=Path(__file__).resolve().parents[1]
    points=np.loadtxt(root/'routes/levine_obs_route.csv',delimiter=',')
    route=ClosedRoute(points);legacy=old.ClosedRoute(points)
    rng=np.random.default_rng(42);cases=[]
    for station in np.linspace(0,route.length,60,endpoint=False):
        xy=route.at(station);d=route.at(station+.04)-xy;yaw=np.arctan2(d[1],d[0])
        scan=np.clip(raycast(*xy,yaw)+rng.normal(0,.01,len(angles))-.025,.05,25.)
        for v in [.5,2.,4.5]:cases.append((station,(*xy,yaw,v),scan))
    functions=[old.route_lidar_speed_limit,route_lidar_speed_limit]
    routes=[legacy,route]
    timing=[[],[]]
    cpu=[[],[]]
    for i,case in enumerate(cases):
        arguments=(*case,angles[0],angles[1]-angles[0],25.)
        expected=functions[0](routes[0],*arguments,braking_decel=1.4)
        actual=functions[1](routes[1],*arguments,braking_decel=1.4)
        if expected!=actual:raise AssertionError((i,expected,actual))
        for repeat in range(2):
            for index in ([0,1] if (i+repeat)%2==0 else [1,0]):
                start=time.perf_counter();cpu_start=time.process_time()
                functions[index](routes[index],*arguments,braking_decel=1.4)
                timing[index].append(1000*(time.perf_counter()-start))
                cpu[index].append(1000*(time.process_time()-cpu_start))
    result=dict(cases=len(cases),exact_decisions=True,host_only=True,
                legacy_ms=dict(zip(['median','p90','p99'],np.quantile(timing[0],[.5,.9,.99]).tolist())),
                refined_ms=dict(zip(['median','p90','p99'],np.quantile(timing[1],[.5,.9,.99]).tolist())))
    result['legacy_cpu_ms']=dict(zip(['median','p90','p99'],np.quantile(cpu[0],[.5,.9,.99]).tolist()))
    result['refined_cpu_ms']=dict(zip(['median','p90','p99'],np.quantile(cpu[1],[.5,.9,.99]).tolist()))
    result['median_ratio']=result['legacy_ms']['median']/result['refined_ms']['median']
    result['median_cpu_ratio']=result['legacy_cpu_ms']['median']/result['refined_cpu_ms']['median']
    print(json.dumps(result),flush=True)
    Path(__file__).with_name('guard_benchmark.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':run()
