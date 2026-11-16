"""Equal-envelope controller comparison in the local ST model."""
import contextlib,io,json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from check_three_circuits import run

def evaluate(config):
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        ok=run(laps=1,max_speed=4.,lateral_accel=3.2,lookahead=.45,
               accel_ramp=1.2,braking=1.,prediction=.08,governor=True,
               actuator='nominal',noise_std=.01,range_bias=-.025,**config)
    line=output.getvalue().splitlines()[-1]
    row=json.loads(line) if ok else dict(result='FAIL',detail=line)
    row['configuration']=config
    row['accepted']=ok and row['min_clearance_m']>=.05
    return row

if __name__=='__main__':
    cases=[dict(mode='map'),dict(mode='pure_pursuit')]
    cases += [dict(mode='stanley',gain=g) for g in [.5,1.,2.]]
    cases += [dict(mode='lqr',gain=g) for g in [.5,.8,1.2,1.6]]
    cases += [dict(mode='hybrid',gain=g,hybrid_weight=w) for g in [.6,1.,1.4] for w in [.25,.5,.75]]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for result in pool.map(evaluate,cases):
            print(json.dumps(result),flush=True);rows.append(result)
    rows.sort(key=lambda row:row.get('sim_seconds',1e9) if row['accepted'] else 1e9)
    Path(__file__).with_name('controller_comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
