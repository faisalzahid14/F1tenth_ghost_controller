"""Native pinned-Gym screening. No ROS; compares timed laps after an out lap."""
from concurrent.futures import ThreadPoolExecutor
import itertools,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def evaluate(case):
    args=[sys.executable,str(ROOT/'validate_gym.py'),'--laps','1','--hybrid-weight','.25',
          '--max-speed','5']
    for key,value in case.items():args.extend(['--'+key,str(value)])
    result=subprocess.run(args,capture_output=True,text=True)
    lines=result.stdout.splitlines()
    try:row=json.loads(lines[-1])
    except (ValueError,IndexError):row=dict(result='ERROR',detail=(result.stderr+result.stdout)[-1500:])
    row['candidate']=case
    row['accepted']=bool(row['result']=='PASS' and row['min_estimated_clearance_m']>=.05)
    return row

if __name__=='__main__':
    cases=[dict(mode=mode,**{'lateral-accel':ay,'braking':brake,'accel-ramp':accel})
           for mode,ay,brake,accel in itertools.product(['map','hybrid'],[3.2,4.],[1.,1.4],[1.2,1.8])]
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(evaluate,cases):
            rows.append(row);print(json.dumps(row),flush=True)
    rows.sort(key=lambda row:row.get('lap_times',[1e9])[0] if row['accepted'] else 1e9)
    (ROOT/'gym_sweep_results.json').write_text(json.dumps(rows,indent=2)+'\n')
