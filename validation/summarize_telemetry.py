"""Usage: python validation/summarize_telemetry.py PATH_TO_RUN.csv."""
import csv
from collections import Counter
import math
from pathlib import Path
import statistics
import sys


def summarize(path):
    with Path(path).expanduser().open(newline='') as file:
        rows=list(csv.DictReader(file))
    if not rows:
        raise ValueError('No telemetry rows')
    def values(key):
        return [float(r[key]) for r in rows if math.isfinite(float(r[key]))]
    elapsed=float(rows[-1]['wall_time'])-float(rows[0]['wall_time'])
    print(f'Profile: {rows[0]["profile"]}; telemetry duration {elapsed:.1f} wall seconds')
    print(f'Peak measured speed: {max(values("measured_speed")):.2f} m/s')
    print(f'Peak commanded speed: {max(values("command_speed")):.2f} m/s')
    if 'pace_factor' in rows[0]:
        pace=values('pace_factor')
        print(f'Pace factor: min {min(pace):.2f}; median {statistics.median(pace):.2f}; reduced on {100*sum(x<.99 for x in pace)/len(pace):.1f}% of sampled ticks')
    if 'clearance_allowed' in rows[0]:
        allowed=values('clearance_allowed')
        print(f'Clearance-aware pace permission: {100*sum(allowed)/len(allowed):.1f}% of sampled ticks')
    errors=values('route_error')
    print(f'Route error: mean {statistics.mean(errors):.3f} m; max {max(errors):.3f} m (includes startup)')
    timings=sorted(values('control_ms'))
    print(f'Control compute time: median {statistics.median(timings):.2f} ms; p99 {timings[min(int(.99*len(timings)),len(timings)-1)]:.2f} ms')
    for limit,count in Counter(r['active_limit'] for r in rows).most_common():
        print(f'{limit}: {100*count/len(rows):.1f}% of sampled ticks')
    print('Lap times and collision counts must be read from the official dashboard.')


if __name__=='__main__':
    if len(sys.argv)!=2:
        raise SystemExit('Usage: python summarize_telemetry.py PATH_TO_RUN.csv')
    summarize(sys.argv[1])
