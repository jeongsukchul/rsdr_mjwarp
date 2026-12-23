"""Evaluate a completed ID3 run with fixed parameters. Never re-fit."""
from pathlib import Path
import argparse,json
from fit import read,simulate,rms
from audit import OUT, sha, A
p=argparse.ArgumentParser()
p.add_argument('log',type=Path)
p.add_argument('--model',type=Path,default=OUT/'model.json')
args=p.parse_args()
m=json.loads(args.model.read_text())
r=read(args.log)
if r is None or r['freq'] not in (.4,.6) or r['amp'] not in (10,11,12):
    raise ValueError('incomplete or outside the tested envelope')
if r['goal_current'] != m.get('goal_current', 80):
    raise ValueError('Goal Current differs from the model training logs')
if any(args.log.name==n or ((A/'current/id3_sweep'/n).exists() and sha(args.log)==sha(A/'current/id3_sweep'/n)) for n in m['train']):
    raise ValueError('training file')
q=r['q']
direct=simulate(r['cmd'],q[0],m['cmd_q'])
h=simulate(r['cmd'],r['traj'][0],m['cmd_traj'])
cascade=simulate(h,q[0],m['traj_q'])
print(json.dumps(dict(log=sha(args.log),model=sha(args.model),freq=r['freq'],amp=r['amp'],
                      direct_rmse_ticks=rms(q-direct),cascade_rmse_ticks=rms(q-cascade)),indent=2))
